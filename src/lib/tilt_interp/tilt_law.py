"""b = 1 TILT node law for quality-only interpolation between a target T (s = 0) and a proposal D (s = inf).

At one position, with p = p_T and q = p_D (each model's own processed next-token law; rows of a [B, V] tensor):

    M_s = clip(q, A p, A e^s p)   elementwise,   A in (0, 1] chosen so that sum M_s = 1.

Equivalently M_s = p * clip(q/p, A, A e^s) on supp p and 0 off supp p.  g(A) = sum_y clip(q_y, A p_y, A e^s p_y)
is continuous, nondecreasing and piecewise linear in A with breakpoints {q/p} U {q/(e^s p)}; g(e^-s) <= 1 <= g(1),
so A in [e^-s, 1].  A is solved exactly (sort + prefix sums over the breakpoints, then linear interpolation inside the
bracketing linear piece; method="sort", default) or by fixed-iteration float64 bisection (method="bisect", 64 halvings
of [e^-s, 1], i.e. |A - A*| <= 2^-64).  Everything is float64 internally; inputs may be float32 (official probs).

End points (special-cased exactly):
    s = 0    M = p                                                  (T's official AR law)
    s = inf  M = q restricted to supp p, renormalised (= q when q(supp p) = 1)   (D's official AR law)
             if q(supp p) = 0 the restriction is undefined and M = p (the s -> inf limit of M_s in that case).
    NOTE  the s -> inf LIMIT of M_s is p * max(q/p, A) on supp p (the saturated end point).  It
          equals the s = inf law above exactly when q(supp p) in {0, 1}; with q(supp p) < 1 they differ (the limit
          fills the deficit with A p, the definition used here renormalises q).  Under LlamaGen's official sampler
          (top_k = 0, fp32 softmax) supp p is the full vocabulary unless exp underflows; the sampler logs how often
          q puts mass off supp p ("qoff").

Per node it also returns
    beta  = sum_y min(q, M) = sum_y min(q, A e^s p)   (acceptance probability a b = 1 speculative TILT verifier
            would have on (p, q): accept x ~ q w.p. min(1, M(x)/q(x)), else resample from (M - q)_+ / (1 - beta))
    kl_mp = KL(M || p)  (<= kappa(s) = c - 1 - ln c, c = s / (1 - e^-s), <= s^2/8; ln(M/p) has span <= s on supp M)
    kl_mq = KL(M || q)  (+inf if M puts mass where q = 0)
and tilt_stats() gives the realised span of ln(M/p) on supp M ("effective s", <= s).

Sampling: sample_tokens(P, generator) = torch.multinomial(P, 1, generator=generator), i.e. exactly the call the
official LlamaGen sampler makes (one Exp(1) race over a [B, V] tensor).  tilt_step() samples from the ORIGINAL p
(s = 0) or q (s = inf, when no q mass is dropped) tensors, so the end points reproduce the official samplers token
for token under the same seed, and from M rounded to the official probs dtype (float32) otherwise, so every s consumes
the global RNG identically (common random numbers along the interpolation curve).
"""
from __future__ import annotations

import math

import torch

EXP_CAP = 700.0          # finite s > 700 is evaluated at s = 700 (e^700 ~ 1e304)
F64 = torch.float64


def kappa(s: float) -> float:
    """Worst-case KL(M_s || p) of the b = 1 TILT law: c - 1 - ln c, c = s / (1 - e^-s) (<= s^2 / 8)."""
    s = float(s)
    if s == 0:
        return 0.0
    if math.isinf(s):
        return math.inf
    c = s / (-math.expm1(-s))
    return c - 1.0 - math.log(c)


def _parse_s(s) -> float:
    s = float(s)
    if not s >= 0:                       # rejects nan and negatives
        raise ValueError(f"tilt needs s >= 0 (inf allowed), got {s}")
    return s


def _rows(x):
    x = x.to(F64)
    return x / x.sum(-1, keepdim=True)


def _phi(r):
    """r ln r - r + 1 >= 0 (per-unit-reference KL integrand), Taylor series near r = 1, = 1 at r = 0."""
    d = r - 1.0
    safe = torch.where(r > 0, r, torch.ones_like(r))
    direct = torch.where(r > 0, r * torch.log(safe) - d, torch.ones_like(r))
    d2 = d * d
    series = d2 * (0.5 - d / 6.0 + d2 / 12.0 - d2 * d / 20.0)
    return torch.where(d.abs() < 1e-3, series, direct)


def kl_rows(M, ref):
    """KL(M || ref) per row for normalised float64 rows; +inf if M > 0 where ref = 0.
    Uses sum_{ref>0} ref * phi(M/ref) (= KL when both rows sum to 1 and M << ref): every term is >= 0."""
    pos = ref > 0
    r = torch.where(pos, M / torch.where(pos, ref, torch.ones_like(ref)), torch.ones_like(ref))
    val = torch.where(pos, ref * _phi(r), torch.zeros_like(ref)).sum(-1)
    off = ((M > 0) & ~pos).any(-1)
    return torch.where(off, torch.full_like(val, math.inf), val)


# ------------------------------------------------------------------------------------------------ solving for A
def _solve_A_sort(p, q, c, lo):
    """Exact A for normalised float64 rows p, q (q already zeroed off supp p), finite c = e^s > 1, lo = e^-s.
    g(t) = t P(r <= t) + Q(t < r <= c t) + c t P(r > c t) with r = q/p on supp p (r = 0 off supp p, where p = q = 0
    contribute nothing).  g is linear between consecutive candidates {r_k} U {r_k / c} U {lo, 1}, so evaluating it at
    every candidate and interpolating inside the bracketing piece is exact up to rounding."""
    k = p.shape[0]
    pos = p > 0
    r = torch.where(pos, q / torch.where(pos, p, torch.ones_like(p)), torch.zeros_like(p))
    rs, perm = torch.sort(r, dim=-1)
    ps = torch.gather(p, -1, perm)
    qs = torch.gather(q, -1, perm)
    z = torch.zeros(k, 1, dtype=F64, device=p.device)
    Pp = torch.cat([z, torch.cumsum(ps, -1)], -1)                    # Pp[i] = sum of p over the i smallest r
    Pq = torch.cat([z, torch.cumsum(qs, -1)], -1)
    Sp = torch.cat([torch.flip(torch.cumsum(torch.flip(ps, [-1]), -1), [-1]), z], -1)   # Sp[i] = sum over r[i:]
    Ptot = Pp[:, -1:]
    ends = torch.tensor([lo, 1.0], dtype=F64, device=p.device).expand(k, 2)
    t = torch.cat([rs, rs / c, ends], -1).clamp(lo, 1.0).contiguous()
    iL = torch.searchsorted(rs, t, right=True)                       # #{r <= t}
    iU = torch.searchsorted(rs, (t * c).contiguous(), right=True)    # #{r <= c t}
    # the upper-clip mass P(r > c t) is a SUFFIX sum (no cancellation when it is tiny and c is huge)
    g = t * torch.gather(Pp, -1, iL) + (torch.gather(Pq, -1, iU) - torch.gather(Pq, -1, iL)) \
        + c * t * torch.gather(Sp, -1, iU)
    le = g <= Ptot
    ninf = torch.full_like(g, -math.inf)
    pinf = torch.full_like(g, math.inf)
    t_lo = torch.where(le, t, ninf).amax(-1, keepdim=True)
    g_lo = torch.where(le, g, ninf).amax(-1, keepdim=True)
    t_hi = torch.where(le, pinf, t).amin(-1, keepdim=True)
    g_hi = torch.where(le, pinf, g).amin(-1, keepdim=True)
    # g(lo) <= Ptot <= g(1) in exact arithmetic; guard the rounding cases.
    t_lo = torch.where(torch.isfinite(t_lo), t_lo, torch.full_like(t_lo, lo))
    g_lo = torch.where(torch.isfinite(g_lo), g_lo, Ptot)
    ok = torch.isfinite(t_hi) & (g_hi > g_lo)
    A = torch.where(ok, t_lo + (Ptot - g_lo) * (torch.where(ok, t_hi, t_lo) - t_lo)
                    / torch.where(ok, g_hi - g_lo, torch.ones_like(g_hi)), t_lo)
    return A.clamp(lo, 1.0)


def _solve_A_bisect(p, q, c, lo, iters=80):
    """Fixed-iteration batched bisection of ln A on [-s, 0] (float64): |ln A - ln A*| <= s 2^-iters, i.e. RELATIVE
    precision in A (the upper clip c A p amplifies an absolute error in A by c = e^s, so plain bisection on [e^-s, 1]
    to 1e-12 is not enough for large s)."""
    k = p.shape[0]
    a = torch.full((k, 1), math.log(lo), dtype=F64, device=p.device)
    b = torch.zeros((k, 1), dtype=F64, device=p.device)
    Ptot = p.sum(-1, keepdim=True)
    for _ in range(iters):
        mid = 0.5 * (a + b)
        m = torch.exp(mid)
        gm = torch.minimum(torch.maximum(q, m * p), c * m * p).sum(-1, keepdim=True)
        low = gm <= Ptot
        a = torch.where(low, mid, a)
        b = torch.where(low, b, mid)
    return torch.exp(0.5 * (a + b))


# ------------------------------------------------------------------------------------------------ the law
def tilt_law(p, q, s, method="sort"):
    """p, q: [B, V] (or [V]) probability rows (any float dtype; renormalised in float64).  s in [0, inf].
    Returns (M, A, beta, kl_mp, kl_mq): M [B, V] float64 (rows sum to 1), the others [B] float64.
    At s = inf, A is not defined by the clip formula and is returned as 0 (see module docstring)."""
    s = _parse_s(s)
    squeeze = p.dim() == 1
    if squeeze:
        p, q = p[None], q[None]
    P, Q = _rows(p), _rows(q)
    pos = P > 0
    Qs = torch.where(pos, Q, torch.zeros_like(Q))            # q restricted to supp p
    k = P.shape[0]
    if s == 0:
        M = P.clone()
        A = torch.ones(k, dtype=F64, device=P.device)
    elif math.isinf(s):
        Z = Qs.sum(-1, keepdim=True)
        M = torch.where(Z > 0, Qs / torch.where(Z > 0, Z, torch.ones_like(Z)), P)
        A = torch.zeros(k, dtype=F64, device=P.device)
    else:
        se = min(s, EXP_CAP)
        c, lo = math.exp(se), math.exp(-se)
        if method == "sort":
            A2 = _solve_A_sort(P, Qs, c, lo)
        elif method == "bisect":
            A2 = _solve_A_bisect(P, Qs, c, lo)
        else:
            raise ValueError(method)
        M = torch.minimum(torch.maximum(Qs, A2 * P), c * A2 * P)   # = 0 off supp p (P = Qs = 0 there)
        M = M / M.sum(-1, keepdim=True)
        A = A2.squeeze(-1)
    beta = torch.minimum(M, Q).sum(-1)
    kl_mp = kl_rows(M, P)
    kl_mq = kl_rows(M, Q)
    if s == 0:
        kl_mp = torch.zeros_like(kl_mp)
    out = (M, A, beta, kl_mp, kl_mq)
    if squeeze:
        out = tuple(x[0] for x in out)
    return out


def tilt_stats(M, p, q):
    """Diagnostics for normalised float64 rows: s_eff = max - min of ln(M/p) over supp M (realised tilt span,
    <= s), qoff = q mass outside supp p (the s = inf law drops it), mzero = M mass outside supp p (always 0)."""
    P, Q = _rows(p), _rows(q)
    sup = (M > 0) & (P > 0)
    one = torch.ones_like(M)
    lr = torch.log(torch.where(sup, M / torch.where(sup, P, one), one))
    s_eff = torch.where(sup, lr, torch.full_like(lr, -math.inf)).amax(-1) \
        - torch.where(sup, lr, torch.full_like(lr, math.inf)).amin(-1)
    qoff = torch.where(P > 0, torch.zeros_like(Q), Q).sum(-1)
    mzero = torch.where(P > 0, torch.zeros_like(M), M).sum(-1)
    return dict(s_eff=s_eff, qoff=qoff, mzero=mzero)


# ------------------------------------------------------------------------------------------------ sampling
def sample_tokens(P, generator=None):
    """[B, V] nonnegative rows -> [B, 1] int64, via torch.multinomial(P, 1) exactly as the official LlamaGen
    sampler (generate.sample) draws; generator=None uses the global RNG of P's device (as the official sampler)."""
    if generator is None:
        return torch.multinomial(P, num_samples=1)
    return torch.multinomial(P, num_samples=1, generator=generator)


def tilt_step(p, q, s, generator=None, method="sort", stats=True):
    """One lockstep position.  p, q: [B, V] official probs (float32 for LlamaGen).  Returns (tokens [B, 1] int64,
    info dict of [B] float64 tensors: A, beta, kl_mp, kl_mq, s_eff, qoff).
    Sampling tensor: s = 0 -> p itself; s = inf -> q itself on rows where q has no mass off supp p (else M);
    otherwise M cast to p.dtype.  One multinomial call on a [B, V] tensor of dtype p.dtype per position, for
    every s, so RNG consumption is identical to the official sampler."""
    s = _parse_s(s)
    M, A, beta, kl_mp, kl_mq = tilt_law(p, q, s, method=method)
    if s == 0:
        src = p
    elif math.isinf(s):
        keep = ~((p == 0) & (q > 0)).any(-1, keepdim=True)
        src = torch.where(keep, q.to(p.dtype), M.to(p.dtype))
    else:
        src = M.to(p.dtype)
    tok = sample_tokens(src, generator)
    info = dict(A=A, beta=beta, kl_mp=kl_mp, kl_mq=kl_mq)
    if stats:
        info.update({k: v for k, v in tilt_stats(M, p, q).items() if k != "mzero"})
    return tok, info
