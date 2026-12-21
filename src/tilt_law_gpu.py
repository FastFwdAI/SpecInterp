"""Device-resident port of tilt_interp/tilt_law.py (b = 1 TILT clip law), for CUDA float64 node plans.

Same law, same exact A solver (sort + prefix sums over the breakpoints {q/p} U {q/(e^s p)}, then linear interpolation
inside the bracketing piece), same end points (s = 0: M = p; s = inf: q restricted to supp p, renormalised), same KL
formula (sum_{ref>0} ref phi(M/ref), Taylor series near 1).  The library file lib/tilt_interp/tilt_law.py is NOT
modified (md5 66a3e161...); this module re-implements it so that it can run on the GPU without host synchronisation:

  * the only host<->device traffic of the library version, torch.tensor([lo, 1.0], device=...) (a pageable H2D copy,
    which synchronises the stream and is not allowed inside a CUDA-graph capture), is replaced by torch.full / ones;
  * clip_law(p, q, s) returns only what the node plans need, (M, A, KL(M||p)), skipping beta and KL(M||q);
  * everything is batched over rows [B, V] (a [V] input is treated as one row and squeezed back).

Numerics: float64 throughout (inputs of any float dtype are converted).  On a CPU tensor this module performs the same
operations as tilt_law.py up to the H2D detail, i.e. bitwise the same M / A / kl (tested); on CUDA the cumulative sums
and reductions round differently (agreement ~1e-16 relative, tested to <= 1e-12 on real and synthetic nodes).
"""
from __future__ import annotations

import math

import torch

EXP_CAP = 700.0          # finite s > 700 is evaluated at s = 700 (as tilt_law.py)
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
    """r ln r - r + 1 >= 0, Taylor series near r = 1, = 1 at r = 0 (as tilt_law._phi)."""
    d = r - 1.0
    safe = torch.where(r > 0, r, torch.ones_like(r))
    direct = torch.where(r > 0, r * torch.log(safe) - d, torch.ones_like(r))
    d2 = d * d
    series = d2 * (0.5 - d / 6.0 + d2 / 12.0 - d2 * d / 20.0)
    return torch.where(d.abs() < 1e-3, series, direct)


def kl_rows(M, ref):
    """KL(M || ref) per row (normalised float64 rows); +inf if M > 0 where ref = 0 (as tilt_law.kl_rows)."""
    pos = ref > 0
    r = torch.where(pos, M / torch.where(pos, ref, torch.ones_like(ref)), torch.ones_like(ref))
    val = torch.where(pos, ref * _phi(r), torch.zeros_like(ref)).sum(-1)
    off = ((M > 0) & ~pos).any(-1)
    return torch.where(off, torch.full_like(val, math.inf), val)


def _solve_A_sort(p, q, c, lo):
    """Exact A for normalised float64 rows p, q (q zeroed off supp p), c = e^s > 1, lo = e^-s (tilt_law._solve_A_sort
    without the host round trip)."""
    k = p.shape[0]
    pos = p > 0
    r = torch.where(pos, q / torch.where(pos, p, torch.ones_like(p)), torch.zeros_like(p))
    rs, perm = torch.sort(r, dim=-1)
    ps = torch.gather(p, -1, perm)
    qs = torch.gather(q, -1, perm)
    z = torch.zeros(k, 1, dtype=F64, device=p.device)
    Pp = torch.cat([z, torch.cumsum(ps, -1)], -1)
    Pq = torch.cat([z, torch.cumsum(qs, -1)], -1)
    Sp = torch.cat([torch.flip(torch.cumsum(torch.flip(ps, [-1]), -1), [-1]), z], -1)
    Ptot = Pp[:, -1:]
    ends = torch.cat([torch.full((k, 1), lo, dtype=F64, device=p.device),
                      torch.ones((k, 1), dtype=F64, device=p.device)], -1)
    t = torch.cat([rs, rs / c, ends], -1).clamp(lo, 1.0).contiguous()
    iL = torch.searchsorted(rs, t, right=True)
    iU = torch.searchsorted(rs, (t * c).contiguous(), right=True)
    g = t * torch.gather(Pp, -1, iL) + (torch.gather(Pq, -1, iU) - torch.gather(Pq, -1, iL)) \
        + c * t * torch.gather(Sp, -1, iU)
    le = g <= Ptot
    ninf = torch.full_like(g, -math.inf)
    pinf = torch.full_like(g, math.inf)
    t_lo = torch.where(le, t, ninf).amax(-1, keepdim=True)
    g_lo = torch.where(le, g, ninf).amax(-1, keepdim=True)
    t_hi = torch.where(le, pinf, t).amin(-1, keepdim=True)
    g_hi = torch.where(le, pinf, g).amin(-1, keepdim=True)
    t_lo = torch.where(torch.isfinite(t_lo), t_lo, torch.full_like(t_lo, lo))
    g_lo = torch.where(torch.isfinite(g_lo), g_lo, Ptot)
    ok = torch.isfinite(t_hi) & (g_hi > g_lo)
    A = torch.where(ok, t_lo + (Ptot - g_lo) * (torch.where(ok, t_hi, t_lo) - t_lo)
                    / torch.where(ok, g_hi - g_lo, torch.ones_like(g_hi)), t_lo)
    return A.clamp(lo, 1.0)


def _solve_A_bisect(p, q, c, lo, iters=80):
    """fixed-iteration batched bisection of ln A on [-s, 0] (as tilt_law._solve_A_bisect)."""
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


def tilt_law(p, q, s, method="sort"):
    """Drop-in for tilt_law.tilt_law: p, q [B, V] (or [V]); returns (M, A, beta, kl_mp, kl_mq), float64, no host
    synchronisation (s is a python number)."""
    s = _parse_s(s)
    squeeze = p.dim() == 1
    if squeeze:
        p, q = p[None], q[None]
    P, Q = _rows(p), _rows(q)
    pos = P > 0
    Qs = torch.where(pos, Q, torch.zeros_like(Q))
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
        M = torch.minimum(torch.maximum(Qs, A2 * P), c * A2 * P)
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


def clip_law(p, q, s):
    """The part of tilt_law() the node plans use: (M [B, V], A [B], KL(M||p) [B]) for finite s > 0, rows p, q of any
    float dtype (renormalised in float64 exactly as tilt_law does).  Same operations as tilt_law(method='sort')."""
    s = _parse_s(s)
    if not (s > 0 and math.isfinite(s)):
        raise ValueError(f"clip_law needs a finite s > 0, got {s}")
    squeeze = p.dim() == 1
    if squeeze:
        p, q = p[None], q[None]
    P, Q = _rows(p), _rows(q)
    pos = P > 0
    Qs = torch.where(pos, Q, torch.zeros_like(Q))
    se = min(s, EXP_CAP)
    c, lo = math.exp(se), math.exp(-se)
    A2 = _solve_A_sort(P, Qs, c, lo)
    M = torch.minimum(torch.maximum(Qs, A2 * P), c * A2 * P)
    M = M / M.sum(-1, keepdim=True)
    out = (M, A2.squeeze(-1), kl_rows(M, P))
    if squeeze:
        out = tuple(x[0] for x in out)
    return out
