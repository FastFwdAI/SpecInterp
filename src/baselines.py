"""Published lossy node verifiers (baselines) for the static token tree, torch float64, CPU reference.

Same interface as verifiers.py (plan -> decide on the K children in draw order; never looks below the node).

  mix:<lam>      static mixture target (DIVERSED with a constant weight, "Mixture" in the paper):
                 T = (1 - lam) p + lam q, then SpecInfer RRS on T (exact for any target).  lam = 0: lossless
                 (SpecInfer); lam = 1: M = q (small model).
  cascade:<c>    speculative cascades, max-probability-difference deferral rule ("Diff", Narasimhan et al., ICLR 2025):
                 the node target is p if max q < max p - c (defer to the large model), else q; then RRS on that target.
                 c = -1: always p (lossless); c = 1: always q.
  lenient:<l>    lenience: SpecInfer's lossless residual chain P_0 = p, P_{j+1} = norm((P_j - q)_+), child j accepted
                 w.p. min(1, P_j(y) / (l q(y))); after K rejections y ~ P_K.  l = 1: SpecInfer; l -> 0: q.
                 The multi-candidate form is our adaptation of the single-draft rule.
  cactus:<delta> Cactus (Hao & Mou, ICLR 2026); K >= 2 is OUR extension (lenient convention): child j tested against
                 P_j (the lossless chain) with gamma_j = min(P_j + sqrt(2 delta P_j (1 - P_j)), 1): accept w.p.
                 min(1, gamma_j(y) / q(y)); after K rejections the residual of ONE single-draft Cactus step on P_{K-1}
                 with the last rejected child x_K.  delta = 0: SpecInfer; delta -> inf: q.

Knobs: every baseline goes from the large model (lossless or no-speed-up end) to the small model q at its other end.
The plan carries the exact emitted law M, beta = P(a child is accepted) and kl = KL(M || p) (for logs / tests).

Batched rounds (round_gpu, round_mode='batched'): batch_level(kind, knob, P, Q, Y, K) gives the acceptance table
[n, K] of every candidate node's children Y and its fallback law [n, V] with torch row operations and no host
synchronisation (CUDA-graph capturable); round_gpu then draws the fallback tokens and walks the tree with the code it
uses for SpecInfer.  The table is elementwise the float64 value decide() computes (min(1, R_j(y)/q(y)) etc.); the
residual chain is a row reduction, so it agrees with the 1-D sequential path to rounding (a decision can differ only
if a uniform falls within that rounding).  -1 marks a child with q(y) <= 0 (the walk raises there).
"""
from __future__ import annotations

import math

import torch

F64 = torch.float64
KINDS = ("mix", "cascade", "lenient", "cactus")
RRS_KINDS = ("mix", "cascade")          # target T, then SpecInfer RRS on T


def parse(v):
    """'kind:<knob>' or (kind, knob) with kind in KINDS -> (kind, knob); anything else -> None."""
    if isinstance(v, (tuple, list)) and len(v) == 2 and v[0] in KINDS:
        kind, knob = v[0], float(v[1])
    elif isinstance(v, str) and v.partition(":")[0] in KINDS:
        head, sep, tail = v.partition(":")
        if sep != ":" or ":" in tail:
            raise ValueError(f"expected '{head}:<knob>', got {v!r}")
        try:
            kind, knob = head, float(tail)
        except ValueError:
            raise ValueError(f"expected '{head}:<knob>', got {v!r}") from None
    else:
        return None
    _check(kind, knob)
    return kind, knob


def _check(kind, k):
    if math.isnan(k):
        raise ValueError(f"{kind}: knob is nan")
    if kind == "mix" and not 0.0 <= k <= 1.0:
        raise ValueError(f"mix: lam in [0, 1], got {k}")
    if kind == "cascade" and not math.isfinite(k):
        raise ValueError(f"cascade: finite c, got {k}")
    if kind == "lenient" and not (0.0 < k <= 1.0):
        raise ValueError(f"lenient: l in (0, 1], got {k}")
    if kind == "cactus" and k < 0.0:
        raise ValueError(f"{kind}: knob >= 0, got {k}")


class BLPlan:
    """kind, K, p, q, knob (also as s, for logs), M (exact emitted law), beta, kl = KL(M||p);
    T (RRS target, mix / cascade), chain (list P_0..P_K, lenient / cactus)."""
    __slots__ = ("kind", "K", "p", "q", "knob", "s", "M", "beta", "kl", "T", "chain")

    def __init__(self, **kw):
        for k in self.__slots__:
            setattr(self, k, kw.get(k))


# ------------------------------------------------------------------------------------------------ building blocks
def _next(P, q):
    R = torch.clamp(P - q, min=0.0)
    t = float(R.sum())
    return R / t if t > 0 else P


def _chain(p, q, K):
    P = [p]
    for _ in range(K):
        P.append(_next(P[-1], q))
    return P


def _rrs_af(T, q, K):
    """(A, F) of SpecInfer RRS on target T."""
    A = torch.zeros_like(T)
    P, W = T, 1.0
    for _ in range(K):
        acc = torch.minimum(q, P)
        A = A + W * acc
        W *= max(0.0, 1.0 - float(acc.sum()))
        P = _next(P, q)
    sP = float(P.sum())
    F = (W / sP) * P if sP > 0 else torch.zeros_like(T)
    return A, F


def cactus_gamma(P, delta):
    if math.isinf(delta):
        return torch.where(P > 0, torch.ones_like(P), torch.zeros_like(P))
    return torch.clamp(P + torch.sqrt((2.0 * delta) * torch.clamp(P * (1.0 - P), min=0.0)), max=1.0)


def _gamma1(P, delta):
    if math.isinf(delta):
        return 1.0 if P > 0.0 else 0.0
    return min(P + math.sqrt((2.0 * delta) * max(P * (1.0 - P), 0.0)), 1.0)


def _residual_mix(pi, q, g, w):
    """sum_n w_n norm((h_n - q)_+), h_n(n) = g(n), h_n(y) = c_n pi(y), c_n = (1 - g(n)) / (1 - pi(n)),
    in O(V log V)."""
    R = torch.zeros_like(pi)
    A = torch.nonzero(w > 0.0).flatten()
    if A.numel() == 0:
        return R
    wn = w[A]
    c = torch.clamp((1.0 - g[A]) / (1.0 - pi[A]), 0.0, 1.0)
    S = torch.nonzero(q < pi).flatten()
    if S.numel() == 0:
        return R
    piS, qS = pi[S], q[S]
    rho = qS / piS
    o = torch.argsort(rho)
    rs = rho[o].contiguous()
    z = torch.zeros(1, dtype=pi.dtype, device=pi.device)
    Pc = torch.cat((z, torch.cumsum(piS[o], 0)))
    Qc = torch.cat((z, torch.cumsum(qS[o], 0)))
    k = torch.searchsorted(rs, c.contiguous(), right=False)
    Zn = torch.maximum(c * Pc[k] - Qc[k], wn)
    ca, cb = wn * c / Zn, wn / Zn
    oc = torch.argsort(c)
    cs = c[oc].contiguous()
    SA = torch.cat((torch.flip(torch.cumsum(torch.flip(ca[oc], [0]), 0), [0]), z))
    SB = torch.cat((torch.flip(torch.cumsum(torch.flip(cb[oc], [0]), 0), [0]), z))
    i = torch.searchsorted(cs, rho.contiguous(), right=True)
    R[S] = torch.clamp(piS * SA[i] - qS * SB[i], min=0.0)
    return R


def _cactus_af(p, q, K, delta, chain):
    A = torch.zeros_like(p)
    C = 1.0
    for j in range(K):
        P = chain[j]
        g = cactus_gamma(P, delta)
        A = A + C * torch.minimum(q, g)
        w = torch.clamp(q - g, min=0.0)
        rej = float(w.sum())
        if j == K - 1:
            F = C * _residual_mix(P, q, g, w) if C * rej > 0.0 else torch.zeros_like(p)
            return A, F
        C *= rej
        if C <= 0.0:
            return A, torch.zeros_like(p)
    raise AssertionError("unreachable")


def _kl(M, p):
    m = M > 0
    if bool((p[m] <= 0).any()):
        return math.inf
    return max(float((M[m] * torch.log(M[m] / p[m])).sum()), 0.0)


# ------------------------------------------------------------------------------------------------ plan / decide
def node_af(kind, knob, p, q, K):
    """(A, F, aux): accepted / fallback parts of the emitted law (sum A = beta) and the plan's auxiliary fields."""
    if kind in RRS_KINDS:
        if kind == "mix":
            T = (1.0 - knob) * p + knob * q
        else:
            T = p if float(q.max()) < float(p.max()) - knob else q
        A, F = _rrs_af(T, q, K)
        return A, F, dict(T=T)
    chain = _chain(p, q, K)
    if kind == "lenient":
        A = torch.zeros_like(p)
        c = 1.0
        for j in range(K):
            acc = torch.minimum(q, chain[j] / knob)
            A = A + c * acc
            c *= max(0.0, 1.0 - float(acc.sum()))
        PK = chain[K]
        s = float(PK.sum())
        return A, ((c / s) * PK if s > 0 else torch.zeros_like(p)), dict(chain=chain)
    if kind == "cactus":
        A, F = _cactus_af(p, q, K, knob, chain)
        return A, F, dict(chain=chain)
    raise ValueError(kind)


def plan_node(kind, knob, p, q, K, need_beta=True):
    p = p.to(F64)
    q = q.to(F64)
    p, q = p / p.sum(), q / q.sum()
    A, F, aux = node_af(kind, float(knob), p, q, int(K))
    M = A + F
    return BLPlan(kind=kind, K=int(K), p=p, q=q, knob=float(knob), s=float(knob), M=M, beta=float(A.sum()),
                  kl=_kl(M, p), **aux)


def decide(plan, children, rng):
    """(k, token): k = index of the accepted child or -1 (fallback)."""
    q, kind = plan.q, plan.kind
    for y in children:
        if float(q[y]) <= 0:
            raise RuntimeError(f"child {y} has q = 0")
    if kind in RRS_KINDS:
        R = plan.T
        for j, y in enumerate(children):
            if rng.bernoulli(min(1.0, float(R[y]) / float(q[y]))):
                return j, y
            R = _next(R, q)
        return -1, rng.categorical(R)
    ch = plan.chain
    if kind == "lenient":
        for j, y in enumerate(children):
            if rng.bernoulli(min(1.0, float(ch[j][y]) / (plan.knob * float(q[y])))):
                return j, y
        return -1, rng.categorical(ch[plan.K])
    if kind == "cactus":
        for j, y in enumerate(children):
            if rng.bernoulli(min(1.0, _gamma1(float(ch[j][y]), plan.knob) / float(q[y]))):
                return j, y
        P = ch[plan.K - 1]
        x = children[-1]
        pix = float(P[x])
        g = _gamma1(pix, plan.knob)
        h = P * ((1.0 - g) / (1.0 - pix)) if pix < 1.0 else torch.zeros_like(P)
        h = h.clone()
        h[x] = g
        w = torch.clamp(h - q, min=0.0)
        if not float(w.sum()) > 0.0:                    # impossible in exact arithmetic (as sample_cactus)
            w = torch.clamp(P - q, min=0.0)
            if not float(w.sum()) > 0.0:
                w = P
        return -1, rng.categorical(w)
    raise ValueError(kind)


# ------------------------------------------------------------------------------------------------ batched (round_gpu)
def _next_rows(R, Q):
    """one residual step per row, sync-free: norm((R - Q)_+), the row kept where it has no mass (as _next)."""
    Rn = torch.clamp(R - Q, min=0.0)
    t = Rn.sum(1, keepdim=True)
    return torch.where(t > 0, Rn / torch.where(t > 0, t, torch.ones_like(t)), R)


def _gamma_rows(X, delta):
    if math.isinf(delta):
        return torch.where(X > 0, torch.ones_like(X), torch.zeros_like(X))
    return torch.clamp(X + torch.sqrt((2.0 * delta) * torch.clamp(X * (1.0 - X), min=0.0)), max=1.0)


def _mark_q0(a, qy):
    return torch.where(qy > 0, a, torch.full_like(a, -1.0))


def batch_level(kind, knob, P, Q, Y, K):
    """(table a [n, K], fallback laws W [n, V]) of n candidate nodes: P, Q [n, V] (any nonnegative rows, normalised
    here as plan_node does), Y [n, K] long, the children in draw order.  No host synchronisation."""
    knob = float(knob)
    P = P.to(F64)
    Q = Q.to(F64)
    P = P / P.sum(1, keepdim=True)
    Q = Q / Q.sum(1, keepdim=True)
    qy = Q.gather(1, Y)
    if kind in RRS_KINDS:
        if kind == "mix":
            R = (1.0 - knob) * P + knob * Q
        else:
            defer = Q.max(1, keepdim=True).values < P.max(1, keepdim=True).values - knob
            R = torch.where(defer, P, Q)
    else:
        R = P
    cols, prev = [], R
    for j in range(K):
        Ry = R.gather(1, Y[:, j:j + 1])
        if kind == "lenient":
            cols.append(torch.clamp(Ry / (knob * qy[:, j:j + 1]), max=1.0))
        elif kind == "cactus":
            cols.append(torch.clamp(_gamma_rows(Ry, knob) / qy[:, j:j + 1], max=1.0))
        else:
            cols.append(torch.clamp(Ry / qy[:, j:j + 1], max=1.0))
        prev = R
        if j < K - 1 or kind != "cactus":
            R = _next_rows(R, Q)
    a = _mark_q0(torch.cat(cols, 1), qy)
    if kind != "cactus":
        return a, R                                          # R = the chain's R_K (fallback of RRS and lenient)
    # cactus: residual of one single-draft step on P_{K-1} (= prev) with the last child x = Y[:, K-1]
    x = Y[:, K - 1:K]
    pix = prev.gather(1, x)
    g = _gamma_rows(pix, knob)
    lt1 = pix < 1.0
    h = torch.where(lt1, prev * ((1.0 - g) / torch.where(lt1, 1.0 - pix, torch.ones_like(pix))), torch.zeros_like(prev))
    h = h.scatter(1, x, g)
    w = torch.clamp(h - Q, min=0.0)
    w2 = torch.clamp(prev - Q, min=0.0)
    W = torch.where((w.sum(1, keepdim=True) > 0), w, torch.where(w2.sum(1, keepdim=True) > 0, w2, prev))
    return a, W
