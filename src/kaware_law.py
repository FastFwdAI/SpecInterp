"""kaware_law: the K-aware clip law for a K = 2 SpecInfer (RRS) node -- batched, fixed shapes, fixed step count.

    M = P * clip(c Q/P, A, A e^s)   (rows sum to 1),      c = 2 - b1(M),   b1(M) = sum_y min(M_y, Q_y)

(c = 1: the K = 1 clip law of lib/tilt_interp/tilt_law.py; the fixed point in c is the K-aware law).

Identity used:  clip(c q, A p, A e^s p) = c * clip(q, a p, a e^s p)  with  a = A / c,  so the law is the K = 1 root
equation with target mass 1/c:
        G(a) := sum_y clip(q_y, a p_y, a e^s p_y) = Ptot / c ,       M = clip(q, a p, a e^s p) / G(a).
G does NOT depend on c.  It is evaluated once at its 2V + 2 breakpoint candidates {r_k} U {r_k e^-s} U {e^-s / 2, 1}
(one sort + prefix sums: the formulas of tilt_law._solve_A_sort, copied; tilt_law.py is not touched).  Every
fixed-point step is then: a masked amax / amin over those precomputed values (the bracketing linear piece), a linear
interpolation, one elementwise clip and two row sums.  No sort, searchsorted or gather inside the loop.
Bracket: for every c in [1, 2],  G(e^-s / 2) <= 1/2 <= 1/c <= 1 <= G(1), so [e^-s / 2, 1] brackets the root for all c
(a lies in [e^-s / c, 1 / c]).

Graph-capture contract: P, Q are [B, V] tensors of a fixed shape; s and iters are Python numbers (compile-time
constants of the graph); the code below has no .item() / float() / bool() of a tensor, no early break, no
data-dependent Python branch, no boolean-mask indexing, no nonzero: only sort, gather, cumsum, flip, cat,
searchsorted, where, amax, amin, minimum, maximum, sum and arithmetic.

Iteration convention (= kaware_fp):  c_0 = 1;  M_n = law(c_n);  c_{n+1} = 2 - b1(M_n).
kaware(P, Q, s, iters) returns M_iters (iters + 1 root solves; iters = 0 is the K = 1 clip law).
RRS is exact for whatever M is used: truncating the iteration costs optimality only, never correctness; ln(M/p) has
span <= s and KL(M||p) <= kappa(s) <= s^2/8 for EVERY c (so for every iters).
"""
from __future__ import annotations

import math

import torch

F64 = torch.float64
EXP_CAP = 700.0        # same convention as tilt_law.EXP_CAP: finite s > 700 is evaluated at s = 700


def prep(P, Q, s):
    """c-independent part.  P, Q: [B, V] nonnegative rows (any float dtype; renormalised in float64), 0 < s < inf.
    Returns the state dict used by step()."""
    se = min(float(s), EXP_CAP)
    es = math.exp(se)
    lo2 = 0.5 * math.exp(-se)
    P = P.to(F64)
    Q = Q.to(F64)
    P = P / P.sum(-1, keepdim=True)
    Q = Q / Q.sum(-1, keepdim=True)
    pos = P > 0
    one = torch.ones_like(P)
    zero = torch.zeros_like(P)
    Qs = torch.where(pos, Q, zero)                                   # q restricted to supp p
    r = torch.where(pos, Qs / torch.where(pos, P, one), zero)
    rs, perm = torch.sort(r, dim=-1)
    ps = torch.gather(P, -1, perm)
    qs = torch.gather(Qs, -1, perm)
    B = P.shape[0]
    z = torch.zeros(B, 1, dtype=F64, device=P.device)
    Pp = torch.cat([z, torch.cumsum(ps, -1)], -1)                    # Pp[i] = p mass of the i smallest r
    Pq = torch.cat([z, torch.cumsum(qs, -1)], -1)
    Sp = torch.cat([torch.flip(torch.cumsum(torch.flip(ps, [-1]), -1), [-1]), z], -1)   # suffix sums of p
    Ptot = Pp[:, -1:]
    ends = torch.cat([torch.full((B, 1), lo2, dtype=F64, device=P.device),
                      torch.ones(B, 1, dtype=F64, device=P.device)], -1)      # no host -> device copy
    t = torch.cat([rs, rs / es, ends], -1).clamp(lo2, 1.0).contiguous()
    iL = torch.searchsorted(rs, t, right=True)                       # #{r <= t}
    iU = torch.searchsorted(rs, (t * es).contiguous(), right=True)   # #{r <= e^s t}
    g = t * torch.gather(Pp, -1, iL) + (torch.gather(Pq, -1, iU) - torch.gather(Pq, -1, iL)) \
        + es * t * torch.gather(Sp, -1, iU)                          # G at every candidate
    return dict(P=P, Q=Q, Qs=Qs, t=t, g=g, Ptot=Ptot, es=es, lo2=lo2)


def step(st, c):
    """one fixed-point step: c [B, 1] -> (M [B, V] = law(c), c_next [B, 1] = 2 - b1(M), a [B, 1] = A / c)."""
    return step_err(st, c)[:3]


def step_err(st, c):
    """step() + err [B, 1]: post-hoc L1 bound 2 |Z - Ptot/c| / (Ptot/c) of the root solve (k1_triton's aux 'err')."""
    t, g, Ptot, es, lo2 = st["t"], st["g"], st["Ptot"], st["es"], st["lo2"]
    P, Q, Qs = st["P"], st["Q"], st["Qs"]
    target = Ptot / c
    le = g <= target
    ninf = torch.full_like(g, -math.inf)
    pinf = torch.full_like(g, math.inf)
    t_lo = torch.where(le, t, ninf).amax(-1, keepdim=True)
    g_lo = torch.where(le, g, ninf).amax(-1, keepdim=True)
    t_hi = torch.where(le, pinf, t).amin(-1, keepdim=True)
    g_hi = torch.where(le, pinf, g).amin(-1, keepdim=True)
    t_lo = torch.where(torch.isfinite(t_lo), t_lo, torch.full_like(t_lo, lo2))     # rounding guards (as tilt_law)
    g_lo = torch.where(torch.isfinite(g_lo), g_lo, target)
    ok = torch.isfinite(t_hi) & (g_hi > g_lo)
    a = torch.where(ok, t_lo + (target - g_lo) * (torch.where(ok, t_hi, t_lo) - t_lo)
                    / torch.where(ok, g_hi - g_lo, torch.ones_like(g_hi)), t_lo)
    a = a.clamp(lo2, 1.0)
    M = torch.minimum(torch.maximum(Qs, a * P), (es * a) * P)        # = 0 off supp p
    Z = M.sum(-1, keepdim=True)
    M = M / Z
    b1 = torch.minimum(M, Q).sum(-1, keepdim=True)
    c_next = (2.0 - b1).clamp(1.0, 2.0)
    err = 2.0 * (Z - target).abs() / target
    return M, c_next, a, err


def kaware(P, Q, s, iters=6, info=False):
    """K-aware clip law for K = 2 RRS nodes.  P (target), Q (drafter): [B, V]; s > 0 finite (s = 0 returns P);
    iters = FIXED number of fixed-point steps after the K = 1 law (default 6; 0 gives the K = 1 clip law).
    Returns M [B, V] float64; with info=True: (M, c [B] = 2 - b1(M), A [B] = clip level in the tilt_law
    convention (M = P clip(c_used Q/P, A, A e^s) / Z), hist [B, iters + 1] = c_1 .. c_{iters+1})."""
    if float(s) == 0.0:                                              # knob-level branch (not data dependent)
        M = P.to(F64)
        M = M / M.sum(-1, keepdim=True)
        if not info:
            return M
        b1 = torch.minimum(M, Q.to(F64) / Q.to(F64).sum(-1, keepdim=True)).sum(-1)
        return M, 2.0 - b1, torch.ones_like(b1), (2.0 - b1)[:, None]
    if not math.isfinite(float(s)) or float(s) < 0:
        raise ValueError(f"kaware needs a finite s >= 0, got {s}")
    st = prep(P, Q, s)
    c = torch.ones_like(st["Ptot"])
    hist = []
    for _ in range(int(iters) + 1):                                  # fixed trip count
        c_used = c
        M, c, a = step(st, c_used)
        hist.append(c)
    if not info:
        return M
    return M, c[:, 0], (a * c_used)[:, 0], torch.cat(hist, -1)


def kaware_target(P, Q, s, iters=6):
    """(M, err) in the return convention of tilt_mcsd.target: M [B, V] float64, err [B] = post-hoc L1 bound
    of the last root solve (inf if M is not finite / negative); compare with k1_triton.FLAG_TOL like clip_law_only's.
    iters: int (fixed-point steps, the truncated law) or the string 'exact' (the converged law, kaware_exact)."""
    if float(s) == 0.0:
        M = kaware(P, Q, s, 0)
        return M, torch.zeros(M.shape[:-1], dtype=M.dtype, device=M.device)
    if not math.isfinite(float(s)) or float(s) < 0:
        raise ValueError(f"kaware needs a finite s >= 0, got {s}")
    if iters == "exact":                                             # converged fixed point (kaware_exact)
        M, _c, _A, err = kaware_exact(P, Q, s, info=True)
        valid = torch.isfinite(M).all(-1) & (M >= 0).all(-1) & torch.isfinite(err)
        return M, torch.where(valid, err, torch.full_like(err, math.inf))
    st = prep(P, Q, s)
    c = torch.ones_like(st["Ptot"])
    for _ in range(int(iters) + 1):                                  # fixed trip count
        M, c, a, err = step_err(st, c)
    err = err[:, 0]
    valid = torch.isfinite(M).all(-1) & (M >= 0).all(-1) & torch.isfinite(err)
    return M, torch.where(valid, err, torch.full_like(err, math.inf))


# ------------------------------------------------------------------------------------------------ exact fixed point
# The fixed point needs no iteration in c.  With u = A e^s (the upper clip level of M/p) and r = q/p:
#   b1(M) = sum_y min(q_y, u p_y)                         (lower / middle band: M >= q; upper band: M = u p)
#   c = 2 - b1 = C(u) := 1 + qoff + sum_{r > u} (q - u p)   (nonincreasing in u; qoff = q mass off supp p)
#   normalisation:  Phi(u) := sum_y clip(C(u) q_y, u e^-s p_y, u p_y) - 1 = 0.
# Phi is continuous and NONDECREASING:  dPhi/du = e^-s P(r < u e^-s / C) + P(r > u / C) - P(r > u) Q(mid band)
#   >= e^-s P(lower) + P(r > u / C) (1 - Q(mid)) >= 0   (C >= 1, so P(r > u) <= P(r > u / C)),
# and Phi(1) <= 0 <= Phi(e^s)  (clip(Cq, e^-s p, p) <= p;  clip(Cq, p, e^s p) >= p).  So the fixed point is the root
# of a monotone scalar function on [1, e^s]: a FIXED number of bisection steps in ln u, each O(log V) per row on the
# sorted prefix sums (three searchsorted of one value per row).  No O(V) work inside the loop.
def kaware_exact(P, Q, s, nbis=56, info=False, grid=15):
    """the converged K-aware law (c = 2 - b1(M) exactly, to rounding): bracket refinement on ln u in [0, s] to
    2^-nbis of its length, with `grid` interior points per round (grid = 1: plain bisection, nbis rounds; grid = 15:
    ceil(nbis / 4) = 14 rounds of 15 points, fewer and wider launches on a GPU).
    Same contract as kaware(): fixed shapes, fixed trip count, no host synchronisation.  Returns M [B, V] float64;
    info=True: (M, c [B], A [B] = u e^-s, err [B] = post-hoc L1 bound 2 |Z - 1| of the normalisation)."""
    if float(s) == 0.0:
        return kaware(P, Q, s, 0, info=info)
    if not math.isfinite(float(s)) or float(s) < 0:
        raise ValueError(f"kaware needs a finite s >= 0, got {s}")
    se = min(float(s), EXP_CAP)
    ems = math.exp(-se)
    P = P.to(F64)
    Q = Q.to(F64)
    P = P / P.sum(-1, keepdim=True)
    Q = Q / Q.sum(-1, keepdim=True)
    pos = P > 0
    one = torch.ones_like(P)
    zero = torch.zeros_like(P)
    Qs = torch.where(pos, Q, zero)
    qoff = torch.where(pos, zero, Q).sum(-1, keepdim=True)
    r = torch.where(pos, Qs / torch.where(pos, P, one), zero)
    rs, perm = torch.sort(r, dim=-1)
    ps = torch.gather(P, -1, perm)
    qs = torch.gather(Qs, -1, perm)
    B = P.shape[0]
    z = torch.zeros(B, 1, dtype=F64, device=P.device)
    Pp = torch.cat([z, torch.cumsum(ps, -1)], -1)
    Pq = torch.cat([z, torch.cumsum(qs, -1)], -1)
    Sp = torch.cat([torch.flip(torch.cumsum(torch.flip(ps, [-1]), -1), [-1]), z], -1)
    Sq = torch.cat([torch.flip(torch.cumsum(torch.flip(qs, [-1]), -1), [-1]), z], -1)

    def cfun(u):
        iu = torch.searchsorted(rs, u, right=True)
        return 1.0 + qoff + torch.clamp(torch.gather(Sq, -1, iu) - u * torch.gather(Sp, -1, iu), min=0.0)

    xa = torch.zeros(B, 1, dtype=F64, device=P.device)               # ln u in [0, s]
    xb = torch.full((B, 1), se, dtype=F64, device=P.device)
    G = int(grid)
    rounds = int(math.ceil(int(nbis) * math.log(2.0) / math.log(G + 1.0)))
    fr = torch.arange(1, G + 1, dtype=F64, device=P.device) / (G + 1.0)   # interior points (device op, no copy)
    for _ in range(rounds):                                          # fixed trip count
        xs = xa + (xb - xa) * fr                                     # [B, G]
        u = torch.exp(xs)
        C = cfun(u)
        iL = torch.searchsorted(rs, (u * ems / C).contiguous(), right=True)
        iU = torch.searchsorted(rs, (u / C).contiguous(), right=True)
        phi = u * ems * torch.gather(Pp, -1, iL) + C * (torch.gather(Pq, -1, iU) - torch.gather(Pq, -1, iL))             + u * torch.gather(Sp, -1, iU)
        low = phi <= 1.0                                             # Phi nondecreasing: a prefix of the points
        xa_n = torch.where(low, xs, xa).amax(-1, keepdim=True)       # largest point with Phi <= 0 (else xa)
        xb_n = torch.where(low, xb, xs).amin(-1, keepdim=True)       # smallest point with Phi > 0 (else xb)
        xa, xb = xa_n, xb_n
    u = torch.exp(0.5 * (xa + xb))
    C = cfun(u)
    M = torch.minimum(torch.maximum(C * Qs, (u * ems) * P), u * P)
    Z = M.sum(-1, keepdim=True)
    M = M / Z
    if not info:
        return M
    return M, C[:, 0], (u * ems)[:, 0], (2.0 * (Z - 1.0).abs())[:, 0]


# ------------------------------------------------------------------------------------------------ diagnostics
def beta2(M, Q):
    """SpecInfer RRS acceptance with 2 i.i.d. drafts: 1 - sum (M - (2 - b1) Q)_+ , b1 = sum min(M, Q)."""
    Q = Q.to(F64)
    Q = Q / Q.sum(-1, keepdim=True)
    b1 = torch.minimum(M, Q).sum(-1, keepdim=True)
    return 1.0 - torch.clamp(M - (2.0 - b1) * Q, min=0.0).sum(-1)


def span(M, P):
    """max - min of ln(M/P) over supp M (rows)."""
    P = P.to(F64)
    P = P / P.sum(-1, keepdim=True)
    sup = (M > 0) & (P > 0)
    one = torch.ones_like(M)
    lr = torch.log(torch.where(sup, M / torch.where(sup, P, one), one))
    return torch.where(sup, lr, torch.full_like(lr, -math.inf)).amax(-1) \
        - torch.where(sup, lr, torch.full_like(lr, math.inf)).amin(-1)
