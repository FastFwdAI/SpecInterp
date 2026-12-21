"""kaware_fast: the K-aware clip law of kaware_law.kaware_exact with fewer device operations.

Same law:  M = clip(C q, u e^-s p, u p) / Z,   C = C(u) = 1 + qoff + sum_{r > u} (q - u p),   Phi(u) = 1  (r = q/p),
Phi nondecreasing on u in [1, e^s] (kaware_law.py).  Differences from kaware_exact:
  * ROUNDS grid refinements of ln u with GRID interior points (default 2 x 1023: bracket = s * 2^-20).  RRS is exact
    for ANY normalised M, so the bracket width costs optimality only (measured L1 to the converged law ~1e-6 or less);
  * suffix sums by subtraction from the totals (two cumsums instead of four, no flips);
  * the two band lookups of a round share one searchsorted and one gather per table.
Graph-capture contract as kaware_law: fixed shapes, fixed trip count, no host synchronisation.
"""
from __future__ import annotations

import math

import torch

F64 = torch.float64
EXP_CAP = 700.0


def kaware_fast(P, Q, s, rounds=2, grid=1023):
    """P (target), Q (drafter): [B, V] nonnegative rows; 0 < s < inf.  Returns M [B, V] float64 (rows sum to 1)."""
    se = min(float(s), EXP_CAP)
    ems = math.exp(-se)
    P = P.to(F64)
    Q = Q.to(F64)
    P = P / P.sum(-1, keepdim=True)
    Q = Q / Q.sum(-1, keepdim=True)
    pos = P > 0
    Qs = torch.where(pos, Q, torch.zeros_like(Q))
    r = Qs / torch.where(pos, P, torch.ones_like(P))                 # 0 off supp p
    rs, perm = torch.sort(r, dim=-1)
    B = P.shape[0]
    z = torch.zeros(B, 1, dtype=F64, device=P.device)
    Pp = torch.cat([z, torch.cumsum(torch.gather(P, -1, perm), -1)], -1)      # p mass of the i smallest r
    Pq = torch.cat([z, torch.cumsum(torch.gather(Qs, -1, perm), -1)], -1)
    Pt = Pp[:, -1:]
    Qt = Pq[:, -1:]
    qoff = (1.0 - Qt).clamp(min=0.0)                                 # q mass off supp p
    G = int(grid)
    fr = torch.arange(1, G + 1, dtype=F64, device=P.device) / (G + 1.0)
    xa = z
    xb = torch.full((B, 1), se, dtype=F64, device=P.device)

    def cfun(u):
        iu = torch.searchsorted(rs, u, right=True)
        return 1.0 + qoff + torch.clamp((Qt - torch.gather(Pq, -1, iu)) - u * (Pt - torch.gather(Pp, -1, iu)), min=0.0)

    for _ in range(int(rounds)):                                     # fixed trip count
        xs = xa + (xb - xa) * fr                                     # [B, G]
        u = torch.exp(xs)
        C = cfun(u)
        idx = torch.searchsorted(rs, torch.cat([u * ems / C, u / C], -1), right=True)
        gp = torch.gather(Pp, -1, idx)
        gq = torch.gather(Pq, -1, idx)
        phi = u * ems * gp[:, :G] + C * (gq[:, G:] - gq[:, :G]) + u * (Pt - gp[:, G:])
        low = phi <= 1.0                                             # Phi nondecreasing: a prefix of the points
        xa_n = torch.where(low, xs, xa).amax(-1, keepdim=True)
        xb_n = torch.where(low, xb, xs).amin(-1, keepdim=True)
        xa, xb = xa_n, xb_n
    u = torch.exp(0.5 * (xa + xb))
    C = cfun(u)
    M = torch.minimum(torch.maximum(C * Qs, (u * ems) * P), u * P)
    return M / M.sum(-1, keepdim=True)
