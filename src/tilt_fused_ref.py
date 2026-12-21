"""tilt_fused_ref: torch reference of the fused grid law -- the algorithm of the Triton kernels in
tilt_fused.py, written with dense [B, G, V] operations (CPU or CUDA; no sort).

One family for both node types (u = upper clip level of M/p, x = ln u in [0, s]; raw rows P, Q, sp = sum P, sq = sum Q,
rho = sq / sp, u' = rho u):
    K = 1 (clip law)      C = 1
    K = 2 (K-aware law)   C(u) = 2 - m1(u) / sq,   m1(u) = sum_y min(Q_y, u' P_y)
    T(u) = sum_y clip(C Q_y, u' e^-s P_y, u' P_y),      the law solves T(u) = sq  (T nondecreasing in u)
    M = clip(C Q, u' e^-s P, u' P) / Z                  (rows sum to 1; M = 0 where P = 0)
Typicality gate (gate = eps > 0): the upper level u' P applies only to tokens with p = P / sp >= eps; a token the target
finds less likely than eps gets the LOWER level on both sides, M = u' e^-s P = A p: it is never over-accepted (its
acceptance stays at the lossless rate scaled by A), all the tilt goes to tokens the target finds plausible.  In every
formula above "u' P" then reads "u' h P" with h = 1 (p >= eps) or e^-s; ln(M/p) still has span <= s.
Solve: ROUNDS grid rounds of G points (ln u equally spaced on the current bracket, end points included), then linear
interpolation of x (and of C, K = 2) inside the bracketing cell.  Any (u, C >= 1) gives a valid target: ln(M/p) has span
<= s, so KL(M||p) <= s^2 / 8, and SpecInfer's RRS is exact for it; the grid resolution costs optimality only.
"""
from __future__ import annotations

import math

import torch

F64 = torch.float64
EXP_CAP = 700.0


def _eval(P, Q, sq, rho, x, ems, kaware, H=None):
    """x [B, G] -> (T [B, G], C [B, G]).  H [B, V]: the gate's multiplier of the upper level (1 or e^-s), or None."""
    u = rho * torch.exp(x)                                           # raw-unit upper level
    up = u[:, :, None] * P[:, None, :]
    hi = up if H is None else up * H[:, None, :]
    if kaware:
        C = 2.0 - torch.minimum(Q[:, None, :], hi).sum(-1) / sq
    else:
        C = torch.ones_like(x)
    T = torch.minimum(torch.maximum(C[:, :, None] * Q[:, None, :], ems * up), hi).sum(-1)
    return T, C


def gate_mult(P, s, gate):
    """H [B, V]: 1 on tokens with P / sum P >= gate, e^-s elsewhere (None when the gate is off)."""
    if not gate or gate <= 0:
        return None
    ems = math.exp(-min(float(s), EXP_CAP))
    return torch.where(P >= gate * P.sum(-1, keepdim=True), torch.ones_like(P), torch.full_like(P, ems))


def solve(P, Q, s, K=1, grid=32, rounds=1, gate=0.0):
    """(x [B, 1] = ln u, C [B, 1]) of the grid solve; P, Q raw float64 rows."""
    se = min(float(s), EXP_CAP)
    ems = math.exp(-se)
    sp = P.sum(-1, keepdim=True)
    sq = Q.sum(-1, keepdim=True)
    rho = sq / sp
    B = P.shape[0]
    G = int(grid)
    fr = torch.arange(G, dtype=F64, device=P.device) / (G - 1.0)
    xa = torch.zeros(B, 1, dtype=F64, device=P.device)
    xb = torch.full((B, 1), se, dtype=F64, device=P.device)
    kaware = int(K) == 2
    H = gate_mult(P, s, gate)
    for _ in range(int(rounds)):
        xs = xa + (xb - xa) * fr
        T, C = _eval(P, Q, sq, rho, xs, ems, kaware, H)
        le = T <= sq
        idx = torch.where(le, torch.arange(G, device=P.device).expand(B, G), torch.full((B, G), -1, device=P.device)) \
            .amax(-1, keepdim=True)                                  # largest g with T_g <= sq (-1: none)
        lo = idx.clamp(0, G - 2)
        hi = lo + 1
        x_lo, x_hi = torch.gather(xs, 1, lo), torch.gather(xs, 1, hi)
        T_lo, T_hi = torch.gather(T, 1, lo), torch.gather(T, 1, hi)
        C_lo, C_hi = torch.gather(C, 1, lo), torch.gather(C, 1, hi)
        den = T_hi - T_lo
        ok = den > 0
        f = torch.where(ok, (sq - T_lo) / torch.where(ok, den, torch.ones_like(den)), torch.zeros_like(den))
        f = torch.where(idx < 0, torch.zeros_like(f), f).clamp(0.0, 1.0)
        f = torch.where(idx >= G - 1, torch.ones_like(f), f)
        xa, xb = x_lo, x_hi
    x = x_lo + f * (x_hi - x_lo)
    Cx = C_lo + f * (C_hi - C_lo)
    return x, Cx, rho, ems


def law(P, Q, s, K=1, grid=32, rounds=1, normalise=True, gate=0.0):
    """the fused grid law: M [B, V] float64 (normalise=False: the unnormalised clip, as the kernels can emit it).
    gate = eps > 0: the typicality gate (module docstring)."""
    if float(s) == 0.0:
        M = P.to(F64)
        return M / M.sum(-1, keepdim=True) if normalise else M
    if not math.isfinite(float(s)) or float(s) < 0:
        raise ValueError(f"tilt_fused needs a finite s >= 0, got {s}")
    P = P.to(F64)
    Q = Q.to(F64)
    x, C, rho, ems = solve(P, Q, s, K, grid, rounds, gate)
    up = (rho * torch.exp(x)) * P
    H = gate_mult(P, s, gate)
    M = torch.minimum(torch.maximum(C * Q, ems * up), up if H is None else up * H)
    return M / M.sum(-1, keepdim=True) if normalise else M
