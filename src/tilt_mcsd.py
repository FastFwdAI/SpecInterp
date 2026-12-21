"""SpecInterp target construction: the clipped law M_s, fused 16x2 solver by default.

The verifier is SpecInfer's RRS on M. Nodes with two candidates use the K-aware clipped law; SPECTREE_KAWARE=0 uses
the plain clipped law at every node. SPECTREE_TILT_FUSED=0 uses the sorting solver.

The caller feeds M and the original proposal Q to the standard multi-candidate
verifier. Error flags from the fast law must be checked before decisions.
"""
import os
import sys
from pathlib import Path

import torch
import tilt_law_gpu as TL
import kaware_law
import kaware_fast
import tilt_fused

IMPL = os.environ.get("SPECTREE_TILT_IMPL", "triton")
if IMPL not in ("triton", "reference"):
    raise ValueError("SPECTREE_TILT_IMPL must be triton or reference")
# K = 2 levels: K-aware clip law M = P clip(c Q/P, A, A e^s), c = 2 - b1(M) (kaware_law.py; fixed step count).
# SPECTREE_KAWARE=0: the K = 1 clip law M_s at every level.
KAWARE = os.environ.get("SPECTREE_KAWARE", "1") != "0"
KAWARE_ITERS = os.environ.get("SPECTREE_KAWARE_ITERS", "exact")   # fixed-point steps, or "exact" (converged law)
KAWARE_ITERS = KAWARE_ITERS if KAWARE_ITERS == "exact" else int(KAWARE_ITERS)
# exact mode = kaware_fast.py: ROUNDS grid refinements of ln u in [0, s] with GRID points each.  1 x 4095: L1 to
# the converged law <= 1e-4, RRS acceptance within 3e-5 of it; 0.20 / 0.30 ms per call (1 / 3 rows, V = 16384,
# CUDA-graph replay; the K = 1 Triton clip law: 0.15 / 0.20 ms).  kaware_law.kaware_exact: 0.75 / 0.87 ms.
KAWARE_ROUNDS = int(os.environ.get("SPECTREE_KAWARE_ROUNDS", "1"))
KAWARE_GRID = int(os.environ.get("SPECTREE_KAWARE_GRID", "4095"))
# SPECTREE_TILT_FUSED=1: every law (K = 1 clip law, K = 2 K-aware law) from tilt_fused.py (3-4 Triton launches,
# coarse grid + interpolation).  1 is the unified package default; 0 selects the previous solver paths.
# SPECTREE_TF_GATE=<eps> (with FUSED=1): typicality gate -- tokens with target probability < eps are never tilted.
FUSED = os.environ.get("SPECTREE_TILT_FUSED", "1") == "1"
# the fused kernels keep exp(-s) in fp32, which underflows near s = 103: larger s use the exact solver paths below
FUSED_S_MAX = 80.0


def _kaware(P, Q, s):
    """(M, err) at a K = 2 node.  RRS is exact for ANY normalised M, so the precision of the fixed point costs
    optimality only: err is 0 for a valid row and inf otherwise (never a spurious reference fallback)."""
    if KAWARE_ITERS == "exact":
        M = kaware_fast.kaware_fast(P, Q, s, KAWARE_ROUNDS, KAWARE_GRID)
    else:
        M = kaware_law.kaware(P, Q, s, KAWARE_ITERS)
    valid = torch.isfinite(M).all(-1) & (M >= 0).all(-1)
    zero = torch.zeros(M.shape[:-1], dtype=M.dtype, device=M.device)
    return M, torch.where(valid, zero, torch.full_like(zero, float("inf")))


def kernel():
    path = str(Path(__file__).resolve().parent / "k2fast")
    if path not in sys.path:
        sys.path.append(path)
    import k1_triton
    return k1_triton


def switches():
    # Include numerical settings in both node and round graph cache keys.
    kt = kernel() if IMPL == "triton" else None
    knobs = tuple(getattr(kt, k, None) for k in
                  ("NPASS", "GRID", "CANDS", "K_END", "FB_M", "FALLBACK", "FB_PROBES", "FLAG_TOL", "EPS_ROOT", "WIN_TAU"))
    return IMPL, knobs + (KAWARE, KAWARE_ITERS, KAWARE_ROUNDS, KAWARE_GRID, FUSED, tilt_fused.GRID, tilt_fused.ROUNDS,
                          tilt_fused.GATE)


def configuration():
    """JSON-safe identity for result records (method IDs alone are insufficient)."""
    return dict(kaware=KAWARE, fused=FUSED, grid=tilt_fused.GRID,
                rounds=tilt_fused.ROUNDS, gate=tilt_fused.GATE,
                kaware_iters=KAWARE_ITERS, kaware_grid=KAWARE_GRID,
                kaware_rounds=KAWARE_ROUNDS, impl=IMPL,
                law="k2-kaware-other-k-clip" if KAWARE else "k-independent-clip")


def target(P, Q, s, reference=False, K=1, raw=False):
    if s == 0:
        M = P.to(torch.float64)
        M = M / M.sum(-1, keepdim=True)
        return M, torch.zeros(M.shape[:-1], dtype=M.dtype, device=M.device)
    if FUSED and s <= FUSED_S_MAX:                         # raw: unnormalised rows (the caller normalises)
        one = P.dim() == 1
        Pb, Qb = (P[None], Q[None]) if one else (P, Q)
        if reference:                                      # the torch reference of the SAME law (any device)
            M = tilt_fused.TFR.law(Pb, Qb, s, 2 if (K == 2 and KAWARE) else 1, tilt_fused.GRID, tilt_fused.ROUNDS,
                                   gate=tilt_fused.GATE)
            err = torch.zeros(M.shape[0], dtype=M.dtype, device=M.device)
        else:
            M, err = tilt_fused.law_rows(Pb, Qb, s, K=K, kaware=KAWARE, normalise=not raw)
        return (M[0], err[0]) if one else (M, err)
    if K == 2 and KAWARE:                                  # 2 i.i.d. candidates: K-aware law (any device)
        if P.dim() == 1:                                   # single node (CPU reference callers)
            M, err = _kaware(P[None], Q[None], s)
            return M[0], err[0]
        return _kaware(P, Q, s)
    if P.is_cuda and IMPL == "triton" and not reference:
        return kernel().clip_law_only(P, Q, s)
    M = TL.tilt_law(P, Q, s)[0]
    return M, torch.zeros(M.shape[:-1], dtype=M.dtype, device=M.device)
