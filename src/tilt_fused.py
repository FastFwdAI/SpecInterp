"""tilt_fused: the SpecInterp (TILT) target of a SpecInfer node in 3-4 Triton launches.

Replaces, for kind 'tilt-mcsd' on CUDA, the two law computations of tilt_mcsd.target:
    K = 1 nodes   k1_triton.clip_law_only  (7 launches + ~10 torch ops; root to 1e-12)
    K = 2 nodes   kaware_fast.kaware_fast  (sort + prefix sums + grid lookups, ~25 torch ops)
by one grid solve (algorithm and notation: tilt_fused_ref.py, the torch reference of these kernels):
    T(u) = sum_y clip(C Q_y, u' e^-s P_y, u' P_y) = sq,   u' = (sq / sp) u,   ln u in [0, s],
    C = 1 (K = 1)   or   C(u) = 2 - sum_y min(Q_y, u' P_y) / sq (K = 2, the K-aware law),
    M = clip(C Q, u' e^-s P, u' P) / Z.
The grid sums (the search for u) are evaluated in fp32 -- fp64 arithmetic is what bounds these kernels on a GeForce
GPU (an all-fp64 version cost 2x with a 2x grid); u, C and the emitted M are fp64.
RRS is exact for any normalised target and ln(M/p) has span <= s for any (u, C >= 1): the grid resolution costs
optimality only (GRID = 32, ROUNDS = 1: L1 to the converged law <= 7e-3, acceptance within 1.1e-3; ROUNDS = 2 with
GRID = 16: 4e-4 / 3e-5; measured on synthetic V = 16384 rows).

Launches, all on a (B, NB) grid of programs (NB = ceil(V / BLK) blocks per row), float64, no host synchronisation,
fixed shapes and trip counts (CUDA-graph capturable):
    _tf_sum                       block sums of P, Q
    _tf_eval (K = 2: twice)       per grid point: block sums of min(Q, u'P) (K = 2), then of the clip
    [ROUNDS = 2: _tf_eval again on the bracketing cell of round 1]
    _tf_write                     cell + linear interpolation -> u, C; writes the unnormalised M, its block sums, err
    [_tf_norm]                    M / Z (skipped with normalise=False: verifiers_gpu._rrs2 normalises its target itself)
Every program reduces the block partials of the previous launch itself (G x NB loads), so no per-row launch is needed.
err [B]: 0 for a finite solve, inf otherwise (the caller's reference fallback handles those rows).

Triton rules kept from k2fast/k1_triton.py: no python-float literal that is not exact in fp32 (s-dependent constants
come from a device tensor), constexpr switches, static_range loops, masked loads, enable_fp_fusion=False.
Knobs (read at import, part of tilt_mcsd.switches() and so of every graph key): SPECTREE_TF_GRID (16), SPECTREE_TF_ROUNDS
(1 | 2).
"""
import math
import os

import torch

import tilt_fused_ref as TFR

F64 = torch.float64
EXP_CAP = 700.0
BLK = 1024
GRID = int(os.environ.get("SPECTREE_TF_GRID", "16"))
ROUNDS = int(os.environ.get("SPECTREE_TF_ROUNDS", "2"))
# typicality gate (tilt_fused_ref.py): tokens with target probability below GATE are never over-accepted (0 = off)
GATE = float(os.environ.get("SPECTREE_TF_GATE", "0"))
if GRID < 4 or ROUNDS not in (1, 2) or not (0.0 <= GATE < 1.0):
    raise ValueError("SPECTREE_TF_GRID must be >= 4, SPECTREE_TF_ROUNDS 1 or 2 and SPECTREE_TF_GATE in [0, 1)")

REAL = False
try:
    import triton
    import triton.language as tl
    REAL = True
except Exception:                                         # noqa: BLE001
    pass


def _np2(n):
    return 1 << max(0, (int(n) - 1).bit_length())


if REAL:
    @triton.jit
    def _red(part, row, NB, NBP: tl.constexpr):
        k = tl.arange(0, NBP)
        return tl.sum(tl.load(part + row * NB + k, mask=k < NB, other=0.0), 0)

    @triton.jit
    def _cell(pT, pM, b, sq32, xa, xb, frac, NB, NBP: tl.constexpr, G: tl.constexpr, KA: tl.constexpr):
        """the bracketing cell of one grid round (tilt_fused_ref.solve): (x_lo, x_hi [fp64], f, C_lo, C_hi [fp32]).
        pT, pM: fp32 block partials of the grid sums; idx = the largest grid index with T <= sq (-1: none), kept as
        an exact small float."""
        idx = sq32 * 0.0 - 1.0
        for g in tl.static_range(G):
            Tg = _red(pT, b * G + g, NB, NBP)
            idx = tl.where(Tg <= sq32, sq32 * 0.0 + g, idx)
        lo = tl.minimum(tl.maximum(idx, 0.0), sq32 * 0.0 + (G - 2))
        xlo = xa * 0.0
        xhi = xa * 0.0
        Tlo = sq32 * 0.0
        Thi = sq32 * 0.0
        Clo = sq32 * 0.0 + 1.0
        Chi = sq32 * 0.0 + 1.0
        for g in tl.static_range(G):
            Tg = _red(pT, b * G + g, NB, NBP)
            xg = xa + (xb - xa) * tl.load(frac + g)
            if KA:
                Cg = 2.0 - _red(pM, b * G + g, NB, NBP) / sq32
            else:
                Cg = sq32 * 0.0 + 1.0
            a = lo == g
            h = (lo + 1.0) == g
            xlo = tl.where(a, xg, xlo)
            Tlo = tl.where(a, Tg, Tlo)
            Clo = tl.where(a, Cg, Clo)
            xhi = tl.where(h, xg, xhi)
            Thi = tl.where(h, Tg, Thi)
            Chi = tl.where(h, Cg, Chi)
        den = Thi - Tlo
        ok = den > 0
        f = tl.where(ok, (sq32 - Tlo) / tl.where(ok, den, 1.0), 0.0)
        f = tl.where(idx < 0, 0.0, f)
        f = tl.minimum(tl.maximum(f, 0.0), 1.0)
        f = tl.where(idx >= G - 1, 1.0, f)
        return xlo, xhi, f, Clo, Chi

    @triton.jit
    def _tf_sum(P, Q, part0, V, NB, BLK: tl.constexpr):
        b = tl.cast(tl.program_id(0), tl.int64)
        j = tl.program_id(1)
        i = j * BLK + tl.arange(0, BLK)
        m = i < V
        tl.store(part0 + (b * 2) * NB + j, tl.sum(tl.load(P + b * V + i, mask=m, other=0.0), 0))
        tl.store(part0 + (b * 2 + 1) * NB + j, tl.sum(tl.load(Q + b * V + i, mask=m, other=0.0), 0))

    @triton.jit
    def _tf_eval(P, Q, part0, cst, frac, pT1, pM1, pMc, pout, V, NB,
                 G: tl.constexpr, NBP: tl.constexpr, BLK: tl.constexpr, KA: tl.constexpr, SECOND: tl.constexpr,
                 WANT_M: tl.constexpr, GATED: tl.constexpr):
        """fp32 block sums at the G grid points of the current bracket: WANT_M: m1 = sum min(Q, u'P) -> pout; else
        T = sum clip(C Q, u' e^-s P, u' P) -> pout, with C from the m1 partials pMc of the same grid (KA) or 1.
        SECOND: the bracket is the cell of round 1 (pT1, pM1), else [0, s].  The grid values x and u' are fp64 scalars
        (cast to fp32 for the element work): only the location of the root is found in single precision."""
        b = tl.cast(tl.program_id(0), tl.int64)
        j = tl.program_id(1)
        sp = _red(part0, b * 2, NB, NBP)
        sq = _red(part0, b * 2 + 1, NB, NBP)
        rho = sq / sp
        sq32 = tl.cast(sq, tl.float32)
        xa = tl.load(cst)
        xb = tl.load(cst + 1)
        ems = tl.cast(tl.load(cst + 2), tl.float32)
        if SECOND:
            xlo, xhi, f, Clo, Chi = _cell(pT1, pM1, b, sq32, xa, xb, frac, NB, NBP, G, KA)
            xa = xlo
            xb = xhi
        i = j * BLK + tl.arange(0, BLK)
        m = i < V
        p = tl.cast(tl.load(P + b * V + i, mask=m, other=0.0), tl.float32)
        q = tl.cast(tl.load(Q + b * V + i, mask=m, other=0.0), tl.float32)
        if GATED:
            typ = p >= tl.cast(tl.load(cst + 3) * sp, tl.float32)     # target probability >= eps
        for g in tl.static_range(G):
            u = tl.cast(rho * tl.exp(xa + (xb - xa) * tl.load(frac + g)), tl.float32)
            up = u * p
            if GATED:
                hi = tl.where(typ, up, ems * up)                      # atypical tokens: upper level = lower level
            else:
                hi = up
            if WANT_M:
                val = tl.sum(tl.minimum(q, hi), 0)
            else:
                if KA:
                    C = 2.0 - _red(pMc, b * G + g, NB, NBP) / sq32
                else:
                    C = sq32 * 0.0 + 1.0
                val = tl.sum(tl.minimum(tl.maximum(C * q, ems * up), hi), 0)
            tl.store(pout + (b * G + g) * NB + j, val)

    @triton.jit
    def _tf_write(P, Q, part0, cst, frac, pT1, pM1, pT2, pM2, M, pZ, err, V, NB,
                  G: tl.constexpr, NBP: tl.constexpr, BLK: tl.constexpr, KA: tl.constexpr, TWO: tl.constexpr,
                  GATED: tl.constexpr):
        """cell(s) -> x = ln u and C by linear interpolation (C clamped to [1, 2]); fp64: M_un = clip(C Q, u' e^-s P,
        u' P), its block sums, err."""
        b = tl.cast(tl.program_id(0), tl.int64)
        j = tl.program_id(1)
        sp = _red(part0, b * 2, NB, NBP)
        sq = _red(part0, b * 2 + 1, NB, NBP)
        rho = sq / sp
        sq32 = tl.cast(sq, tl.float32)
        xa = tl.load(cst)
        xb = tl.load(cst + 1)
        ems = tl.load(cst + 2)
        xlo, xhi, f, Clo, Chi = _cell(pT1, pM1, b, sq32, xa, xb, frac, NB, NBP, G, KA)
        if TWO:
            xlo, xhi, f, Clo, Chi = _cell(pT2, pM2, b, sq32, xlo, xhi, frac, NB, NBP, G, KA)
        x = xlo + tl.cast(f, tl.float64) * (xhi - xlo)
        C = tl.cast(tl.minimum(tl.maximum(Clo + f * (Chi - Clo), 1.0), 2.0), tl.float64)
        u = rho * tl.exp(x)
        i = j * BLK + tl.arange(0, BLK)
        m = i < V
        p = tl.load(P + b * V + i, mask=m, other=0.0)
        q = tl.load(Q + b * V + i, mask=m, other=0.0)
        up = u * p
        if GATED:
            hi = tl.where(p >= tl.load(cst + 3) * sp, up, ems * up)
        else:
            hi = up
        Mu = tl.minimum(tl.maximum(C * q, ems * up), hi)
        Mu = tl.where(m, Mu, 0.0)
        tl.store(M + b * V + i, Mu, mask=m)
        tl.store(pZ + b * NB + j, tl.sum(Mu, 0))
        if j == 0:
            good = (u > 0) & (u < float("inf")) & (C >= 1.0) & (C <= 2.0)
            tl.store(err + b, tl.where(good, sq * 0.0, sq * 0.0 + float("inf")))

    @triton.jit
    def _tf_norm(M, pZ, V, NB, NBP: tl.constexpr, BLK: tl.constexpr):
        b = tl.cast(tl.program_id(0), tl.int64)
        j = tl.program_id(1)
        Z = _red(pZ, b, NB, NBP)
        i = j * BLK + tl.arange(0, BLK)
        m = i < V
        tl.store(M + b * V + i, tl.load(M + b * V + i, mask=m, other=0.0) / Z, mask=m)


_CONST = {}     # (s, G, gate, device) -> (cst [4] = 0, min(s, 700), exp(-that), gate; frac [G] = g / (G - 1)), device ops


def _consts(s, G, gate, dev):
    se = min(float(s), EXP_CAP)
    key = (se, int(G), float(gate), str(dev))
    t = _CONST.get(key)
    if t is None:
        cst = torch.zeros(4, dtype=F64, device=dev)       # device-side fills: no host-to-device copy (capturable)
        cst[1].fill_(se)
        cst[2].fill_(math.exp(-se))
        cst[3].fill_(float(gate))
        frac = torch.arange(G, dtype=F64, device=dev) / (G - 1.0)
        t = (cst, frac)
        if not torch.cuda.is_current_stream_capturing():  # a tensor made inside a capture lives in that graph's pool
            _CONST[key] = t
    return t


def law_rows(P, Q, s, K=1, kaware=True, normalise=True, grid=None, rounds=None, gate=None):
    """(M [B, V] float64, err [B]) of B nodes with K candidates each.  K = 2 and kaware: the K-aware law, otherwise the
    clip law.  CUDA rows: the kernels; CPU rows: tilt_fused_ref (the same algorithm in torch).  normalise=False returns
    the unnormalised clip (rows sum to ~sum Q) for callers that normalise their target themselves.  gate (default the
    module's GATE): eps > 0 switches the typicality gate on (tokens with target probability < eps are never tilted)."""
    if not math.isfinite(float(s)) or float(s) <= 0:
        raise ValueError(f"tilt_fused.law_rows needs a finite s > 0, got {s}")
    if Q.device != P.device or Q.shape != P.shape or P.dim() != 2:
        raise ValueError("tilt_fused.law_rows: P, Q must be [B, V] rows on one device")
    G = int(grid or GRID)
    R = int(rounds or ROUNDS)
    gate = GATE if gate is None else float(gate)
    KA = bool(kaware) and int(K) == 2
    if not P.is_cuda:
        M = TFR.law(P, Q, s, 2 if KA else 1, G, R, normalise=normalise, gate=gate)
        ok = torch.isfinite(M).all(-1) & (M >= 0).all(-1)
        zero = torch.zeros(M.shape[0], dtype=F64)
        return M, torch.where(ok, zero, torch.full_like(zero, math.inf))
    if not REAL:
        raise RuntimeError("tilt_fused: CUDA rows need Triton")
    P = P.to(F64).contiguous()
    Q = Q.to(F64).contiguous()
    B, V = P.shape
    dev = P.device
    M = torch.empty(B, V, dtype=F64, device=dev)
    err = torch.empty(B, dtype=F64, device=dev)
    if B == 0:
        return M, err
    NB = triton.cdiv(V, BLK)
    NBP = _np2(NB)
    e = lambda *sh: torch.empty(*sh, dtype=F64, device=dev)   # noqa: E731
    e32 = lambda *sh: torch.empty(*sh, dtype=torch.float32, device=dev)   # noqa: E731  (grid partials: fp32)
    part0, pT1, pZ = e(B, 2, NB), e32(B, G, NB), e(B, NB)
    pM1 = e32(B, G, NB) if KA else pT1                        # (never read when KA is False)
    pT2 = e32(B, G, NB) if R == 2 else pT1
    pM2 = e32(B, G, NB) if (R == 2 and KA) else pT2
    kw = dict(num_warps=4, enable_fp_fusion=False)
    ck = dict(G=G, NBP=NBP, BLK=BLK, KA=KA, GATED=gate > 0)
    grid_ = (B, NB)
    with torch.cuda.device(dev):
        cst, frac = _consts(s, G, gate, dev)
        _tf_sum[grid_](P, Q, part0, V, NB, BLK=BLK, **kw)
        if KA:
            _tf_eval[grid_](P, Q, part0, cst, frac, pT1, pM1, pM1, pM1, V, NB, SECOND=False, WANT_M=True, **ck, **kw)
        _tf_eval[grid_](P, Q, part0, cst, frac, pT1, pM1, pM1, pT1, V, NB, SECOND=False, WANT_M=False, **ck, **kw)
        if R == 2:
            if KA:
                _tf_eval[grid_](P, Q, part0, cst, frac, pT1, pM1, pM2, pM2, V, NB, SECOND=True, WANT_M=True, **ck, **kw)
            _tf_eval[grid_](P, Q, part0, cst, frac, pT1, pM1, pM2, pT2, V, NB, SECOND=True, WANT_M=False, **ck, **kw)
        _tf_write[grid_](P, Q, part0, cst, frac, pT1, pM1, pT2, pM2, M, pZ, err, V, NB, TWO=R == 2, **ck, **kw)
        if normalise:
            _tf_norm[grid_](M, pZ, V, NB, NBP=NBP, BLK=BLK, **kw)
    return M, err
