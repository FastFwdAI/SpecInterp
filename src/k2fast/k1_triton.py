"""k1_triton: Triton kernels of the sort-free K = 1 clip law (k1_clip_fast_v3) for tilt_mcsd.target's non-fused
path (SPECTREE_TILT_FUSED=0, K = 1 levels on CUDA: clip_law_only).  WRITTEN WITHOUT A GPU: every kernel is a
line-by-line translation of the CPU block emulator k1_emul.py (same blocking, loop structure, float64 operations and
their order).  With SPECTREE_TILT_FUSED=1 (the default and the setting of every experiment in the paper) none of its
kernels is executed; tilt_mcsd.switches() reads its knob constants, which are part of every plan / graph cache key.

Plan (7 launches + a torch normalisation): _k1_a, _k1_b, _k1_p1, _k1_pk x (NPASS - 1), _k1_fa, _k1_fm, then
M = M_un / Z and err = 2 |Z - Ptot| / Ptot (Z = sum of _k1_fm's block sums).  Output row [p | q | M]: p, q = the input
rows divided by their sums; M: the clip law with the sort-free A (exact to rounding on every row: v3's three stages).
aux [B, NAUX] (k1_emul.AUX): A, kind, stage, pass, n_ev, fb_iter, n_sw, err_pre, err (post-hoc L1 bound
2 |Z - Ptot| / Ptot; inf for a row that is not finite / nonnegative), flag (not set here: 0), a, b, Ptot -- device
only.
No host synchronisation, fixed grids, fp64 everywhere, fixed-order reductions (per-block partials + a fixed-order sum of
the partials; no atomics), class tests on int64 bit patterns, enable_fp_fusion=False: graph capturable, bitwise
reproducible run to run.  The only data-dependent work is inside programs (rows certified early skip the later V
passes; uncertified rows run the endgame / fallback in _k1_fa's single program).

Coding rules (Triton, no GPU to compile on): no python-float literal that is not exact in fp32 (constants come from the
cst block, k1_emul.consts); dtype conversions via tl.cast; loop-carried / branch-modified values keep their dtype (zeros
made as scalar * 0); no break / early return / python and-or-not on tensors / tensor indexing; globals are
tl.constexpr or jit functions; every tensor dimension a power of 2.

CPU tensors.  Without Triton (local machine), or with K1_SHIM=1, this module's own source runs through k1_tlshim (a
CPU shim with the emulator's semantics; tests): plan_rows then takes CPU tensors.  Where Triton IS installed the
kernels are real JITFunctions and plan_rows needs CUDA tensors (the CPU model of the kernels is k1_emul.plan).

Buffers and CUDA graphs (review).  A graph holds raw addresses:
  * plan_rows inside a caller's capture (round_gpu's segment graphs: round_k2.plan_group) allocates its scratch and
    its outputs right there, in the capturing graph's pool, and caches nothing; outside a capture the scratch of a
    shape is cached (LRU, MAX_WS entries: never referenced by a graph, so eviction is always safe);
  * the constant block of (s, V) needs a host-to-device copy, which cannot be captured: it is made on the first use
    outside a capture and kept for good (_CST: graphs hold its address); a capture of an (s, V) that never ran
    before raises (run the function once first: the warm-up of round_gpu / verifiers_gpu does);
  * (second review) the scratch cache is keyed by the current CUDA stream too (a cached _WS is used only
    on the stream that allocated it); Pin, Qin must be on one device (ValueError: the kernels read Qin in place);
    an invalid s (NaN, inf, <= 0) raises ValueError before the constant-block cache, also inside a capture;
    _absorb does not load the part entries of rows certified in an earlier pass (they are never written), so no
    kernel reads a location the plan has not written.

GPU-day fall-backs, without editing code (environment, read at import; they are the module knobs below, so they are
part of tilt_mcsd.switches() and of every graph key; each is a configuration validated on the emulator / shim):
  K1T_NPASS=1        no _k1_pk launch at all (stage 0 = the grid pass only; endgame / fallback do the rest)
  K1T_K_END=0        no endgame code in _k1_fa (uncertified rows go to the bit-multisection fallback)
  K1T_FALLBACK=off   no fallback code in _k1_fa (rows the endgame cannot certify are flagged by err and re-planned
                     by the caller's reference path)
API
  clip_law_only(P, Q, s) -> (M [B, V], err [B])                         (CUDA; tilt_mcsd.target)
  plan_rows(Pin, Qin, s, cfg=None) -> (out [B, 3V] = [p | q | M], aux [B, NAUX])   (fresh outputs)
  NPASS, GRID, CANDS, K_END, FB_M, FB_PROBES, FALLBACK, FLAG_TOL, EPS_ROOT, WIN_TAU   knobs (default cfg / constants)
  clear_cache()                     drop plan_rows' cached scratch (always safe)
"""
# (no "from __future__ import annotations": Triton needs real tl.constexpr annotations)
import collections
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
import k1_emul as KE  # noqa: E402

REAL = False
if os.environ.get("K1_SHIM", "0") != "1":
    try:
        import triton
        import triton.language as tl
        REAL = True
    except Exception:                                     # noqa: BLE001
        REAL = False
if not REAL:
    import k1_tlshim as _SH  # noqa: E402
    triton, tl = _SH.triton, _SH.tl

F64 = torch.float64
# the algorithm's knobs (defaults = k1_clip_fast_v3's at import).  plan_rows without cfg builds KE.Cfg from
# THESE module values, and _cst reads EPS_ROOT / FLAG_TOL / WIN_TAU from here, so a caller that keys graphs on them
# (tilt_mcsd.switches reads getattr(k1_triton, name)) sees what is actually computed.  CANDS / FB_M are fixed.
# K1T_NPASS / K1T_K_END / K1T_FALLBACK (module docstring): GPU-day fall-backs, read once here.
NPASS = int(os.environ.get("K1T_NPASS", KE.K3.NPASS))
GRID = KE.K3.GRID
CANDS = KE.K3.CANDS
K_END = int(os.environ.get("K1T_K_END", KE.K3.K_END))
FB_M = KE.K3.FB_M
FB_PROBES = KE.K3.FB_PROBES
FALLBACK = os.environ.get("K1T_FALLBACK", KE.K3.FALLBACK)
if NPASS < 1 or K_END < 0 or FALLBACK not in ("masked", "compact", "off"):
    raise ValueError(f"K1T_NPASS >= 1, K1T_K_END >= 0, K1T_FALLBACK in masked|compact|off "
                     f"(got {NPASS}, {K_END}, {FALLBACK!r})")
FLAG_TOL = KE.K3.FLAG_TOL
EPS_ROOT = KE.K3.EPS_ROOT
WIN_TAU = KE.K3.WIN_TAU
VG = None
if REAL:
    import verifiers_gpu as VG  # noqa: E402

# ---- constexpr globals (Triton: globals used in kernels must be constexpr)
_MPX = tl.constexpr(KE.MPX)
_PW = tl.constexpr(KE.PW)
_NS = tl.constexpr(KE.NS)
_NAUX = tl.constexpr(KE.NAUX)
_C_C = tl.constexpr(KE.C_C)
_C_LO = tl.constexpr(KE.C_LO)
_C_EPS = tl.constexpr(KE.C_EPS)
_C_WT = tl.constexpr(KE.C_WT)
_C_FR = tl.constexpr(KE.C_FR)
_C_G = tl.constexpr(KE.C_G)
_C_TAY = tl.constexpr(KE.C_TAY)
_X_A = tl.constexpr(KE.AX["A"])
_X_KIND = tl.constexpr(KE.AX["kind"])
_X_STAGE = tl.constexpr(KE.AX["stage"])
_X_WHEN = tl.constexpr(KE.AX["when"])
_X_NEV = tl.constexpr(KE.AX["n_ev"])
_X_FBI = tl.constexpr(KE.AX["fb_iter"])
_X_NSW = tl.constexpr(KE.AX["n_sw"])
_X_ERRP = tl.constexpr(KE.AX["err_pre"])
_X_AT = tl.constexpr(KE.AX["a"])
_X_BT = tl.constexpr(KE.AX["b"])
_X_PTOT = tl.constexpr(KE.AX["Ptot"])


# ================================================================================================ shared helpers
# a verbatim copy of verifiers_gpu._cl_red (the fixed-order sum of block partials; used when verifiers_gpu's is not
# available: CPU shim)
@triton.jit
def _red_copy(part, row, NB, NBP: tl.constexpr):
    k = tl.arange(0, NBP)
    return tl.sum(tl.load(part + row * NB + k, mask=k < NB, other=0.0), 0)


_RED = VG._cl_red if REAL else _red_copy


@triton.jit
def _bits(x):
    return tl.cast(x, tl.int64, bitcast=True)


@triton.jit
def _flt(x):
    return tl.cast(x, tl.float64, bitcast=True)


@triton.jit
def _clamp(x, lo, hi):
    return tl.minimum(tl.maximum(x, lo), hi)


@triton.jit
def _pick(v, kk, idx):
    """v[idx] of a float64 vector (exact: one value plus zeros; no -0.0 occurs in these fields)."""
    return tl.sum(tl.where(kk == idx, v, 0.0), 0)


@triton.jit
def _newton(t, QM, SL, SH, Ptot, c):
    """k1_emul.newton: (root of the end's line, slope > 0)."""
    sig = SL + c * SH
    ok = sig > 0
    return tl.where(ok, (Ptot - QM) / tl.where(ok, sig, 1.0), t), ok


@triton.jit
def _rec(hit, val, kd, kf, stg, kind, A, when, stage, WHEN: tl.constexpr):
    """k1_emul.State.rec: first certificate wins (kd, kf (pass), stg: float64 scalars)."""
    new = hit & (kind == 0.0)
    A = tl.where(new, val, A)
    kind = tl.where(new, kd, kind)
    if WHEN:
        when = tl.where(new, kf, when)
    stage = tl.where(new, stg, stage)
    return kind, A, when, stage


@triton.jit
def _merge(T, g, SL, QM, SH, nL, nH, vk, kk, Ptot,
           at, ag, aSL, aQM, aSH, anL, anH, bt, bg, bSL, bQM, bSH, bnL, bnH, MPV: tl.constexpr):
    """k1_emul.merge over the valid lanes vk of the point vectors (first-index tie semantics)."""
    le = g <= Ptot
    ta = tl.where(vk & le, T, -float("inf"))
    tmax = tl.max(ta, 0)
    ia = tl.min(tl.where(ta == tmax, kk, MPV), 0)
    tka = tmax > at
    tb = tl.where(vk & (g > Ptot), T, float("inf"))
    tmin = tl.min(tb, 0)
    ib = tl.min(tl.where(tb == tmin, kk, MPV), 0)
    tkb = tmin < bt
    nat = tl.where(tka, _pick(T, kk, ia), at)
    nag = tl.where(tka, _pick(g, kk, ia), ag)
    naSL = tl.where(tka, _pick(SL, kk, ia), aSL)
    naQM = tl.where(tka, _pick(QM, kk, ia), aQM)
    naSH = tl.where(tka, _pick(SH, kk, ia), aSH)
    nanL = tl.where(tka, _pick(nL, kk, ia), anL)
    nanH = tl.where(tka, _pick(nH, kk, ia), anH)
    nbt = tl.where(tkb, _pick(T, kk, ib), bt)
    nbg = tl.where(tkb, _pick(g, kk, ib), bg)
    nbSL = tl.where(tkb, _pick(SL, kk, ib), bSL)
    nbQM = tl.where(tkb, _pick(QM, kk, ib), bQM)
    nbSH = tl.where(tkb, _pick(SH, kk, ib), bSH)
    nbnL = tl.where(tkb, _pick(nL, kk, ib), bnL)
    nbnH = tl.where(tkb, _pick(nH, kk, ib), bnH)
    return nat, nag, naSL, naQM, naSH, nanL, nanH, nbt, nbg, nbSL, nbQM, nbSH, nbnL, nbnH


@triton.jit
def _st_store(st, b, at, ag, aSL, aQM, aSH, anL, anH, bt, bg, bSL, bQM, bSH, bnL, bnH, kind, A, when, stage, Ptot):
    o = st + b * _NS
    tl.store(o + 0, at)
    tl.store(o + 1, ag)
    tl.store(o + 2, aSL)
    tl.store(o + 3, aQM)
    tl.store(o + 4, aSH)
    tl.store(o + 5, anL)
    tl.store(o + 6, anH)
    tl.store(o + 7, bt)
    tl.store(o + 8, bg)
    tl.store(o + 9, bSL)
    tl.store(o + 10, bQM)
    tl.store(o + 11, bSH)
    tl.store(o + 12, bnL)
    tl.store(o + 13, bnH)
    tl.store(o + 14, kind)
    tl.store(o + 15, A)
    tl.store(o + 16, when)
    tl.store(o + 17, stage)
    tl.store(o + 18, Ptot)


@triton.jit
def _eval_store(part, b, k, j, NBp, t, c, rb, P, qs, m):
    """k1_emul.eval_blocks for one point t: the block partials SL, QM, SH, nL, nH -> part[b, :, k, j]."""
    tc = t * c
    tb = _bits(t)
    tcb = _bits(tc)
    low = rb <= tb
    high = rb > tcb
    mid = (rb > tb) & (rb <= tcb)
    o = part + ((b * 5) * _MPX + k) * NBp + j
    tl.store(o, tl.sum(tl.where(low, P, 0.0), 0))
    tl.store(o + _MPX * NBp, tl.sum(tl.where(mid, qs, 0.0), 0))
    tl.store(o + 2 * _MPX * NBp, tl.sum(tl.where(high, P, 0.0), 0))
    tl.store(o + 3 * _MPX * NBp, tl.cast(tl.sum(tl.where(low & m, 1, 0), 0), tl.float64))
    tl.store(o + 4 * _MPX * NBp, tl.cast(tl.sum(tl.where(high, 1, 0), 0), tl.float64))


@triton.jit
def _grid(cst, rmin0, rmax0, rmin1, rmax1, c, lo, M1: tl.constexpr, MP1: tl.constexpr, GEO2: tl.constexpr):
    """k1_emul.grid_pts: [MP1] pass-1 points ('data4g8', or 'geo2' = lo, 1)."""
    kk = tl.arange(0, MP1)
    if GEO2:
        T = tl.where(kk == 0, lo, 1.0)
    else:
        A0 = _clamp(rmin0 / c, lo, 1.0)
        A1 = _clamp(rmax0 / c, lo, 1.0)
        B0 = _clamp(rmin0, lo, 1.0)
        B1 = _clamp(rmax0, lo, 1.0)
        G0 = _clamp(rmin1 / c, lo, 1.0)
        G1 = tl.maximum(G0, _clamp(rmax1, lo, 1.0))
        W0 = tl.where(kk < 6, A0, tl.where(kk < 10, B0, G0))
        W1 = tl.where(kk < 6, A1, tl.where(kk < 10, B1, G1))
        f = tl.load(cst + _C_FR + kk)
        l0 = tl.log(W0)
        l1 = tl.log(W1)
        T = tl.exp(l0 + f * (l1 - l0))
        T = tl.where((kk == 2) | (kk == 6), W0, tl.where((kk == 5) | (kk == 9), W1, T))
        T = tl.where(kk == 0, lo, tl.where(kk == 1, 1.0, T))
        T = _clamp(T, lo, 1.0)
        T = tl.where(kk < M1, T, 1.0)
    return T


@triton.jit
def _absorb(b, part, pts, stp, ptot, cst, NBp, KABS,
            NPASS: tl.constexpr, MPREV: tl.constexpr, MPV: tl.constexpr, NBPP: tl.constexpr, FIRST: tl.constexpr):
    """k1_emul.absorb: reduce pass KABS (fixed order), certificates, merge, closure -> the 19 state scalars."""
    c = tl.load(cst + _C_C)
    lo = tl.load(cst + _C_LO)
    eps = tl.load(cst + _C_EPS)
    zf = tl.load(cst + _C_TAY) * 0.0
    kf = zf + KABS
    kk = tl.arange(0, MPV)
    jj = tl.arange(0, NBPP)
    vk = kk < MPREV
    if FIRST:
        m2 = vk[:, None] & (jj[None, :] < NBp)
    else:
        # a row certified before this pass (kind != 0) did not write its part entries of the previous pass
        # (_k1_pk: 'if kind == 0.0'): they are not read (0 instead; every use of them on such a row is discarded by
        # _rec / the 'frozen' selects below, so the result is the same), i.e. no read of an unwritten location
        live = tl.load(stp + b * _NS + 14) == 0.0
        m2 = vk[:, None] & (jj[None, :] < NBp) & live
    base = part + ((b * 5) * _MPX + kk[:, None]) * NBp + jj[None, :]
    SL = tl.sum(tl.load(base, mask=m2, other=0.0), 1)
    QM = tl.sum(tl.load(base + _MPX * NBp, mask=m2, other=0.0), 1)
    SH = tl.sum(tl.load(base + 2 * _MPX * NBp, mask=m2, other=0.0), 1)
    nL = tl.sum(tl.load(base + 3 * _MPX * NBp, mask=m2, other=0.0), 1)
    nH = tl.sum(tl.load(base + 4 * _MPX * NBp, mask=m2, other=0.0), 1)
    T = tl.load(pts + b * _PW + kk, mask=vk, other=1.0)
    g = T * SL + QM + (T * c) * SH
    if FIRST:
        Ptot = tl.sum(tl.load(ptot + b * NBp + jj, mask=jj < NBp, other=0.0), 0)
        at = _pick(T, kk, 0)
        ag = _pick(g, kk, 0)
        aSL = _pick(SL, kk, 0)
        aQM = _pick(QM, kk, 0)
        aSH = _pick(SH, kk, 0)
        anL = _pick(nL, kk, 0)
        anH = _pick(nH, kk, 0)
        bt = _pick(T, kk, 1)
        bg = _pick(g, kk, 1)
        bSL = _pick(SL, kk, 1)
        bQM = _pick(QM, kk, 1)
        bSH = _pick(SH, kk, 1)
        bnL = _pick(nL, kk, 1)
        bnH = _pick(nH, kk, 1)
        kind = zf
        A = zf
        when = zf + (NPASS + 1)
        stage = zf + 3.0
    else:
        sp = stp + b * _NS
        at = tl.load(sp + 0)
        ag = tl.load(sp + 1)
        aSL = tl.load(sp + 2)
        aQM = tl.load(sp + 3)
        aSH = tl.load(sp + 4)
        anL = tl.load(sp + 5)
        anH = tl.load(sp + 6)
        bt = tl.load(sp + 7)
        bg = tl.load(sp + 8)
        bSL = tl.load(sp + 9)
        bQM = tl.load(sp + 10)
        bSH = tl.load(sp + 11)
        bnL = tl.load(sp + 12)
        bnH = tl.load(sp + 13)
        kind = tl.load(sp + 14)
        A = tl.load(sp + 15)
        when = tl.load(sp + 16)
        stage = tl.load(sp + 17)
        Ptot = tl.load(sp + 18)
        frozen = kind != 0.0                              # certified before this pass (k1_emul.absorb)
        okc0 = tl.load(pts + b * _PW + _MPX) > 0
        okc1 = tl.load(pts + b * _PW + _MPX + 1) > 0
        h0 = okc0 & (_pick(nL, kk, 0) == anL) & (_pick(nH, kk, 0) == anH)
        kind, A, when, stage = _rec(h0, _pick(T, kk, 0), 1.0, kf, 0.0, kind, A, when, stage, True)
        h1 = okc1 & (_pick(nL, kk, 1) == bnL) & (_pick(nH, kk, 1) == bnH)
        kind, A, when, stage = _rec(h1, _pick(T, kk, 1), 1.0, kf, 0.0, kind, A, when, stage, True)
    # root hits ('root', then 'endpoint')
    hit = vk & (g == Ptot)
    tt = tl.min(tl.where(hit, T, float("inf")), 0)
    anyh = tl.max(tl.where(hit, 1, 0), 0) > 0
    kind, A, when, stage = _rec(anyh, tt, 3.0, kf, 0.0, kind, A, when, stage, True)
    d = tl.where(vk, tl.abs(g - Ptot), float("inf"))
    dmin = tl.min(d, 0)
    jd = tl.min(tl.where(d == dmin, kk, MPV), 0)
    kind, A, when, stage = _rec(dmin <= eps, _pick(T, kk, jd), 4.0, kf, 0.0, kind, A, when, stage, True)
    nat, nag, naSL, naQM, naSH, nanL, nanH, nbt, nbg, nbSL, nbQM, nbSH, nbnL, nbnH = _merge(
        T, g, SL, QM, SH, nL, nH, vk, kk, Ptot, at, ag, aSL, aQM, aSH, anL, anH, bt, bg, bSL, bQM, bSH, bnL, bnH, MPV)
    cl = (nanL == nbnL) & (nanH == nbnH)
    Na, _ok = _newton(nat, naQM, naSL, naSH, Ptot, c)
    kind, A, when, stage = _rec(cl, _clamp(Na, lo, 1.0), 2.0, kf, 0.0, kind, A, when, stage, True)
    if FIRST == 0:                                        # rows certified before this pass keep their bracket
        nat = tl.where(frozen, at, nat)
        nag = tl.where(frozen, ag, nag)
        naSL = tl.where(frozen, aSL, naSL)
        naQM = tl.where(frozen, aQM, naQM)
        naSH = tl.where(frozen, aSH, naSH)
        nanL = tl.where(frozen, anL, nanL)
        nanH = tl.where(frozen, anH, nanH)
        nbt = tl.where(frozen, bt, nbt)
        nbg = tl.where(frozen, bg, nbg)
        nbSL = tl.where(frozen, bSL, nbSL)
        nbQM = tl.where(frozen, bQM, nbQM)
        nbSH = tl.where(frozen, bSH, nbSH)
        nbnL = tl.where(frozen, bnL, nbnL)
        nbnH = tl.where(frozen, bnH, nbnH)
    return nat, nag, naSL, naQM, naSH, nanL, nanH, nbt, nbg, nbSL, nbQM, nbSH, nbnL, nbnH, kind, A, when, stage, Ptot


@triton.jit
def _cands(at, ag, aSL, aQM, aSH, bt, bg, bSL, bQM, bSH, Ptot, cst, c, lo):
    """k1_emul.cands ('abSG3'): (va, vb, vS, g1, g2, g3, okc0, okc1)."""
    d_a = Ptot - ag
    db = bg - Ptot
    smax = bSL + c * aSH
    smin = aSL + c * bSH
    okM = smax > 0
    okm = smin > 0
    sM = tl.where(okM, smax, 1.0)
    sm = tl.where(okm, smin, 1.0)
    lo2 = tl.maximum(tl.maximum(tl.where(okM, at + d_a / sM, at), tl.where(okm, bt - db / sm, at)), at)
    hi2 = tl.minimum(tl.minimum(tl.where(okM, bt - db / sM, bt), tl.where(okm, at + d_a / sm, bt)), bt)
    hi2 = tl.maximum(hi2, lo2)
    lo2 = _clamp(tl.minimum(lo2, bt), lo, 1.0)
    hi2 = _clamp(tl.minimum(hi2, bt), lo, 1.0)
    hi2 = tl.maximum(hi2, lo2)
    Na, oka = _newton(at, aQM, aSL, aSH, Ptot, c)
    va = _clamp(Na, lo, 1.0)
    Nb, okb = _newton(bt, bQM, bSL, bSH, Ptot, c)
    vb = _clamp(Nb, lo, 1.0)
    den = bg - ag
    okd = den > 0
    vS = _clamp(tl.where(okd, at + d_a * (bt - at) / tl.where(okd, den, 1.0), at), lo2, hi2)
    l0 = tl.log(lo2)
    l1 = tl.log(hi2)
    g1 = _clamp(tl.exp(l0 + tl.load(cst + _C_G) * (l1 - l0)), lo2, hi2)
    g2 = _clamp(tl.exp(l0 + tl.load(cst + _C_G + 1) * (l1 - l0)), lo2, hi2)
    g3 = _clamp(tl.exp(l0 + tl.load(cst + _C_G + 2) * (l1 - l0)), lo2, hi2)
    return va, vb, vS, g1, g2, g3, oka & (va == Na), okb & (vb == Nb)


# ================================================================================================ kernels 1-3
@triton.jit
def _k1_a(Pin, Qin, part1, V, NB, BLK: tl.constexpr):
    """k1_emul.k1_a: block sums of Pin, Qin and of Qin [Pin > 0]."""
    b = tl.cast(tl.program_id(0), tl.int64)
    j = tl.program_id(1)
    i = j * BLK + tl.arange(0, BLK)
    m = i < V
    x = tl.load(Pin + b * V + i, mask=m, other=0.0)
    y = tl.load(Qin + b * V + i, mask=m, other=0.0)
    tl.store(part1 + (b * 3) * NB + j, tl.sum(x, 0))
    tl.store(part1 + (b * 3 + 1) * NB + j, tl.sum(y, 0))
    tl.store(part1 + (b * 3 + 2) * NB + j, tl.sum(tl.where(x > 0, y, 0.0), 0))


@triton.jit(do_not_specialize=["OUTW"])
def _k1_b(Pin, Qin, part1, part2, win, out, cst, V, NB, OUTW, NBP: tl.constexpr, BLK: tl.constexpr):
    """k1_emul.k1_b: p, q (the input rows divided by their sums) into the row, block sums of p and q (part2; _k1_p1 reads the first two), the pass-1 window partials."""
    b = tl.cast(tl.program_id(0), tl.int64)
    j = tl.program_id(1)
    i = j * BLK + tl.arange(0, BLK)
    m = i < V
    sp = _RED(part1, b * 3, NB, NBP)
    sq = _RED(part1, b * 3 + 1, NB, NBP)
    spq = _RED(part1, b * 3 + 2, NB, NBP)
    p = tl.load(Pin + b * V + i, mask=m, other=0.0) / sp
    q = tl.load(Qin + b * V + i, mask=m, other=0.0) / sq
    p = tl.where(m, p, 0.0)
    q = tl.where(m, q, 0.0)
    tl.store(out + b * OUTW + i, p, mask=m)
    tl.store(out + b * OUTW + V + i, q, mask=m)
    base = b * 10 * NB + j
    tl.store(part2 + base, tl.sum(p, 0))
    tl.store(part2 + base + NB, tl.sum(q, 0))
    tl.store(part2 + base + 2 * NB, tl.sum(tl.minimum(p, q), 0))
    tl.store(part2 + base + 3 * NB, tl.sum(tl.maximum(p - q, 0.0), 0))
    tl.store(part2 + base + 4 * NB, tl.sum(tl.where(q > 0, p, 0.0), 0))
    tl.store(part2 + base + 5 * NB, tl.sum(tl.maximum(q - p, 0.0), 0))
    tl.store(part2 + base + 6 * NB, tl.sum(tl.where(p > q, q, 0.0), 0))
    tl.store(part2 + base + 7 * NB, tl.sum(tl.where(p >= q, q, 0.0), 0))
    tl.store(part2 + base + 8 * NB, tl.sum(tl.where(p < q, q, 0.0), 0))
    tl.store(part2 + base + 9 * NB, tl.sum(tl.where(p <= q, q, 0.0), 0))
    thr = tl.load(cst + _C_WT) * (spq / sq)
    pos = p > 0
    rt = tl.where(pos, q / tl.where(pos, p, 1.0), 0.0)
    inw = m & (rt > 0) & (rt < float("inf"))
    hv = inw & (q >= thr)
    wb = b * 6 * NB + j
    tl.store(win + wb, tl.min(tl.where(hv, rt, float("inf")), 0))
    tl.store(win + wb + NB, tl.max(tl.where(hv, rt, -float("inf")), 0))
    tl.store(win + wb + 2 * NB, tl.cast(tl.max(tl.where(hv, 1, 0), 0), tl.float64))
    tl.store(win + wb + 3 * NB, tl.min(tl.where(inw, rt, float("inf")), 0))
    tl.store(win + wb + 4 * NB, tl.max(tl.where(inw, rt, -float("inf")), 0))
    tl.store(win + wb + 5 * NB, tl.cast(tl.max(tl.where(inw, 1, 0), 0), tl.float64))


@triton.jit(do_not_specialize=["OUTW"])
def _k1_p1(out, part2, win, cst, Pn, Qs, R, part, ptot, pts, V, NBA, NBp, OUTW,
           NBPA: tl.constexpr, M1: tl.constexpr, MP1: tl.constexpr, GEO2: tl.constexpr, BLK: tl.constexpr):
    """k1_emul.k1_p1: windows -> grid; P = p / sum p, Qs = (q / sum q) [P > 0], r = Qs / P (0 off supp P) stored;
    block sums of P; the M1 points' partials."""
    b = tl.cast(tl.program_id(0), tl.int64)
    j = tl.program_id(1)
    sp2 = _RED(part2, b * 10, NBA, NBPA)
    sq2 = _RED(part2, b * 10 + 1, NBA, NBPA)
    k = tl.arange(0, NBPA)
    km = k < NBA
    wb = win + b * 6 * NBA + k
    hmn = tl.min(tl.load(wb, mask=km, other=float("inf")), 0)
    hmx = tl.max(tl.load(wb + NBA, mask=km, other=-float("inf")), 0)
    hany = tl.max(tl.load(wb + 2 * NBA, mask=km, other=0.0), 0)
    amn = tl.min(tl.load(wb + 3 * NBA, mask=km, other=float("inf")), 0)
    amx = tl.max(tl.load(wb + 4 * NBA, mask=km, other=-float("inf")), 0)
    aany = tl.max(tl.load(wb + 5 * NBA, mask=km, other=0.0), 0)
    c = tl.load(cst + _C_C)
    lo = tl.load(cst + _C_LO)
    mn0 = tl.where(hany > 0, hmn, amn)
    mx0 = tl.where(hany > 0, hmx, amx)
    rmin0 = tl.where(aany > 0, mn0, 1.0)
    rmax0 = tl.where(aany > 0, mx0, 1.0)
    rmin1 = tl.where(aany > 0, amn, 1.0)
    rmax1 = tl.where(aany > 0, amx, 1.0)
    T = _grid(cst, rmin0, rmax0, rmin1, rmax1, c, lo, M1, MP1, GEO2)
    i = j * BLK + tl.arange(0, BLK)
    m = i < V
    P = tl.load(out + b * OUTW + i, mask=m, other=0.0) / sp2
    Q = tl.load(out + b * OUTW + V + i, mask=m, other=0.0) / sq2
    pos = P > 0
    qs = tl.where(pos, Q, 0.0)
    r = tl.where(pos, qs / tl.where(pos, P, 1.0), 0.0)
    tl.store(Pn + b * V + i, P, mask=m)
    tl.store(Qs + b * V + i, qs, mask=m)
    tl.store(R + b * V + i, r, mask=m)
    tl.store(ptot + b * NBp + j, tl.sum(P, 0))
    rb = _bits(r)
    kk = tl.arange(0, MP1)
    for kp in tl.static_range(M1):
        _eval_store(part, b, kp, j, NBp, _pick(T, kk, kp), c, rb, P, qs, m)
    if j == 0:
        tl.store(pts + b * _PW + kk, T)
        tl.store(pts + b * _PW + _MPX, lo * 0.0)
        tl.store(pts + b * _PW + _MPX + 1, lo * 0.0)


@triton.jit
def _k1_pk(Pn, Qs, R, part_prev, pts_prev, st_prev, st_out, part, pts, ptot, cst, V, NBp, KABS,
           NPASS: tl.constexpr, MPREV: tl.constexpr, MPV: tl.constexpr, NBPP: tl.constexpr, FIRST: tl.constexpr,
           BLK: tl.constexpr):
    """k1_emul.k1_pk: absorb pass KABS (= this pass - 1), then the 6 candidates and their partials (live rows)."""
    b = tl.cast(tl.program_id(0), tl.int64)
    j = tl.program_id(1)
    at, ag, aSL, aQM, aSH, anL, anH, bt, bg, bSL, bQM, bSH, bnL, bnH, kind, A, when, stage, Ptot = _absorb(
        b, part_prev, pts_prev, st_prev, ptot, cst, NBp, KABS, NPASS, MPREV, MPV, NBPP, FIRST)
    c = tl.load(cst + _C_C)
    lo = tl.load(cst + _C_LO)
    va, vb, vS, g1, g2, g3, okc0, okc1 = _cands(at, ag, aSL, aQM, aSH, bt, bg, bSL, bQM, bSH, Ptot, cst, c, lo)
    if j == 0:
        _st_store(st_out, b, at, ag, aSL, aQM, aSH, anL, anH, bt, bg, bSL, bQM, bSH, bnL, bnH, kind, A, when, stage,
                  Ptot)
        o = pts + b * _PW
        tl.store(o + 0, va)
        tl.store(o + 1, vb)
        tl.store(o + 2, vS)
        tl.store(o + 3, g1)
        tl.store(o + 4, g2)
        tl.store(o + 5, g3)
        tl.store(o + 6, lo * 0.0 + 1.0)
        tl.store(o + 7, lo * 0.0 + 1.0)
        tl.store(o + _MPX, tl.where(okc0, 1.0, 0.0))
        tl.store(o + _MPX + 1, tl.where(okc1, 1.0, 0.0))
    if kind == 0.0:
        i = j * BLK + tl.arange(0, BLK)
        m = i < V
        P = tl.load(Pn + b * V + i, mask=m, other=0.0)
        qs = tl.load(Qs + b * V + i, mask=m, other=0.0)
        rb = _bits(tl.load(R + b * V + i, mask=m, other=0.0))
        _eval_store(part, b, 0, j, NBp, va, c, rb, P, qs, m)
        _eval_store(part, b, 1, j, NBp, vb, c, rb, P, qs, m)
        _eval_store(part, b, 2, j, NBp, vS, c, rb, P, qs, m)
        _eval_store(part, b, 3, j, NBp, g1, c, rb, P, qs, m)
        _eval_store(part, b, 4, j, NBp, g2, c, rb, P, qs, m)
        _eval_store(part, b, 5, j, NBp, g3, c, rb, P, qs, m)


# ================================================================================================ kernel 6: fin_A
@triton.jit
def _next_up(t):
    """nextafter(t, +inf) for t >= +0 (k1_emul.next_up)."""
    tb = _bits(t)
    return tl.where(t == 0.0, _flt(tb * 0 + 1), tl.where(t < float("inf"), _flt(tb + 1), t))


@triton.jit
def _next_down(t):
    """nextafter(t, 0) for t >= 0 (k1_emul.next_down)."""
    return tl.where(t > 0.0, _flt(_bits(t) - 1), 0.0)


@triton.jit
def _hi_switch(rj, c):
    """k1_emul.hi_switch: smallest float t with fl(t c) >= rj."""
    t = rj / c
    for _u in tl.static_range(3):
        t = tl.where(t * c < rj, _next_up(t), t)
    for _d in tl.static_range(3):
        tp = _next_down(t)
        t = tl.where(tp * c >= rj, tp, t)
    return t


@triton.jit
def _frec(hit, val, kd, itf, kf, Af, wf):
    """k1_emul.fallback_row.rec: first fallback certificate wins (when = the iteration)."""
    new = hit & (kf == 0.0)
    return tl.where(new, kd, kf), tl.where(new, val, Af), tl.where(new, itf, wf)


@triton.jit
def _k1_fa(Pn, Qs, R, part_prev, pts_prev, st_prev, st_out, ptot, cst, aux, Aout,
           cP, cQ, cR, evT, srt, cum, rk, V, NBp,
           NPASS: tl.constexpr, MPREV: tl.constexpr, MPV: tl.constexpr, NBPP: tl.constexpr, FIRST: tl.constexpr,
           KEND: tl.constexpr, NEP: tl.constexpr, CB: tl.constexpr, CE: tl.constexpr, COMPACT: tl.constexpr,
           FALLBACK: tl.constexpr, FBM: tl.constexpr, FBI: tl.constexpr, PROBES: tl.constexpr, MF: tl.constexpr,
           MPF: tl.constexpr, CH: tl.constexpr):
    """k1_emul.k1_fa / fin_row: one program per row."""
    b = tl.cast(tl.program_id(0), tl.int64)
    at, ag, aSL, aQM, aSH, anL, anH, bt, bg, bSL, bQM, bSH, bnL, bnH, kind, A, when, stage, Ptot = _absorb(
        b, part_prev, pts_prev, st_prev, ptot, cst, NBp, NPASS, NPASS, MPREV, MPV, NBPP, FIRST)
    c = tl.load(cst + _C_C)
    lo = tl.load(cst + _C_LO)
    eps = tl.load(cst + _C_EPS)
    zf = c * 0.0
    nev = (bnL - anL) + (anH - bnH)
    nswf = zf
    fbi = zf
    errp = zf
    if kind == 0.0:
        kcap = zf + KEND
        kcap = tl.where(kcap < V, kcap, zf + V)
        complete = (nev <= kcap) & (nev >= 0.0) & (at < bt)
        n_sw = tl.program_id(0) * 0
        if COMPACT:
            ca = at * c
            cb = bt * c
            ia = _bits(at)
            ib = _bits(bt)
            ica = _bits(ca)
            icb = _bits(cb)
            for c0 in range(0, V, CB):                    # compaction of the switching tokens, index order
                i = c0 + tl.arange(0, CB)
                m = i < V
                rr = tl.load(R + b * V + i, mask=m, other=0.0)
                rb = _bits(rr)
                sw = m & (((rb > ia) & (rb <= ib)) | ((rb > ica) & (rb <= icb)))
                swi = tl.where(sw, 1, 0)
                pos = n_sw + tl.cumsum(swi, 0) - 1
                tl.store(cP + b * V + pos, tl.load(Pn + b * V + i, mask=m, other=0.0), mask=sw)
                tl.store(cQ + b * V + pos, tl.load(Qs + b * V + i, mask=m, other=0.0), mask=sw)
                tl.store(cR + b * V + pos, rr, mask=sw)
                n_sw = n_sw + tl.sum(swi, 0)
            tl.debug_barrier()
            nswf = zf + n_sw
            # ---------------------------------------------------------------- stage 1: endgame
            if KEND > 0:
                if complete:
                    e = tl.arange(0, NEP)
                    ne = 2 * n_sw
                    ve = e < ne
                    isL = e < n_sw
                    slot = tl.where(isL, e, e - n_sw)
                    Pj = tl.load(cP + b * V + slot, mask=ve, other=0.0)
                    Qj = tl.load(cQ + b * V + slot, mask=ve, other=0.0)
                    rj = tl.load(cR + b * V + slot, mask=ve, other=0.0)
                    tH = _hi_switch(rj, c)
                    evL = ve & isL & (rj > at) & (rj <= bt)
                    evH = ve & (e >= n_sw) & (rj > ca) & (rj <= cb)
                    hsok = tl.where(evH, tl.where((tH * c >= rj) & (_next_down(tH) * c < rj), 1, 0), 1)
                    complete = complete & (tl.min(hsok, 0) > 0)
                    if complete:
                        tT = tl.where(evL, rj, tl.where(evH, tH, float("inf")))
                        dSL = tl.where(evL, Pj, 0.0)
                        hP = tl.where(evH, Pj, 0.0)                # mass that leaves high (>= 0)
                        dQM = tl.where(evL, -Qj, tl.where(evH, Qj, 0.0))
                        dnL = tl.where(evL, 1.0, 0.0)
                        dnH = tl.where(evH, -1.0, 0.0)
                        tl.store(evT + b * NEP + e, _bits(tT))
                        tl.debug_barrier()
                        for e0 in range(0, ne, CE):           # stable ranks and #{t_f <= t_e}, by counting
                            ei = e0 + tl.arange(0, CE)
                            te = tl.load(evT + b * NEP + ei, mask=ei < ne, other=0)
                            rnk = tl.zeros([CE], dtype=tl.int32)
                            cle = tl.zeros([CE], dtype=tl.int32)
                            for f0 in range(0, ne, CE):
                                fi = f0 + tl.arange(0, CE)
                                tf = tl.load(evT + b * NEP + fi, mask=fi < ne, other=0)
                                vf = (fi < ne)[None, :]
                                lt = tf[None, :] < te[:, None]
                                eq = tf[None, :] == te[:, None]
                                fl = fi[None, :] < ei[:, None]
                                rnk = rnk + tl.sum(tl.where(vf & (lt | (eq & fl)), 1, 0), 1)
                                cle = cle + tl.sum(tl.where(vf & (tf[None, :] <= te[:, None]), 1, 0), 1)
                            tl.store(rk + (b * 2) * NEP + ei, rnk, mask=ei < ne)
                            tl.store(rk + (b * 2 + 1) * NEP + ei, cle, mask=ei < ne)
                        tl.debug_barrier()
                        rka = tl.load(rk + (b * 2) * NEP + e, mask=ve, other=0)
                        tl.store(srt + (b * 5) * NEP + rka, dSL, mask=ve)
                        tl.store(srt + (b * 5 + 1) * NEP + rka, hP, mask=ve)
                        tl.store(srt + (b * 5 + 2) * NEP + rka, dQM, mask=ve)
                        tl.store(srt + (b * 5 + 3) * NEP + rka, dnL, mask=ve)
                        tl.store(srt + (b * 5 + 4) * NEP + rka, dnH, mask=ve)
                        tl.debug_barrier()
                        for fq in tl.static_range(5):
                            if fq == 1:                       # suffix sums of the H mass: reversed lanes, cumsum
                                er = NEP - 1 - e
                                sv = tl.load(srt + (b * 5 + 1) * NEP + er, mask=er < ne, other=0.0)
                                tl.store(cum + (b * 5 + 1) * NEP + er, tl.cumsum(sv, 0))
                            else:
                                sv = tl.load(srt + (b * 5 + fq) * NEP + e, mask=ve, other=0.0)
                                tl.store(cum + (b * 5 + fq) * NEP + e, tl.cumsum(sv, 0))
                        tl.debug_barrier()
                        valid = ve & (tT < float("inf"))
                        jx = tl.load(rk + (b * 2 + 1) * NEP + e, mask=ve, other=1) - 1
                        eSL = aSL + tl.load(cum + (b * 5) * NEP + jx, mask=valid, other=0.0)
                        # (fix) SH from the b side, SH(b) + H mass after t (no cancellation)
                        eSH = bSH + tl.load(cum + (b * 5 + 1) * NEP + jx + 1, mask=valid & (jx + 1 < NEP), other=0.0)
                        eQM = aQM + tl.load(cum + (b * 5 + 2) * NEP + jx, mask=valid, other=0.0)
                        enL = anL + tl.load(cum + (b * 5 + 3) * NEP + jx, mask=valid, other=0.0)
                        enH = anH + tl.load(cum + (b * 5 + 4) * NEP + jx, mask=valid, other=0.0)
                        eg = tT * eSL + eQM + (tT * c) * eSH
                        cntb = tl.sum(tl.where(valid & (tT <= bt), 1, 0), 0)
                        hasb = cntb > 0
                        jb = tl.where(hasb, cntb - 1, 0)
                        xSL = aSL + tl.load(cum + (b * 5) * NEP + jb, mask=hasb, other=0.0)
                        xSH = bSH + tl.load(cum + (b * 5 + 1) * NEP + cntb, mask=cntb < NEP, other=0.0)
                        xQM = aQM + tl.load(cum + (b * 5 + 2) * NEP + jb, mask=hasb, other=0.0)
                        xnL = anL + tl.load(cum + (b * 5 + 3) * NEP + jb, mask=hasb, other=0.0)
                        xnH = anH + tl.load(cum + (b * 5 + 4) * NEP + jb, mask=hasb, other=0.0)
                        gax = at * aSL + aQM + (at * c) * aSH
                        gbx = bt * xSL + xQM + (bt * c) * xSH
                        # merge over the columns a, b, events (k1_emul.merge in endgame_row)
                        tae = tl.where(valid & (eg <= Ptot), tT, -float("inf"))
                        taa = tl.where(gax <= Ptot, at, -float("inf"))
                        tab = tl.where(gbx <= Ptot, bt, -float("inf"))
                        tmax = tl.maximum(tl.maximum(taa, tab), tl.max(tae, 0))
                        ie = tl.min(tl.where(tae == tmax, e, NEP), 0)
                        usb = (tab == tmax) & (taa != tmax)
                        usa = taa == tmax
                        tka = tmax > at
                        nat = tl.where(tka, tl.where(usa, at, tl.where(usb, bt, _pick(tT, e, ie))), at)
                        naQM = tl.where(tka, tl.where(usa, aQM, tl.where(usb, xQM, _pick(eQM, e, ie))), aQM)
                        naSL = tl.where(tka, tl.where(usa, aSL, tl.where(usb, xSL, _pick(eSL, e, ie))), aSL)
                        naSH = tl.where(tka, tl.where(usa, aSH, tl.where(usb, xSH, _pick(eSH, e, ie))), aSH)
                        nanL = tl.where(tka, tl.where(usa, anL, tl.where(usb, xnL, _pick(enL, e, ie))), anL)
                        nanH = tl.where(tka, tl.where(usa, anH, tl.where(usb, xnH, _pick(enH, e, ie))), anH)
                        tbe = tl.where(valid & (eg > Ptot), tT, float("inf"))
                        tba = tl.where(gax > Ptot, at, float("inf"))
                        tbb = tl.where(gbx > Ptot, bt, float("inf"))
                        tmin = tl.minimum(tl.minimum(tba, tbb), tl.min(tbe, 0))
                        je = tl.min(tl.where(tbe == tmin, e, NEP), 0)
                        vsb = (tbb == tmin) & (tba != tmin)
                        vsa = tba == tmin
                        tkb = tmin < bt
                        nbt = tl.where(tkb, tl.where(vsa, at, tl.where(vsb, bt, _pick(tT, e, je))), bt)
                        nbQM = tl.where(tkb, tl.where(vsa, aQM, tl.where(vsb, xQM, _pick(eQM, e, je))), bQM)
                        nbSL = tl.where(tkb, tl.where(vsa, aSL, tl.where(vsb, xSL, _pick(eSL, e, je))), bSL)
                        nbSH = tl.where(tkb, tl.where(vsa, aSH, tl.where(vsb, xSH, _pick(eSH, e, je))), bSH)
                        nbnL = tl.where(tkb, tl.where(vsa, anL, tl.where(vsb, xnL, _pick(enL, e, je))), bnL)
                        nbnH = tl.where(tkb, tl.where(vsa, anH, tl.where(vsb, xnH, _pick(enH, e, je))), bnH)
                        # Newton roots of both merged ends, local signature (all switching tokens are events)
                        N1, ok1 = _newton(nat, naQM, naSL, naSH, Ptot, c)
                        l1m = valid & (tT <= N1)
                        sL1 = anL + tl.sum(tl.where(l1m, dnL, 0.0), 0)
                        sH1 = anH + tl.sum(tl.where(l1m, dnH, 0.0), 0)
                        h1 = complete & ok1 & (N1 >= at) & (N1 <= bt) & (N1 >= lo) & (N1 <= 1.0) & \
                            (sL1 == nanL) & (sH1 == nanH)
                        okq = tl.where(h1, 1, 0)
                        Aeg = tl.where(h1, N1, zf)
                        N2, ok2 = _newton(nbt, nbQM, nbSL, nbSH, Ptot, c)
                        l2m = valid & (tT <= N2)
                        sL2 = anL + tl.sum(tl.where(l2m, dnL, 0.0), 0)
                        sH2 = anH + tl.sum(tl.where(l2m, dnH, 0.0), 0)
                        h2 = complete & ok2 & (N2 >= at) & (N2 <= bt) & (N2 >= lo) & (N2 <= 1.0) & \
                            (sL2 == nbnL) & (sH2 == nbnH) & (okq == 0)
                        Aeg = tl.where(h2, N2, Aeg)
                        okq = tl.where(h2, 1, okq)
                        hre = valid & (eg == Ptot)
                        trm = tl.minimum(tl.minimum(tl.where(gax == Ptot, at, float("inf")),
                                                    tl.where(gbx == Ptot, bt, float("inf"))),
                                         tl.min(tl.where(hre, tT, float("inf")), 0))
                        anyr = (tl.max(tl.where(hre, 1, 0), 0) > 0) | (gax == Ptot) | (gbx == Ptot)
                        h3 = complete & anyr & (okq == 0)
                        Aeg = tl.where(h3, trm, Aeg)
                        okq = tl.where(h3, 1, okq)
                        new = (okq > 0) & (kind == 0.0)
                        A = tl.where(new, Aeg, A)
                        kind = tl.where(new, 6.0, kind)
                        stage = tl.where(new, 1.0, stage)
            # ---------------------------------------------------------------- stage 2: fallback
            if FALLBACK:
                if kind == 0.0:
                    a0t = at
                    a0SL = aSL
                    a0QM = aQM
                    a0nL = anL
                    a0nH = anH
                    b0SH = bSH
                    b0nH = bnH
                    ia0 = _bits(a0t)
                    ica0 = _bits(a0t * c)
                    kq = tl.arange(0, MPF)
                    vq = kq < MF
                    if PROBES:
                        jl = tl.minimum(tl.maximum(kq - 1, 1), FBM)
                    else:
                        jl = tl.minimum(kq + 1, FBM)
                    jv = tl.cast(jl, tl.int64)
                    kf = zf
                    Af = zf
                    wf = zf + (FBI + 1)
                    it = tl.program_id(0) * 0 + 1
                    while (it <= FBI) & (kf == 0.0):
                        itf = zf + it
                        iaa = _bits(at)
                        ibb = _bits(bt)
                        w = tl.maximum(ibb - iaa, 0)
                        qq = w // (FBM + 1)
                        rm = w % (FBM + 1)
                        Tm = _flt(iaa + qq * jv + (rm * jv) // (FBM + 1))
                        if PROBES:
                            Na, oka = _newton(at, aQM, aSL, aSH, Ptot, c)
                            Nb, okb = _newton(bt, bQM, bSL, bSH, Ptot, c)
                            va = _clamp(Na, at, bt)
                            vb = _clamp(Nb, at, bt)
                            TT = tl.where(kq == 0, va, tl.where(kq == 1, vb, Tm))
                        else:
                            TT = Tm
                        TT = tl.where(vq, TT, at)
                        tqb = _bits(TT)
                        tqcb = _bits(TT * c)
                        acc0 = tl.zeros([MPF], dtype=tl.float64)
                        acc1 = tl.zeros([MPF], dtype=tl.float64)
                        acc2 = tl.zeros([MPF], dtype=tl.float64)
                        acc3 = tl.zeros([MPF], dtype=tl.float64)
                        acc4 = tl.zeros([MPF], dtype=tl.float64)
                        for h0 in range(0, n_sw, CH):
                            jj = h0 + tl.arange(0, CH)
                            mj = (jj < n_sw)[None, :]
                            Pj = tl.load(cP + b * V + jj, mask=jj < n_sw, other=0.0)[None, :]
                            Qj = tl.load(cQ + b * V + jj, mask=jj < n_sw, other=0.0)[None, :]
                            rb2 = _bits(tl.load(cR + b * V + jj, mask=jj < n_sw, other=0.0))[None, :]
                            lowA = rb2 <= ia0
                            hiA = rb2 > ica0
                            midA = (rb2 > ia0) & (rb2 <= ica0)
                            low = rb2 <= tqb[:, None]
                            hi = rb2 > tqcb[:, None]
                            mid = (rb2 > tqb[:, None]) & (rb2 <= tqcb[:, None])
                            lw = mj & low & (rb2 > ia0)           # low at t (never low at a0)
                            hh = mj & hi                          # still high at t (never high at b0)
                            dQ = tl.where(mj & mid & (lowA | hiA), Qj, tl.where(mj & midA & (low | hi), -Qj, 0.0))
                            acc0 = acc0 + tl.sum(tl.where(lw, Pj, 0.0), 1)
                            acc1 = acc1 + tl.sum(tl.where(hh, Pj, 0.0), 1)
                            acc2 = acc2 + tl.sum(dQ, 1)
                            acc3 = acc3 + tl.cast(tl.sum(tl.where(lw, 1, 0), 1), tl.float64)
                            acc4 = acc4 + tl.cast(tl.sum(tl.where(hh, 1, 0), 1), tl.float64)
                        fSL = a0SL + acc0                         # k1_emul.fb_eval_row (b-side SH: no cancellation)
                        fSH = b0SH + acc1
                        fQM = a0QM + acc2
                        fnL = a0nL + acc3
                        fnH = b0nH + acc4
                        fg = TT * fSL + fQM + (TT * c) * fSH
                        if PROBES:
                            p0 = oka & (va == Na) & (_pick(fnL, kq, 0) == anL) & (_pick(fnH, kq, 0) == anH)
                            kf, Af, wf = _frec(p0, va, 7.0, itf, kf, Af, wf)
                            p1 = okb & (vb == Nb) & (_pick(fnL, kq, 1) == bnL) & (_pick(fnH, kq, 1) == bnH)
                            kf, Af, wf = _frec(p1, vb, 7.0, itf, kf, Af, wf)
                        h0m = vq & (fg == Ptot)
                        kf, Af, wf = _frec(tl.max(tl.where(h0m, 1, 0), 0) > 0,
                                           tl.min(tl.where(h0m, TT, float("inf")), 0), 9.0, itf, kf, Af, wf)
                        dq = tl.where(vq, tl.abs(fg - Ptot), float("inf"))
                        dqm = tl.min(dq, 0)
                        jq = tl.min(tl.where(dq == dqm, kq, MPF), 0)
                        kf, Af, wf = _frec(dqm <= eps, _pick(TT, kq, jq), 11.0, itf, kf, Af, wf)
                        at, ag, aSL, aQM, aSH, anL, anH, bt, bg, bSL, bQM, bSH, bnL, bnH = _merge(
                            TT, fg, fSL, fQM, fSH, fnL, fnH, vq, kq, Ptot,
                            at, ag, aSL, aQM, aSH, anL, anH, bt, bg, bSL, bQM, bSH, bnL, bnH, MPF)
                        Nc, _okc = _newton(at, aQM, aSL, aSH, Ptot, c)
                        kf, Af, wf = _frec((anL == bnL) & (anH == bnH), _clamp(Nc, lo, 1.0), 8.0, itf, kf, Af, wf)
                        it = it + 1
                    if kf == 0.0:
                        if (_bits(bt) - _bits(at)) == 1:
                            Nu, _oku = _newton(at, aQM, aSL, aSH, Ptot, c)
                            Af = tl.minimum(tl.maximum(Nu, at), bt)
                            kf = zf + 10.0
                            wf = zf + (FBI + 1)
                    if kf > 0.0:
                        kind = kf
                        A = Af
                        stage = zf + 2.0
                        fbi = wf
        # ---------------------------------------------------------------- last resort (v1's rules)
        closed = (anL == bnL) & (anH == bnH)
        Nl, _okl = _newton(at, aQM, aSL, aSH, Ptot, c)
        den = bg - ag
        okd = den > 0
        Ai = tl.where(okd, at + (Ptot - ag) * (bt - at) / tl.where(okd, den, 1.0), at)
        ea = tl.abs(Ptot - ag)
        eb = tl.abs(bg - Ptot)
        Ae = tl.where(ea <= eb, at, bt)
        emin = tl.minimum(ea, eb)
        use_e = emin <= eps
        k2 = tl.where(closed, 2.0, tl.where(use_e, 4.0, 5.0))
        A2 = tl.where(closed, Nl, tl.where(use_e, Ae, Ai))
        A2 = tl.minimum(tl.maximum(A2, tl.minimum(at, bt)), tl.maximum(at, bt))
        err2 = tl.where(closed, zf, tl.where(use_e, 2.0 * emin, 2.0 * tl.maximum(den, 0.0))) / Ptot
        cert = kind > 0.0
        A = tl.where(cert, A, A2)
        kind = tl.where(cert, kind, k2)
        errp = tl.where(cert, zf, err2)
    A = _clamp(A, lo, 1.0)
    _st_store(st_out, b, at, ag, aSL, aQM, aSH, anL, anH, bt, bg, bSL, bQM, bSH, bnL, bnH, kind, A, when, stage, Ptot)
    tl.store(Aout + b, A)
    o = aux + b * _NAUX
    tl.store(o + _X_A, A)
    tl.store(o + _X_KIND, kind)
    tl.store(o + _X_STAGE, stage)
    tl.store(o + _X_WHEN, when)
    tl.store(o + _X_NEV, nev)
    tl.store(o + _X_FBI, fbi)
    tl.store(o + _X_NSW, nswf)
    tl.store(o + _X_ERRP, errp)
    tl.store(o + _X_AT, at)
    tl.store(o + _X_BT, bt)
    tl.store(o + _X_PTOT, Ptot)


# ================================================================================================ kernels 7-9
@triton.jit(do_not_specialize=["OUTW"])
def _k1_fm(Pn, Qs, Aout, cst, out, part4, V, NB, OUTW, BLK: tl.constexpr):
    """k1_emul.k1_fm: M_un = min(max(Qs, A P), (c A) P) into the M slot, block sums."""
    b = tl.cast(tl.program_id(0), tl.int64)
    j = tl.program_id(1)
    c = tl.load(cst + _C_C)
    A = tl.load(Aout + b)
    i = j * BLK + tl.arange(0, BLK)
    m = i < V
    P = tl.load(Pn + b * V + i, mask=m, other=0.0)
    qs = tl.load(Qs + b * V + i, mask=m, other=0.0)
    cA = c * A
    Mu = tl.minimum(tl.maximum(qs, A * P), cA * P)
    Mu = tl.where(m, Mu, 0.0)
    tl.store(out + b * OUTW + 2 * V + i, Mu, mask=m)
    tl.store(part4 + b * NB + j, tl.sum(Mu, 0))


# ================================================================================================ host side
_CST = {}       # (s, V, device, constants) -> the constant block on the device.  NEVER evicted or cleared: a caller's
                # CUDA graph holds its address (48 doubles per (s, V))


def _dev_key(dev):
    """a device as a cache key ('cuda' without an index = the current CUDA device, as a tensor's .device reports)."""
    dev = torch.device(dev)
    if dev.type == "cuda" and dev.index is None:
        return f"cuda:{torch.cuda.current_device()}"
    return str(dev)


def _capturing(dev):
    """True while the current stream of the CUDA device `dev` is being captured into a CUDA graph."""
    dev = torch.device(dev)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return False
    with torch.cuda.device(dev):
        return bool(torch.cuda.is_current_stream_capturing())


def _cst(s, V, dev):
    """the constant block of (s, V) on the device: made on the first use OUTSIDE a capture (a host-to-device copy
    cannot be captured) and kept for good; cached per (s, V, device, constants).  s is validated FIRST (finite,
    > 0: k1_clip_fast_v3.consts' rule, ValueError): a NaN s, whose key would never match (NaN != NaN), never reaches
    the cache, and inside a capture it gets that ValueError rather than the warm-up message (review #6:
    no block was ever stored for it -- consts raised -- but the capture message was misleading).  A tensor s is
    converted on the host; a CUDA tensor s inside a capture raises (the conversion would synchronise)."""
    if isinstance(s, torch.Tensor):
        if s.is_cuda and _capturing(s.device):
            raise RuntimeError("k1_triton: inside a CUDA-graph capture s must be a python number (a CUDA tensor s "
                               "needs a host synchronisation)")
        s = s.item()
    KE.K3.consts(s)                                       # ValueError unless s is finite and > 0
    key = (float(s), int(V), _dev_key(dev), float(EPS_ROOT), float(FLAG_TOL), float(WIN_TAU))
    t = _CST.get(key)
    if t is None:
        if _capturing(dev):
            raise RuntimeError(
                "k1_triton: the constant block of this (s, V) does not exist on the device yet and cannot be made "
                "inside a CUDA-graph capture (a host-to-device copy cannot be captured); run the function once "
                "before capturing it (warm-up), as round_gpu / verifiers_gpu do")
        t = KE.consts(s, V, eps_root=EPS_ROOT, flag_tol=FLAG_TOL, win_tau=WIN_TAU).to(dev)
        _CST[key] = t
    return t


def default_cfg(V):
    """KE.Cfg from this module's knobs (NPASS, GRID, K_END, FALLBACK, FB_PROBES)."""
    if CANDS != "abSG3" or FB_M != KE.K3.FB_M:
        raise ValueError("k1_triton implements CANDS = 'abSG3' and k1_clip_fast_v3's FB_M only")
    return KE.Cfg(V, npass=NPASS, grid=GRID, k_end=K_END, fallback=FALLBACK != "off", fb_probes=FB_PROBES)


class _WS:
    """the scratch buffers of one plan shape (B, V, cfg).  Not initialised (torch.empty): a plan writes every
    location before it reads it (a row certified before a pass writes no part entries in that pass, and _absorb does not load them)."""

    def __init__(self, B, V, dev, cfg):
        e = lambda *sh, dt=F64: torch.empty(*sh, dtype=dt, device=dev)  # noqa: E731
        self.B, self.V, self.cfg = B, V, cfg
        self.NBA = triton.cdiv(V, cfg.BLK_A)
        self.NBp = triton.cdiv(V, cfg.BLK_P)
        self.NBM = triton.cdiv(V, cfg.BLK_M)
        n = cfg.NPASS
        self.part1 = e(B, 3, self.NBA)
        self.part2 = e(B, 10, self.NBA)
        self.win = e(B, 6, self.NBA)
        self.Pn, self.Qs, self.R = e(B, V), e(B, V), e(B, V)
        self.part = e(n, B, 5, KE.MPX, self.NBp)
        self.ptot = e(B, self.NBp)
        self.pts = e(n, B, KE.PW)
        self.st = e(n, B, KE.NS)
        self.Aout = e(B)
        comp = cfg.KEND > 0 or (cfg.FALLBACK and cfg.FB_ITERS > 0)
        self.cP = e(B, V) if comp else e(1)
        self.cQ = e(B, V) if comp else e(1)
        self.cR = e(B, V) if comp else e(1)
        self.evT = e(B, cfg.NEP, dt=torch.int64)
        self.srt = e(B, 5, cfg.NEP)
        self.cum = e(B, 5, cfg.NEP)
        self.rk = e(B, 2, cfg.NEP, dt=torch.int32)
        self.part4 = e(B, self.NBM)
        self.comp = comp


def _launch(ws, Pin, Qin, cst, out, aux):
    """the plan's launches.  Real Triton: CUDA tensors only, launched on the tensors' device (Triton launches on the
    CURRENT device's stream; verifiers_gpu._Graphs sets it the same way)."""
    if not REAL:
        return _launch_cur(ws, Pin, Qin, cst, out, aux)
    if not Pin.is_cuda:
        raise RuntimeError("k1_triton: the Triton kernels need CUDA tensors")
    with torch.cuda.device(Pin.device):
        return _launch_cur(ws, Pin, Qin, cst, out, aux)


def _launch_cur(ws, Pin, Qin, cst, out, aux):
    cfg = ws.cfg
    B, V = Pin.shape
    if B == 0:                                            # no launch with an empty grid
        return out
    OUTW = 3 * V
    kw = dict(num_warps=4, enable_fp_fusion=False)
    NBA, NBp, NBM = ws.NBA, ws.NBp, ws.NBM
    ga, gp, gm = (B, NBA), (B, NBp), (B, NBM)
    _k1_a[ga](Pin, Qin, ws.part1, V, NBA, BLK=cfg.BLK_A, **kw)
    _k1_b[ga](Pin, Qin, ws.part1, ws.part2, ws.win, out, cst, V, NBA, OUTW, NBP=KE.np2(NBA), BLK=cfg.BLK_A, **kw)
    _k1_p1[gp](out, ws.part2, ws.win, cst, ws.Pn, ws.Qs, ws.R, ws.part[0], ws.ptot, ws.pts[0], V, NBA, NBp, OUTW,
               NBPA=KE.np2(NBA), M1=cfg.M1, MP1=cfg.MP1, GEO2=cfg.GRID == "geo2", BLK=cfg.BLK_P, **kw)
    NBPP = KE.np2(NBp)
    for k in range(2, cfg.NPASS + 1):
        first = k == 2
        _k1_pk[gp](ws.Pn, ws.Qs, ws.R, ws.part[k - 2], ws.pts[k - 2], ws.st[max(k - 3, 0)], ws.st[k - 2],
                   ws.part[k - 1], ws.pts[k - 1], ws.ptot, cst, V, NBp, k - 1, NPASS=cfg.NPASS,
                   MPREV=cfg.M1 if first else cfg.MC, MPV=cfg.MP1 if first else cfg.MPC, NBPP=NBPP, FIRST=first,
                   BLK=cfg.BLK_P, **kw)
    n = cfg.NPASS
    first = n == 1
    _k1_fa[(B,)](ws.Pn, ws.Qs, ws.R, ws.part[n - 1], ws.pts[n - 1], ws.st[max(n - 2, 0)], ws.st[n - 1], ws.ptot,
                 cst, aux, ws.Aout, ws.cP, ws.cQ, ws.cR, ws.evT, ws.srt, ws.cum, ws.rk, V, NBp, NPASS=n,
                 MPREV=cfg.M1 if first else cfg.MC, MPV=cfg.MP1 if first else cfg.MPC, NBPP=NBPP, FIRST=first,
                 KEND=cfg.KEND, NEP=cfg.NEP, CB=cfg.CB, CE=64, COMPACT=ws.comp,
                 FALLBACK=bool(cfg.FALLBACK and cfg.FB_ITERS > 0),
                 FBM=cfg.FB_M, FBI=cfg.FB_ITERS, PROBES=cfg.FB_PROBES, MF=cfg.MF, MPF=cfg.MPF, CH=cfg.CH, **kw)
    _k1_fm[gm](ws.Pn, ws.Qs, ws.Aout, cst, out, ws.part4, V, NBM, OUTW, BLK=cfg.BLK_M, **kw)
    # normalisation and the post-hoc bound
    Z = ws.part4.sum(1)
    Ptot = ws.st[n - 1, :, 18]
    M = out[:, 2 * V:3 * V]
    M.div_(Z[:, None])
    err = 2.0 * (Z - Ptot).abs() / Ptot
    valid = torch.isfinite(M).all(1) & (M >= 0).all(1) & torch.isfinite(err)
    aux[:, KE.AX["err"]] = torch.where(valid, err, torch.full_like(err, float("inf")))
    return out


MAX_WS = int(os.environ.get("K1T_MAX_WS", "32"))
_WSC = collections.OrderedDict()    # (B, V, device, stream, cfg) -> _WS of plan_rows calls OUTSIDE a capture (LRU).
                                    # No CUDA graph references these buffers, so eviction is safe at any time; one
                                    # entry per stream (_stream_key)


def _stream_key(dev):
    """the current stream of a CUDA device as a cache key (0 on the CPU): a cached _WS is used only on the stream
    that allocated it (the caching allocator recycles a freed block on its own stream without waiting for other
    streams; round_gpu warms up on a side stream and runs eagerly on the main one; review #2)."""
    dev = torch.device(dev)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return 0
    return int(torch.cuda.current_stream(dev).cuda_stream)


def plan_rows(Pin, Qin, s, cfg=None):
    """(out [B, 3V] = [p | q | M], aux [B, NAUX]) with fresh output buffers.  CUDA: the Triton kernels; the scratch of
    a shape is cached outside captures and allocated in the capturing graph's pool inside one (module docstring).
    CPU tensors: the shim (no Triton / K1_SHIM=1) only."""
    if Qin.device != Pin.device or Qin.shape != Pin.shape:
        # the kernels read Qin in place: a Qin on another GPU would be dereferenced from Pin's device
        raise ValueError(f"k1_triton.plan_rows: Pin, Qin must be on one device with one shape (got {Pin.device} "
                         f"{tuple(Pin.shape)}, {Qin.device} {tuple(Qin.shape)})")
    Pin = Pin.to(F64).contiguous()
    Qin = Qin.to(F64).contiguous()
    B, V = Pin.shape
    dev = Pin.device
    cfg = cfg or default_cfg(V)
    if dev.type == "cuda" and not REAL:
        raise RuntimeError("k1_triton: CUDA tensors need Triton (not importable here, or K1_SHIM=1 is set); no "
                           "silent fall-back to the CPU")
    if dev.type != "cuda" and REAL:
        raise RuntimeError("k1_triton: CPU tensors need K1_SHIM=1 (CPU TILT uses the sorted reference; the CPU model "
                           "of these kernels is k1_emul.plan)")
    capturing = _capturing(dev)
    cst = _cst(s, V, dev)                                 # (raises inside a capture if it was never made)
    ws = None
    if not capturing:
        key = (B, V, _dev_key(dev), _stream_key(dev), cfg.key())
        ws = _WSC.get(key)
        if ws is None:
            while _WSC and len(_WSC) >= MAX_WS:
                _WSC.popitem(last=False)
            ws = _WSC[key] = _WS(B, V, dev, cfg)
        else:
            _WSC.move_to_end(key)
    else:
        ws = _WS(B, V, dev, cfg)                          # in the capturing graph's pool; not cached
    out = torch.empty(B, 3 * V, dtype=F64, device=dev)
    aux = torch.zeros(B, KE.NAUX, dtype=F64, device=dev)
    return _launch(ws, Pin, Qin, cst, out, aux), aux


def clear_cache():
    """drop the cached scratch buffers of plan_rows (safe at any time; the constant blocks stay)."""
    _WSC.clear()


def clip_law_only(P, Q, s):
    """Independent TILT target for ANY candidate count (the law only; the caller verifies with RRS).

    Returns (M, error_bound), both device tensors. Callers must handle error >
    FLAG_TOL with the reference TILT solver before consuming a decision.
    """
    if not REAL or not P.is_cuda:
        raise RuntimeError("clip_law_only requires CUDA and Triton")
    rows, aux = plan_rows(P, Q, min(float(s), 700.0))
    V = P.shape[1]
    return rows[:, 2 * V:3 * V], aux[:, KE.AX["err"]]
