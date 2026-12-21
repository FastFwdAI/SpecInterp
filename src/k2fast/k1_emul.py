"""k1_emul: CPU block emulator of the Triton K = 1 clip-law kernels in k1_triton.py (the non-fused clip-law path
of tilt_mcsd.target, SPECTREE_TILT_FUSED=0; with the default SPECTREE_TILT_FUSED=1 none of these kernels is executed).

The plan is k1_clip_fast_v3 (sort-free clip law: stage 0 passes, stage 1 endgame, stage 2 bit-pattern fallback,
post-hoc bound err) in the launch layout of k1_triton.py, writing the flat row [p | q | M]:
  1 _k1_a   block sums of Pin, Qin and of Qin [Pin > 0]                          (grid B x NB_A, BLK_A = 1024)
  2 _k1_b   p = Pin / sum, q = Qin / sum into the row, 10 block sums of p and q (part2), and the pass-1 windows: block
            min / max of r~ = q / p over the q-heavy tokens and over all positive finite r~   (B x NB_A)
  3 _k1_p1  P = p / sum p, Q = q / sum q, Qs = Q [P > 0], r = Qs / P (stored), block sums of P, and the class sums
            (SL, QM, SH, nL, nH) of the 18 grid points 'data4g8' ('geo2': lo, 1)       (B x NB_P, BLK_P)
  4-5 _k1_pk  every program: fixed-order reduction of the previous pass, certificates, bracket merge, closure, then
            the 6 candidates 'abSG3' and their class sums (rows certified earlier skip the V work)  (B x NB_P)
  6 _k1_fa  one program per row: the last absorption; uncertified rows: compaction of the switching tokens (index
            order), stage 1 endgame (stable ranks by counting, a scan, local signature certificate), stage 2 fallback
            (bit multisection on the compacted tokens), v1's last resort; A, aux                  (B)
  7 _k1_fm  M_un = clip(Qs, A P, (c A) P) into the M slot, block sums       (B x NB_M, BLK_M = 1024)
  8         M = M_un / Z (Z = the block-tree sum of _k1_fm's block sums), err = 2 |Z - Ptot| / Ptot and flag in aux
            (k1_triton normalises with a torch sum of the same block sums: M and err agree to rounding)

Emulation contract (what is the same as the kernels, and what is not):
  * the same blocking (BLK_A / BLK_P / BLK_M / CH), the same per-program logic and loop structure, the same float64
    elementwise operations in the same order (no FMA: the kernels run with enable_fp_fusion=False), class tests on the
    int64 bit patterns (r >= +0 or +inf, t > 0: the same answers as the float compares), integer counts exact,
    min / max exact;
  * tl.sum of a block (and of a [*, NBP] tile of partials) is emulated by tsum() (default 'fold': pairwise fold of
    the upper half of the pow2-padded lanes onto the lower half).  Triton's reduction tree is not specified (thread
    -> warp shuffle -> shared memory, layout dependent), so kernel and emulator agree to rounding, not bitwise; the
    certificate logic is exact for any association (tested here with red='fold' / 'pair' / 'seq');
  * tl.cumsum (endgame scan) is emulated by a sequential cumsum, libdevice exp / log by torch's: rounding only;
  * the CPU shim of k1_tlshim.py runs the Triton SOURCE of k1_triton.py with exactly these semantics, so shim ==
    emulator is required to be BITWISE on kernels 1-7 (p, q, M_un, A, aux): that is the line-by-line translation
    check.

Deliberate differences from k1_clip_fast_v3 (all exact to rounding):
  (d1) pass-1 windows use r~ = q / p of the normalised rows (kernel 2; the heavy threshold (WIN_TAU / V) sum_{Pin > 0}
       Qin / sum Qin): v3 uses r = Qs / P after the second normalisation.  Only the stage-0 path depends on them;
  (d2) P, Ptot, all class sums are block-tree sums (v3: torch sums);
  (d3) rows certified in a pass skip the later passes (frozen bracket; v3 keeps merging, so its diagnostic a, b,
       n_ev of certified rows differ; A, kind, stage, pass are first-come in both);
  (d4) the fallback evaluates on the compacted switching tokens of the pass bracket [a0, b0] (sums = a0's sums +
       corrections), valid only inside [a0, b0]: its Newton probes are clamped to the current bracket (v3: to
       [lo, 1]).  Certificates still need probe == unclamped root; termination is the bit multisection's.
  (d5) SH is taken from the b side in the endgame and the
       fallback: SH(t) = SH(b0) + (P mass of the switching tokens still high at t), a sum of nonnegative terms.  The
       a-side form SH(a0) - (mass that left high) (v3's endgame: sa + cumsum(-P)) cancels when the switching tokens
       carry SH(a0); the residue ~ n u SH(a0) is multiplied by fl(t c) in g and in the Newton slope, i.e. an error
       ~ n u (t / a0) Q(left-high) -- harmless for v3's narrow post-pass brackets, fatal for wide ones (fallback
       from [lo, 1] at s = 700: 104 flagged rows, L1 up to 1.0, before the fix; 0 after).
Semantics the emulator / shim do NOT share with real Triton (none changes a result for legal inputs; review
): (1) min / max here (torch.amin / amax / minimum / maximum) propagate NaN, Triton's tl.min / tl.max /
tl.minimum / tl.maximum ignore it by default -- no NaN reaches a min / max for finite inputs (a NaN input row is
flagged by err = NaN either way); (2) Triton computes -x as 0 - x, so -(+0.0) is +0.0 there and -0.0 here -- the
kernels negate only values that are added to sums or compared, never divided by or bit-compared; (3) torch promotes
a 0-dim tensor like a python scalar (int32 block + int64 scalar -> int32, f32 block x f64 scalar -> f32), Triton
promotes to the wider type: the shim is the stricter of the two, an overflow would show here first.
API
  Cfg(V, npass, grid, k_end, fallback, fb_iters, fb_probes, blk_p, red, ch)  knobs (None = k1_clip_fast_v3 defaults)
  consts(s, V) -> [NCST] float64                                       the constant block of the kernels
  plan(Pin, Qin, s, cfg=None, cst=None) -> (flat [B, 3V] = [p | q | M], aux [B, NAUX], W)
  clip_law(p, q, s, cfg=None) -> (M, A, info)                          (info: aux fields as [B] tensors, W)
"""
from __future__ import annotations

import math
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import k1_clip_fast_v3 as K3  # noqa: E402

F64 = torch.float64
I64 = torch.int64
I32 = torch.int32
INF = math.inf
CL_BLK = 1024                    # verifiers_gpu.CL_BLK (blocks of _k1_a, _k1_b, _k1_fm)

# ---- layouts shared with k1_triton (state row, points row, constants, aux)
(AT, AG, ASL, AQM, ASH, ANL, ANH, BT, BG, BSL, BQM, BSH, BNL, BNH, KIND, AA, WHEN, STAGE, PTOT) = range(19)
NS = 20                          # state row width
EFIELDS = ("t", "g", "SL", "QM", "SH", "nL", "nH")
MPX = 32                         # lane stride of the pass partial buffers (points of one pass <= 32)
PW = 40                          # points row: lanes 0..31, okc0 at 32, okc1 at 33
C_C, C_LO, C_TAY, C_EPS, C_FLAG, C_WT, C_FR, C_G = 0, 1, 2, 3, 4, 5, 6, 38
NCST = 48
AUX = ("A", "kind", "stage", "when", "n_ev", "fb_iter", "n_sw", "err_pre", "err", "flag", "a", "b", "Ptot")
NAUX = 16
AX = {n: i for i, n in enumerate(AUX)}


def np2(n):
    return 1 << max(0, (int(n) - 1).bit_length())


def cdiv(a, b):
    return -(-int(a) // int(b))


class Cfg:
    """knobs of the plan (None = the k1_clip_fast_v3 module default at construction time)."""

    def __init__(self, V, npass=None, grid=None, k_end=None, fallback=None, fb_iters=None, fb_probes=None,
                 blk_p=None, red="fold", ch=64, cb=1024):
        self.V = int(V)
        self.NPASS = int(K3.NPASS if npass is None else npass)
        self.GRID = K3.GRID if grid is None else grid
        if self.GRID not in ("data4g8", "geo2") or self.NPASS < 1:
            raise ValueError((self.GRID, self.NPASS))
        if K3.CANDS != "abSG3":
            raise ValueError("the kernels implement CANDS = 'abSG3' only")
        self.KEND = int(K3.K_END if k_end is None else k_end)
        fb = (K3.FALLBACK != "off") if fallback is None else fallback
        self.FALLBACK = bool(fb) and fb != "off"
        self.FB_M = int(K3.FB_M)
        self.FB_ITERS = int(K3.fb_iters_bound(self.FB_M) if fb_iters is None else fb_iters)
        self.FB_PROBES = bool(K3.FB_PROBES if fb_probes is None else fb_probes)
        self.BLK_A = CL_BLK
        self.BLK_M = CL_BLK
        self.BLK_P = int(blk_p or (256 if self.V <= 32768 else 512))
        self.M1 = 18 if self.GRID == "data4g8" else 2
        self.MP1 = np2(self.M1)
        self.MC = 6
        self.MPC = 8
        self.NEP = np2(2 * self.KEND) if self.KEND > 0 else 2
        self.MF = self.FB_M + (2 if self.FB_PROBES else 0)
        self.MPF = np2(self.MF)
        self.CH = int(ch)
        self.CB = int(cb)
        self.RED = red

    def key(self):
        return (self.V, self.NPASS, self.GRID, self.KEND, self.FALLBACK, self.FB_M, self.FB_ITERS, self.FB_PROBES,
                self.BLK_P, self.CH, self.CB)


def consts(s, V, eps_root=None, flag_tol=None, win_tau=None):
    """[NCST] float64: c, lo, 1e-3 (a float64 scalar source: k1_triton._absorb derives exact zeros from it), EPS_ROOT, FLAG_TOL, WIN_TAU / V, the grid fractions of
    the 32 pass-1 lanes, the 3 'G3' fractions.  (Triton passes python floats as fp32: every constant that is not
    exact in fp32 comes from this block.)  None = k1_clip_fast_v3's module value at call time."""
    se, c, lo = K3.consts(s)
    eps_root = K3.EPS_ROOT if eps_root is None else float(eps_root)
    flag_tol = K3.FLAG_TOL if flag_tol is None else float(flag_tol)
    win_tau = K3.WIN_TAU if win_tau is None else float(win_tau)
    v = [0.0] * NCST
    v[C_C], v[C_LO], v[C_TAY], v[C_EPS], v[C_FLAG], v[C_WT] = c, lo, 1e-3, eps_root, flag_tol, win_tau / V
    fr = [0.0] * 32
    for base in (2, 6):                                  # data4: 4 points with ends, f = i / (n - 1)
        for i in range(4):
            fr[base + i] = i / 3
    for i in range(8):                                   # g8: interior points, f = (i + 1) / (n + 1)
        fr[10 + i] = (i + 1) / 9
    v[C_FR:C_FR + 32] = fr
    v[C_G:C_G + 3] = [(i + 1) / 4 for i in range(3)]     # G3 of 'abSG3'
    return torch.tensor(v, dtype=F64)


# ------------------------------------------------------------------------------------------------ reductions
def tsum(x, mode="fold"):
    """tl.sum over the last dim (lanes zero padded to a power of two, as masked loads with other=0.0)."""
    n = x.shape[-1]
    N = np2(n)
    if N != n:
        x = torch.cat([x, x.new_zeros(x.shape[:-1] + (N - n,))], -1)
    if x.dtype != F64:
        return x.sum(-1)
    if mode == "fold":
        while N > 1:
            N //= 2
            x = x[..., :N] + x[..., N:]
        return x[..., 0]
    if mode == "pair":
        while N > 1:
            x = x[..., 0::2] + x[..., 1::2]
            N //= 2
        return x[..., 0]
    if mode == "seq":
        return torch.cumsum(x, -1)[..., -1]
    raise ValueError(mode)


def blocks(x, BLK, fill=0.0):
    """[B, V] -> [B, NB, BLK] (padded: the masked lanes of a load with other=fill)."""
    B, V = x.shape
    NB = cdiv(V, BLK)
    if NB * BLK != V:
        x = torch.cat([x, torch.full((B, NB * BLK - V), fill, dtype=x.dtype)], 1)
    return x.reshape(B, NB, BLK)


def lanes(V, BLK):
    NB = cdiv(V, BLK)
    return (torch.arange(NB * BLK) < V).view(NB, BLK)


def unblock(x, V):
    return x.reshape(x.shape[0], -1)[:, :V]


def bits(x):
    return x.contiguous().view(I64)


def flt(b):
    return b.contiguous().view(F64)


# ------------------------------------------------------------------------------------------------ kernels 1-2
def k1_a(Pin, Qin, cfg):
    X, Y = blocks(Pin, cfg.BLK_A), blocks(Qin, cfg.BLK_A)
    return torch.stack([tsum(X, cfg.RED), tsum(Y, cfg.RED), tsum(torch.where(X > 0, Y, 0.0), cfg.RED)], 1)


def k1_b(Pin, Qin, part1, cst, cfg):
    """(p, q [B, V], part2 [B, 10, NB_A] (block sums, k1_triton._k1_b), win [B, 6, NB_A])."""
    B, V = Pin.shape
    red = cfg.RED
    sp = tsum(part1[:, 0], red)[:, None, None]
    sq = tsum(part1[:, 1], red)[:, None, None]
    spq = tsum(part1[:, 2], red)[:, None, None]
    m = lanes(V, cfg.BLK_A)
    p = blocks(Pin, cfg.BLK_A) / sp
    q = blocks(Qin, cfg.BLK_A) / sq
    p = torch.where(m, p, 0.0)
    q = torch.where(m, q, 0.0)
    z = torch.zeros((), dtype=F64)
    part2 = torch.stack([tsum(p, red), tsum(q, red), tsum(torch.minimum(p, q), red),
                         tsum(torch.maximum(p - q, z), red), tsum(torch.where(q > 0, p, 0.0), red),
                         tsum(torch.maximum(q - p, z), red), tsum(torch.where(p > q, q, 0.0), red),
                         tsum(torch.where(p >= q, q, 0.0), red), tsum(torch.where(p < q, q, 0.0), red),
                         tsum(torch.where(p <= q, q, 0.0), red)], 1)
    thr = cst[C_WT] * (spq / sq)
    pos = p > 0
    rt = torch.where(pos, q / torch.where(pos, p, 1.0), 0.0)
    inw = m & (rt > 0) & (rt < INF)
    hv = inw & (q >= thr)
    win = torch.stack([torch.where(hv, rt, INF).amin(-1), torch.where(hv, rt, -INF).amax(-1),
                       hv.any(-1).to(F64), torch.where(inw, rt, INF).amin(-1),
                       torch.where(inw, rt, -INF).amax(-1), inw.any(-1).to(F64)], 1)
    return unblock(p, V), unblock(q, V), part2, win


# ------------------------------------------------------------------------------------------------ helpers (scalar)
def clamp(x, lo, hi):
    """torch.clamp(x, lo, hi) = min(max(x, lo), hi) (the kernels' tl.minimum(tl.maximum(...)))."""
    return torch.minimum(torch.maximum(x, torch.as_tensor(lo, dtype=F64)), torch.as_tensor(hi, dtype=F64))


def newton(e, Ptot, c):
    sig = e["SL"] + c * e["SH"]
    ok = sig > 0
    return torch.where(ok, (Ptot - e["QM"]) / torch.where(ok, sig, 1.0), e["t"]), ok


class State:
    """per-row bracket state (dicts of [B] float64 tensors) and the certificate record of v3's solve_A."""

    def __init__(self, sa, sb, kind, A, when, stage, Ptot):
        self.sa, self.sb, self.kind, self.A, self.when, self.stage, self.Ptot = sa, sb, kind, A, when, stage, Ptot

    def rec(self, hit, val, kd, k, stage=0.0):
        new = hit & (self.kind == 0)
        self.A = torch.where(new, val, self.A)
        self.kind = torch.where(new, torch.full_like(self.kind, kd), self.kind)
        if stage == 0.0:
            self.when = torch.where(new, torch.full_like(self.when, float(k)), self.when)
        self.stage = torch.where(new, torch.full_like(self.stage, stage), self.stage)

    def to_row(self):
        B = self.kind.shape[0]
        row = torch.zeros(B, NS, dtype=F64)
        for i, f in enumerate(EFIELDS):
            row[:, AT + i] = self.sa[f]
            row[:, BT + i] = self.sb[f]
        row[:, KIND], row[:, AA], row[:, WHEN], row[:, STAGE], row[:, PTOT] = \
            self.kind, self.A, self.when, self.stage, self.Ptot
        return row

    @staticmethod
    def from_row(row):
        sa = {f: row[:, AT + i].clone() for i, f in enumerate(EFIELDS)}
        sb = {f: row[:, BT + i].clone() for i, f in enumerate(EFIELDS)}
        return State(sa, sb, row[:, KIND].clone(), row[:, AA].clone(), row[:, WHEN].clone(), row[:, STAGE].clone(),
                     row[:, PTOT].clone())


def first_idx(mask, n):
    """index of the first True per row (n if none) of mask [B, n]."""
    kk = torch.arange(n)
    return torch.where(mask, kk, n).amin(1)


def merge(sa, sb, ev, Ptot):
    """v3 _merge on the columns of ev ([B, m] tensors; first-index tie semantics of torch.argmax / argmin)."""
    m = ev["t"].shape[1]
    le = ev["g"] <= Ptot[:, None]
    ta = torch.where(le, ev["t"], -INF)
    tmax = ta.amax(1)
    ia = first_idx(ta == tmax[:, None], m).clamp(max=m - 1)
    take_a = tmax > sa["t"]
    tb = torch.where(le, INF, ev["t"])
    tmin = tb.amin(1)
    ib = first_idx(tb == tmin[:, None], m).clamp(max=m - 1)
    take_b = tmin < sb["t"]
    na = {f: torch.where(take_a, ev[f].gather(1, ia[:, None])[:, 0], sa[f]) for f in EFIELDS}
    nb = {f: torch.where(take_b, ev[f].gather(1, ib[:, None])[:, 0], sb[f]) for f in EFIELDS}
    return na, nb


def root_hits(S, ev, k, eps):
    """v3 root_hits: 'root' (g == Ptot, smallest such t), then 'endpoint' (|g - Ptot| <= EPS_ROOT, first argmin)."""
    m = ev["t"].shape[1]
    hit = ev["g"] == S.Ptot[:, None]
    tt = torch.where(hit, ev["t"], INF).amin(1)
    S.rec(hit.any(1), tt, 3.0, k)
    d = (ev["g"] - S.Ptot[:, None]).abs()
    dmin = d.amin(1)
    j = first_idx(d == dmin[:, None], m).clamp(max=m - 1)
    S.rec(dmin <= eps, ev["t"].gather(1, j[:, None])[:, 0], 4.0, k)


def closed_now(S, k, c, lo):
    cl = (S.sa["nL"] == S.sb["nL"]) & (S.sa["nH"] == S.sb["nH"])
    S.rec(cl, clamp(newton(S.sa, S.Ptot, c)[0], lo, 1.0), 2.0, k)


# ------------------------------------------------------------------------------------------------ pass kernels
def grid_pts(cfg, cst, rmin0, rmax0, rmin1, rmax1):
    """[B, MP1] pass-1 points (v3 _grid 'data4g8' / 'geo2'), lanes >= M1 = 1.0 (never used)."""
    B = rmin0.shape[0]
    MP = cfg.MP1
    kk = torch.arange(MP)[None, :]
    c, lo = cst[C_C], cst[C_LO]
    if cfg.GRID == "geo2":
        return torch.where(kk == 0, lo, torch.ones((), dtype=F64)).expand(B, MP).clone()
    A0, A1 = clamp(rmin0 / c, lo, 1.0)[:, None], clamp(rmax0 / c, lo, 1.0)[:, None]
    B0, B1 = clamp(rmin0, lo, 1.0)[:, None], clamp(rmax0, lo, 1.0)[:, None]
    G0 = clamp(rmin1 / c, lo, 1.0)[:, None]
    G1 = torch.maximum(G0, clamp(rmax1, lo, 1.0)[:, None])
    W0 = torch.where(kk < 6, A0, torch.where(kk < 10, B0, G0))
    W1 = torch.where(kk < 6, A1, torch.where(kk < 10, B1, G1))
    f = cst[C_FR:C_FR + MP][None, :]
    l0 = torch.log(W0)
    l1 = torch.log(W1)
    T = torch.exp(l0 + f * (l1 - l0))
    T = torch.where((kk == 2) | (kk == 6), W0, torch.where((kk == 5) | (kk == 9), W1, T))
    T = torch.where(kk == 0, lo, torch.where(kk == 1, torch.ones((), dtype=F64), T))
    T = clamp(T, lo, 1.0)
    return torch.where(kk < cfg.M1, T, torch.ones((), dtype=F64))


def eval_blocks(P, qs, rb, m, T, c, red):
    """class sums of the points T [B, M] on the blocks P, qs, rb [B, NB, BLK] -> [B, 5, M, NB] (SL, QM, SH, nL, nH)."""
    out = []
    for k in range(T.shape[1]):
        t = T[:, k][:, None, None]
        tc = t * c
        tb, tcb = bits(t), bits(tc)
        low = rb <= tb
        high = rb > tcb
        mid = (rb > tb) & (rb <= tcb)
        out.append(torch.stack([tsum(torch.where(low, P, 0.0), red), tsum(torch.where(mid, qs, 0.0), red),
                                tsum(torch.where(high, P, 0.0), red), (low & m).sum(-1).to(F64),
                                high.sum(-1).to(F64)], 1))
    return torch.stack(out, 2)


def k1_p1(p, q, part2, win, cst, cfg):
    """pass 1: (Pn, Qs, R [B, V], part [B, 5, MPX, NB_P], ptot [B, NB_P], pts [B, PW])."""
    B, V = p.shape
    red = cfg.RED
    sp2 = tsum(part2[:, 0], red)[:, None, None]
    sq2 = tsum(part2[:, 1], red)[:, None, None]
    hmn, hmx, hany = win[:, 0].amin(-1), win[:, 1].amax(-1), win[:, 2].amax(-1)
    amn, amx, aany = win[:, 3].amin(-1), win[:, 4].amax(-1), win[:, 5].amax(-1)
    mn0 = torch.where(hany > 0, hmn, amn)
    mx0 = torch.where(hany > 0, hmx, amx)
    one = torch.ones((), dtype=F64)
    rmin0, rmax0 = torch.where(aany > 0, mn0, one), torch.where(aany > 0, mx0, one)
    rmin1, rmax1 = torch.where(aany > 0, amn, one), torch.where(aany > 0, amx, one)
    T = grid_pts(cfg, cst, rmin0, rmax0, rmin1, rmax1)
    c = cst[C_C]
    m = lanes(V, cfg.BLK_P)
    P = blocks(p, cfg.BLK_P) / sp2
    Q = blocks(q, cfg.BLK_P) / sq2
    pos = P > 0
    qs = torch.where(pos, Q, 0.0)
    r = torch.where(pos, qs / torch.where(pos, P, 1.0), 0.0)
    ptot = tsum(P, red)
    NB = P.shape[1]
    part = torch.full((B, 5, MPX, NB), math.nan, dtype=F64)        # unwritten lanes: garbage on the device
    part[:, :, :cfg.M1] = eval_blocks(P, qs, bits(r), m, T[:, :cfg.M1], c, red)
    pts = torch.full((B, PW), math.nan, dtype=F64)
    pts[:, :cfg.MP1] = T
    pts[:, MPX:MPX + 2] = 0.0
    return unblock(P, V), unblock(qs, V), unblock(r, V), part, ptot, pts


def absorb(cfg, part, pts, Mprev, first, prev_row, ptot, cst, passk):
    """the prologue of every program of passes >= 2 and of _k1_fa: reduce the previous pass (fields [B, Mprev]),
    certificates, merge, closure.  Returns State."""
    red = cfg.RED
    c, lo, eps = cst[C_C], cst[C_LO], cst[C_EPS]
    pv = part[:, :, :Mprev, :]
    if not first:
        # rows certified before this pass did not write their part entries (k1_pk evaluates live rows only): not
        # read, 0 instead (k1_triton._absorb masks these loads; every use on such a row is discarded below)
        live = prev_row[:, KIND] == 0
        pv = torch.where(live[:, None, None, None], pv, torch.zeros((), dtype=pv.dtype))
    F = [tsum(pv[:, f], red) for f in range(5)]
    T = pts[:, :Mprev]
    SL, QM, SH, nL, nH = F
    g = T * SL + QM + (T * c) * SH
    ev = dict(t=T, g=g, SL=SL, QM=QM, SH=SH, nL=nL, nH=nH)
    B = T.shape[0]
    if first:
        Ptot = tsum(ptot, red)
        sa = {f: ev[f][:, 0].clone() for f in EFIELDS}
        sb = {f: ev[f][:, 1].clone() for f in EFIELDS}
        z = torch.zeros(B, dtype=F64)
        S = State(sa, sb, z.clone(), z.clone(), torch.full((B,), cfg.NPASS + 1.0, dtype=F64),
                  torch.full((B,), 3.0, dtype=F64), Ptot)
        frozen = torch.zeros(B, dtype=torch.bool)
    else:
        S = State.from_row(prev_row)
        frozen = S.kind != 0
        okc0, okc1 = pts[:, MPX] > 0, pts[:, MPX + 1] > 0
        S.rec(okc0 & (nL[:, 0] == S.sa["nL"]) & (nH[:, 0] == S.sa["nH"]), T[:, 0], 1.0, passk)
        S.rec(okc1 & (nL[:, 1] == S.sb["nL"]) & (nH[:, 1] == S.sb["nH"]), T[:, 1], 1.0, passk)
    sa0, sb0 = S.sa, S.sb
    root_hits(S, ev, passk, eps)
    S.sa, S.sb = merge(S.sa, S.sb, ev, S.Ptot)
    closed_now(S, passk, c, lo)
    if not first:
        S.sa = {f: torch.where(frozen, sa0[f], S.sa[f]) for f in EFIELDS}
        S.sb = {f: torch.where(frozen, sb0[f], S.sb[f]) for f in EFIELDS}
    return S


def cands(S, cst):
    """v3 _candidates 'abSG3' -> (T [B, 6], okc0, okc1)."""
    c, lo = cst[C_C], cst[C_LO]
    sa, sb, Ptot = S.sa, S.sb, S.Ptot
    a, b = sa["t"], sb["t"]
    d_a = Ptot - sa["g"]
    db = sb["g"] - Ptot
    smax = sb["SL"] + c * sa["SH"]
    smin = sa["SL"] + c * sb["SH"]
    okM, okm = smax > 0, smin > 0
    sM = torch.where(okM, smax, 1.0)
    sm = torch.where(okm, smin, 1.0)
    lo2 = torch.maximum(torch.maximum(torch.where(okM, a + d_a / sM, a), torch.where(okm, b - db / sm, a)), a)
    hi2 = torch.minimum(torch.minimum(torch.where(okM, b - db / sM, b), torch.where(okm, a + d_a / sm, b)), b)
    hi2 = torch.maximum(hi2, lo2)
    lo2 = clamp(torch.minimum(lo2, b), lo, 1.0)
    hi2 = clamp(torch.minimum(hi2, b), lo, 1.0)
    hi2 = torch.maximum(hi2, lo2)

    def clip(v):
        return torch.minimum(torch.maximum(v, lo2), hi2)
    Na, oka = newton(sa, Ptot, c)
    va = clamp(Na, lo, 1.0)
    Nb, okb = newton(sb, Ptot, c)
    vb = clamp(Nb, lo, 1.0)
    den = sb["g"] - sa["g"]
    okd = den > 0
    vS = clip(torch.where(okd, a + d_a * (b - a) / torch.where(okd, den, 1.0), a))
    l0, l1 = torch.log(lo2), torch.log(hi2)
    G = [clip(torch.exp(l0 + cst[C_G + i] * (l1 - l0))) for i in range(3)]
    return torch.stack([va, vb, vS] + G, 1), oka & (va == Na), okb & (vb == Nb)


def k1_pk(cfg, Pn, Qs, R, part_prev, pts_prev, Mprev, first, prev_row, ptot, cst, passk):
    """pass passk >= 2: (state row after absorbing pass passk - 1, part [B, 5, MPX, NB_P], pts [B, PW])."""
    B, V = Pn.shape
    S = absorb(cfg, part_prev, pts_prev, Mprev, first, prev_row, ptot, cst, passk - 1)
    T, okc0, okc1 = cands(S, cst)
    pts = torch.full((B, PW), math.nan, dtype=F64)
    pts[:, :cfg.MC] = T
    pts[:, cfg.MC:cfg.MPC] = 1.0                          # padded lanes of the candidate vector
    pts[:, MPX] = okc0.to(F64)
    pts[:, MPX + 1] = okc1.to(F64)
    m = lanes(V, cfg.BLK_P)
    NB = m.shape[0]
    part = torch.full((B, 5, MPX, NB), math.nan, dtype=F64)
    live = S.kind == 0
    if live.any():
        rows = live.nonzero()[:, 0]
        P = blocks(Pn[rows], cfg.BLK_P)
        qs = blocks(Qs[rows], cfg.BLK_P)
        rb = bits(blocks(R[rows], cfg.BLK_P))
        part[rows, :, :cfg.MC] = eval_blocks(P, qs, rb, m, T[rows], cst[C_C], cfg.RED)
    return S.to_row(), part, pts


# ------------------------------------------------------------------------------------------------ kernel 6: fin_A
def next_up(t):
    """nextafter(t, +inf) for t >= +0 (bit patterns; +inf stays)."""
    b = bits(t)
    return torch.where(t == 0, flt(torch.ones_like(b)), torch.where(t < INF, flt(b + 1), t))


def next_down(t):
    """nextafter(t, 0) for t >= 0 (0 stays 0)."""
    b = bits(t)
    return torch.where(t > 0, flt(b - 1), torch.zeros_like(t))


def hi_switch(rj, c):
    """v3 hi_switch: the smallest float t with fl(t c) >= rj (rj finite >= 0): fl(rj / c), 3 steps up, 3 down."""
    t = rj / c
    for _ in range(3):
        t = torch.where(t * c < rj, next_up(t), t)
    for _ in range(3):
        tp = next_down(t)
        t = torch.where(tp * c >= rj, tp, t)
    return t


def _row_state(S, b):
    sa = {f: S.sa[f][b] for f in EFIELDS}
    sb = {f: S.sb[f][b] for f in EFIELDS}
    return sa, sb


def endgame_row(cfg, sa, sb, Ptot, cP, cQ, cR, c, lo, complete):
    """stage 1 on the compacted switching tokens (n_sw = len(cR) <= n_ev <= KEND).  Returns (A, ok) 0-d."""
    a, b = sa["t"], sb["t"]
    ca, cb = a * c, b * c
    n = cR.numel()
    tH = hi_switch(cR, c)
    evL = (cR > a) & (cR <= b)
    evH = (cR > ca) & (cR <= cb)
    hs_ok = (~evH) | ((tH * c >= cR) & (next_down(tH) * c < cR))
    complete = complete & bool(hs_ok.all())
    zero = torch.zeros((), dtype=F64)
    if not complete:
        return zero, False
    times = torch.cat([torch.where(evL, cR, INF), torch.where(evH, tH, INF)])
    zz = torch.zeros(n, dtype=F64)
    dSL = torch.cat([torch.where(evL, cP, 0.0), zz])
    hP = torch.cat([zz, torch.where(evH, cP, 0.0)])       # mass that leaves high (>= 0)
    dQM = torch.cat([torch.where(evL, -cQ, 0.0), torch.where(evH, cQ, 0.0)])
    dnL = torch.cat([evL.to(F64), zz])
    dnH = torch.cat([zz, -evH.to(F64)])
    ne = 2 * n
    NEP = cfg.NEP
    e = torch.arange(ne)
    tb = bits(times)
    lt = tb[None, :] < tb[:, None]
    eq = tb[None, :] == tb[:, None]
    rank = (lt | (eq & (e[None, :] < e[:, None]))).sum(1)
    cle = (tb[None, :] <= tb[:, None]).sum(1)
    srt = torch.zeros(5, NEP, dtype=F64)                  # the kernel's [NEP] lanes (lanes >= ne stay 0)
    for i, d in enumerate((dSL, hP, dQM, dnL, dnH)):
        srt[i, rank] = d
    cum = torch.cumsum(srt, 1)                            # tl.cumsum (association: sequential here)
    # SH from the b side: SH(t) = SH(b) + (H mass of the events after t), a suffix sum of
    # nonnegative terms.  v3's SH(a) + cumsum(-P) cancels catastrophically when the switching tokens carry all of
    # SH(a) (true SH ~ 0), and the residue is multiplied by fl(t c) (up to e^700) in g and in the Newton slope.
    suf = torch.flip(torch.cumsum(torch.flip(srt[1], [0]), 0), [0])     # suf[j] = sum_{k >= j} hP_sorted[k]
    valid = times < INF
    j = (cle - 1).clamp(min=0)
    sufc = torch.where(cle < NEP, suf[cle.clamp(max=NEP - 1)], torch.zeros((), dtype=F64))
    st_e = {"SL": sa["SL"] + cum[0, j], "SH": sb["SH"] + sufc, "QM": sa["QM"] + cum[2, j],
            "nL": sa["nL"] + cum[3, j], "nH": sa["nH"] + cum[4, j]}
    cnt_b = int((valid & (times <= b)).sum())
    sb_suf = suf[cnt_b] if cnt_b < NEP else torch.zeros((), dtype=F64)
    if cnt_b > 0:
        jb = cnt_b - 1
        stb = {"SL": sa["SL"] + cum[0, jb], "SH": sb["SH"] + sb_suf, "QM": sa["QM"] + cum[2, jb],
               "nL": sa["nL"] + cum[3, jb], "nH": sa["nH"] + cum[4, jb]}
    else:
        stb = {"SL": sa["SL"], "SH": sb["SH"] + sb_suf, "QM": sa["QM"], "nL": sa["nL"], "nH": sa["nH"]}
    vi = valid.nonzero()[:, 0]
    cols = {"t": torch.cat([a.view(1), b.view(1), times[vi]])}
    for k in ("SL", "QM", "SH", "nL", "nH"):
        cols[k] = torch.cat([sa[k].view(1), stb[k].view(1), st_e[k][vi]])
    cols["g"] = cols["t"] * cols["SL"] + cols["QM"] + (cols["t"] * c) * cols["SH"]
    ev = {k: v[None, :] for k, v in cols.items()}
    one = lambda d: {k: v.view(1) for k, v in d.items()}  # noqa: E731
    na, nb = merge(one(sa), one(sb), ev, Ptot.view(1))
    A = zero
    ok = False
    tv = times[vi]
    for e_ in (na, nb):
        N, sg = newton({k: v[0] for k, v in e_.items()}, Ptot, c)
        le = tv <= N
        sL = sa["nL"] + torch.where(le, dnL[vi], 0.0).sum()
        sH = sa["nH"] + torch.where(le, dnH[vi], 0.0).sum()
        hit = (bool(sg) and bool(N >= a) and bool(N <= b) and bool(N >= lo) and bool(N <= 1.0)
               and bool(sL == e_["nL"][0]) and bool(sH == e_["nH"][0]) and not ok)
        if hit:
            A, ok = N, True
    hitr = cols["g"] == Ptot
    if bool(hitr.any()) and not ok:
        A, ok = torch.where(hitr, cols["t"], INF).amin(), True
    return A, ok


def fb_eval_row(cfg, T, a0, b0, cP, cQ, cR, c):
    """class sums at the points T [M] (inside the pass bracket [a0, b0]) on the compacted switching tokens: chunks of
    CH tokens, each a [MPF, CH] tile summed over the CH lanes (tsum), chunks accumulated in order.  A switching token
    is never low at a0 and never high at b0, so SL(t) = SL(a0) + sum_sw P [low at t], SH(t) = SH(b0) + sum_sw P [high
    at t] (direct sums of nonnegative terms: no cancellation in the field that fl(t c) multiplies), QM(t) = QM(a0) +
    signed mid changes (absolute rounding only), nL = nL(a0) + #low, nH = nH(b0) + #high (exact)."""
    red = cfg.RED
    n = cR.numel()
    M = T.numel()
    tb = bits(T)[:, None]
    tcb = bits(T * c)[:, None]
    ia0, ica0 = bits(a0["t"]), bits(a0["t"] * c)
    acc = [torch.zeros(M, dtype=F64) for _ in range(5)]
    for c0 in range(0, n, cfg.CH):
        Pj = cP[c0:c0 + cfg.CH]
        Qj = cQ[c0:c0 + cfg.CH]
        rb = bits(cR[c0:c0 + cfg.CH])
        k = Pj.numel()
        if k < cfg.CH:                                    # masked lanes: P = Q = r = 0 (never switch)
            pad = cfg.CH - k
            Pj = torch.cat([Pj, torch.zeros(pad, dtype=F64)])
            Qj = torch.cat([Qj, torch.zeros(pad, dtype=F64)])
            rb = torch.cat([rb, torch.zeros(pad, dtype=I64)])
        mj = (torch.arange(cfg.CH) < k)[None, :]
        rb = rb[None, :]
        Pj, Qj = Pj[None, :], Qj[None, :]
        lowA = rb <= ia0
        hiA = rb > ica0
        midA = (rb > ia0) & (rb <= ica0)
        low = rb <= tb
        hi = rb > tcb
        mid = (rb > tb) & (rb <= tcb)
        lw = mj & low & (rb > ia0)                        # low at t (switching tokens are not low at a0)
        hh = mj & hi                                      # still high at t (switching tokens are not high at b0)
        dQ = torch.where(mj & mid & (lowA | hiA), Qj, torch.where(mj & midA & (low | hi), -Qj, 0.0))
        acc[0] = acc[0] + tsum(torch.where(lw, Pj, 0.0), red)
        acc[1] = acc[1] + tsum(torch.where(hh, Pj, 0.0), red)
        acc[2] = acc[2] + tsum(dQ, red)
        acc[3] = acc[3] + lw.sum(1).to(F64)
        acc[4] = acc[4] + hh.sum(1).to(F64)
    SL = a0["SL"] + acc[0]
    SH = b0["SH"] + acc[1]
    QM = a0["QM"] + acc[2]
    nL = a0["nL"] + acc[3]
    nH = b0["nH"] + acc[4]
    g = T * SL + QM + (T * c) * SH
    return dict(t=T, g=g, SL=SL, QM=QM, SH=SH, nL=nL, nH=nH)


def fallback_row(cfg, sa, sb, Ptot, cP, cQ, cR, c, lo, eps):
    """stage 2 for one row (the in-kernel loop of _k1_fa).  Returns (kind, A, when, sa, sb)."""
    m = cfg.FB_M
    a0 = dict(sa)
    b0 = dict(sb)
    kf, Af, wf = 0.0, torch.zeros((), dtype=F64), float(cfg.FB_ITERS + 1)
    js = torch.arange(1, m + 1, dtype=I64)
    it = 1
    while it <= cfg.FB_ITERS and kf == 0.0:
        ia, ib = bits(sa["t"]), bits(sb["t"])
        w = (ib - ia).clamp(min=0)
        qq, rm = w // (m + 1), w % (m + 1)
        Tb = flt(ia + qq * js + (rm * js) // (m + 1))
        if cfg.FB_PROBES:
            Na, oka = newton(sa, Ptot, c)
            Nb, okb = newton(sb, Ptot, c)
            va = clamp(Na, sa["t"], sb["t"])               # (d4): inside the current bracket
            vb = clamp(Nb, sa["t"], sb["t"])
            T = torch.cat([va.view(1), vb.view(1), Tb])
        else:
            T = Tb
        ev = fb_eval_row(cfg, T, a0, b0, cP, cQ, cR, c)

        def rec(hit, val, kd):
            nonlocal kf, Af, wf
            if hit and kf == 0.0:
                kf, Af, wf = kd, val, float(it)
        if cfg.FB_PROBES:
            rec(bool(oka) and bool(va == Na) and bool(ev["nL"][0] == sa["nL"]) and bool(ev["nH"][0] == sa["nH"]),
                va, 7.0)
            rec(bool(okb) and bool(vb == Nb) and bool(ev["nL"][1] == sb["nL"]) and bool(ev["nH"][1] == sb["nH"]),
                vb, 7.0)
        hit0 = ev["g"] == Ptot
        rec(bool(hit0.any()), torch.where(hit0, ev["t"], INF).amin(), 9.0)
        d = (ev["g"] - Ptot).abs()
        dmin = d.amin()
        j = int(first_idx((d == dmin)[None, :], d.numel())[0])
        rec(bool(dmin <= eps), ev["t"][j], 11.0)
        one = lambda dd: {k: v.view(1) for k, v in dd.items()}  # noqa: E731
        na, nb = merge(one(sa), one(sb), {k: v[None, :] for k, v in ev.items()}, Ptot.view(1))
        sa = {k: v[0] for k, v in na.items()}
        sb = {k: v[0] for k, v in nb.items()}
        cl = bool(sa["nL"] == sb["nL"]) and bool(sa["nH"] == sb["nH"])
        rec(cl, clamp(newton(sa, Ptot, c)[0], lo, 1.0), 8.0)
        it += 1
    if kf == 0.0 and int(bits(sb["t"]) - bits(sa["t"])) == 1:
        kf, Af, wf = 10.0, torch.minimum(torch.maximum(newton(sa, Ptot, c)[0], sa["t"]), sb["t"]), \
            float(cfg.FB_ITERS + 1)
    return kf, Af, wf, sa, sb


def fin_row(cfg, b, S, Pn, Qs, R, cst):
    """kernel 6 for one uncertified row b (S.kind[b] == 0); updates S in place, returns (n_ev, n_sw, fb_iter, err_pre)."""
    c, lo, eps = cst[C_C], cst[C_LO], cst[C_EPS]
    sa, sb = _row_state(S, b)
    Ptot = S.Ptot[b]
    a, bb = sa["t"], sb["t"]
    nev = (sb["nL"] - sa["nL"]) + (sa["nH"] - sb["nH"])
    K = min(cfg.KEND, cfg.V)
    complete = bool(nev <= K) and bool(nev >= 0) and bool(a < bb)
    kind, A, stage, fb_iter = float(S.kind[b]), S.A[b], float(S.stage[b]), 0.0
    n_sw = 0
    if cfg.KEND > 0 or (cfg.FALLBACK and cfg.FB_ITERS > 0):
        rb = bits(R[b])
        ia, ib, ica, icb = bits(a), bits(bb), bits(a * c), bits(bb * c)
        sw = ((rb > ia) & (rb <= ib)) | ((rb > ica) & (rb <= icb))
        idx = sw.nonzero()[:, 0]                          # index order (the kernel's prefix-count compaction)
        cP, cQ, cR = Pn[b, idx], Qs[b, idx], R[b, idx]
        n_sw = int(idx.numel())
        if cfg.KEND > 0 and complete:
            Aeg, ok = endgame_row(cfg, sa, sb, Ptot, cP, cQ, cR, c, lo, complete)
            if ok:
                kind, A, stage = 6.0, Aeg, 1.0
        if kind == 0.0 and cfg.FALLBACK and cfg.FB_ITERS > 0:
            fk, fA, fw, sa, sb = fallback_row(cfg, sa, sb, Ptot, cP, cQ, cR, c, lo, eps)
            if fk > 0:
                kind, A, stage, fb_iter = fk, fA, 2.0, fw
    a, bb = sa["t"], sb["t"]
    closed = bool(sa["nL"] == sb["nL"]) and bool(sa["nH"] == sb["nH"])
    Na = newton(sa, Ptot, c)[0]
    den = sb["g"] - sa["g"]
    okd = den > 0
    Ai = torch.where(okd, a + (Ptot - sa["g"]) * (bb - a) / torch.where(okd, den, 1.0), a)
    ea, eb = (Ptot - sa["g"]).abs(), (sb["g"] - Ptot).abs()
    Ae = torch.where(ea <= eb, a, bb)
    emin = torch.minimum(ea, eb)
    use_e = bool(emin <= eps)
    k2 = 2.0 if closed else (4.0 if use_e else 5.0)
    A2 = Na if closed else (Ae if use_e else Ai)
    A2 = torch.minimum(torch.maximum(A2, torch.minimum(a, bb)), torch.maximum(a, bb))
    err2 = (torch.zeros((), dtype=F64) if closed else (2.0 * emin if use_e else 2.0 * den.clamp(min=0.0))) / Ptot
    cert = kind > 0
    S.A[b] = clamp(A if cert else A2, lo, 1.0)
    S.kind[b] = kind if cert else k2
    S.stage[b] = stage
    for f in EFIELDS:
        S.sa[f][b] = sa[f]
        S.sb[f][b] = sb[f]
    return float(nev), float(n_sw), fb_iter, (0.0 if cert else float(err2))


def k1_fa(cfg, Pn, Qs, R, part_prev, pts_prev, Mprev, first, prev_row, ptot, cst):
    """kernel 6: (final state row [B, NS], aux [B, NAUX] (A .. Ptot; err / flag filled by plan))."""
    S = absorb(cfg, part_prev, pts_prev, Mprev, first, prev_row, ptot, cst, cfg.NPASS)
    B = S.kind.shape[0]
    lo = cst[C_LO]
    aux = torch.zeros(B, NAUX, dtype=F64)
    for b in range(B):
        sa, sb = _row_state(S, b)
        nev = float((sb["nL"] - sa["nL"]) + (sa["nH"] - sb["nH"]))
        n_sw, fbi, errp = 0.0, 0.0, 0.0
        if float(S.kind[b]) == 0.0:
            nev, n_sw, fbi, errp = fin_row(cfg, b, S, Pn, Qs, R, cst)
        else:
            S.A[b] = clamp(S.A[b], lo, 1.0)
        aux[b, AX["n_ev"]], aux[b, AX["n_sw"]], aux[b, AX["fb_iter"]], aux[b, AX["err_pre"]] = nev, n_sw, fbi, errp
    aux[:, AX["A"]], aux[:, AX["kind"]], aux[:, AX["stage"]], aux[:, AX["when"]] = S.A, S.kind, S.stage, S.when
    aux[:, AX["a"]], aux[:, AX["b"]], aux[:, AX["Ptot"]] = S.sa["t"], S.sb["t"], S.Ptot
    return S.to_row(), aux


# ------------------------------------------------------------------------------------------------ kernels 7-9
def k1_fm(cfg, Pn, Qs, A, cst):
    """M_un [B, V] (into the M slot) and its block sums part4 [B, NB_M]."""
    B, V = Pn.shape
    c = cst[C_C]
    m = lanes(V, cfg.BLK_M)
    P = blocks(Pn, cfg.BLK_M)
    qs = blocks(Qs, cfg.BLK_M)
    A3 = A[:, None, None]
    cA = c * A3
    Mu = torch.minimum(torch.maximum(qs, A3 * P), cA * P)
    Mu = torch.where(m, Mu, 0.0)
    return unblock(Mu, V), tsum(Mu, cfg.RED)


def k1_norm(cfg, Mu, part4, Ptot):
    """M = M_un / Z (Z = the block-tree sum of part4) and the post-hoc bound err = 2 |Z - Ptot| / Ptot [B]."""
    V = Mu.shape[1]
    red = cfg.RED
    m = lanes(V, cfg.BLK_M)
    Z = tsum(part4, red)
    M = blocks(Mu, cfg.BLK_M) / Z[:, None, None]
    M = torch.where(m, M, 0.0)
    err = 2.0 * (Z - Ptot).abs() / Ptot
    return unblock(M, V), err


# ------------------------------------------------------------------------------------------------ the plan
def plan(Pin, Qin, s, cfg=None, cst=None):
    """(flat [B, 3V] = [p | q | M], aux [B, NAUX], W dict of intermediate buffers) for float64 rows Pin, Qin [B, V].
    cst: the constant block (None = consts(s, V), i.e. k1_clip_fast_v3's module constants)."""
    Pin = Pin.to(F64).contiguous()
    Qin = Qin.to(F64).contiguous()
    B, V = Pin.shape
    cfg = cfg or Cfg(V)
    cst = consts(s, V) if cst is None else cst.to("cpu", F64)
    W = {}
    if B == 0:
        return torch.zeros(0, 3 * V, dtype=F64), torch.zeros(0, NAUX, dtype=F64), W
    part1 = k1_a(Pin, Qin, cfg)
    p, q, part2, win = k1_b(Pin, Qin, part1, cst, cfg)
    Pn, Qs, R, part, ptot, pts = k1_p1(p, q, part2, win, cst, cfg)
    W.update(part1=part1, part2=part2, win=win, Pn=Pn, Qs=Qs, R=R, ptot=ptot)
    W["part_1"], W["pts_1"] = part, pts
    prev = None
    Mprev = cfg.M1
    for k in range(2, cfg.NPASS + 1):
        row, part, pts = k1_pk(cfg, Pn, Qs, R, part, pts, Mprev, k == 2, prev, ptot, cst, k)
        W[f"st_{k - 1}"], W[f"part_{k}"], W[f"pts_{k}"] = row, part, pts
        prev = row
        Mprev = cfg.MC
    row, aux = k1_fa(cfg, Pn, Qs, R, part, pts, Mprev, cfg.NPASS == 1, prev, ptot, cst)
    W[f"st_{cfg.NPASS}"] = row
    A = row[:, AA]
    Mu, part4 = k1_fm(cfg, Pn, Qs, A, cst)
    M, err = k1_norm(cfg, Mu, part4, row[:, PTOT])
    aux[:, AX["err"]] = err
    aux[:, AX["flag"]] = (err > cst[C_FLAG]).to(F64)
    W.update(part4=part4, Mu=Mu)
    return torch.cat([p, q, M], 1), aux, W


def clip_law(p, q, s, cfg=None, **kw):
    """(M [B, V], A [B], info) of the emulated plan (info: the aux fields as [B] tensors, plus 'W')."""
    squeeze = p.dim() == 1
    if squeeze:
        p, q = p[None], q[None]
    V = p.shape[1]
    flat, aux, W = plan(p, q, s, cfg=cfg or Cfg(V, **kw))
    M = flat[:, 2 * V:3 * V]
    info = {n: aux[:, i] for i, n in enumerate(AUX)}
    info["W"] = W
    return M, info["A"], info
