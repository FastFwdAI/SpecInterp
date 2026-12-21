"""k1_clip_fast_v3: sort-free batched K = 1 clip-law plan (the b = 1 TILT clip law M; speculative sampling then
verifies with target M), version 3.  Torch prototype, device-agnostic, fixed shapes and loop counts, no host synchronisation on the
default path (no .item(), no data-dependent python control flow, no boolean-mask indexing, no tensors built from python
data).

This module is the reference of the non-fused clip-law path (k1_emul.py, k1_triton.py; SpecInterp's
SPECTREE_TILT_FUSED=0).  With SPECTREE_TILT_FUSED=1 (the default and the setting of every experiment in the paper) none
of its code is executed; its knob constants are part of tilt_mcsd.switches() through k1_triton.

Law (lib/tilt_interp/tilt_law.py):  P, Q = rows renormalised in float64, Qs = Q [P > 0],
r = Qs / P on supp P (0 off it), c = e^s_eff, lo = e^-s_eff, s_eff = min(s, 700),
    g(t) = sum_y clip(Qs_y, t P_y, c t P_y) = t P(r <= t) + Qs(t < r <= fl(ct)) + fl(ct) P(r > fl(ct)),
A in [lo, 1] with g(A) = Ptot (= sum P), M = clip(Qs, A P, c A P) / sum.  g is continuous, nondecreasing, piecewise
linear; its partition signature (nL, nH) = (#{r <= t}, #{r > fl(c t)}) is monotone in t (nL up, nH down).

What changed against v1 (verify2 findings F1-F5):
  F1/F2 (pass budget; no fallback for flagged rows): the solver now has three stages and is exact for EVERY row:
    stage 0  passes (pass 1 = grid, passes 2..NPASS = candidates), certificates 'newton' / 'closed' / 'root' as in v1,
             plus 'endpoint' = an evaluated point with |g - Ptot| <= EPS_ROOT (a sound bound 2 EPS_ROOT on L1);
    stage 1  ENDGAME (exact, no extra V pass on the GPU): the bracket [a, b] after the passes contains
             n_ev = (nL(b) - nL(a)) + (nH(a) - nH(b)) breakpoints (exact integers).  If n_ev <= K_END (256), all tokens
             whose class differs between a and b (<= n_ev) are extracted into K_END fixed slots (torch: topk of the
             token index; GPU: one CTA per row scans the row, deterministic compaction), every switch point is
             computed exactly (low: t = r; high: the smallest float t with fl(c t) >= r, by nextafter steps,
             verified), the <= 2 K_END events are sorted by time and accumulated onto the end sums of a, g is
             evaluated at every event, and the line root of the bracketing piece is certified by its local signature
             ('endgame'; method 'dense' = the same by O(K^2) masked sums, a cross-check);
    stage 2  FALLBACK with a termination guarantee: bracketed multisection on the float64 BIT PATTERNS of t (FB_M
             points + the two Newton probes per iteration): the bit width of the bracket shrinks to
             ceil(w / (FB_M + 1)) per iteration, so after FB_ITERS = 16 iterations (FB_M = 15, w < 2^62) the
             bracket is two adjacent floats -> 'fb_ulp' (A = the clamped line root, |g(A) - Ptot| <= 2^-52 Ptot,
             because t g'(t) <= g(t)), unless a probe / closure / root certifies it earlier.  On the GPU this is an
             in-kernel loop in the same one-CTA-per-row kernel as the endgame, on the compacted switching tokens
             (exits as soon as certified; costs time only for rows that reach it).  The torch prototype runs the
             FB_ITERS iterations with fixed shapes on all rows (fallback='masked', default) or, for CPU test speed
             only, on the rows that need it (fallback='compact': a host sync; rows are independent, so the results
             are bitwise those of 'masked', tested).
  F2 (pass-1 window misses near-saturated roots): GRID 'data4g8' = v1's 10 points + 8 log-spaced points over the
     breakpoint range of ALL tokens [max(lo, rmin_all / c), min(1, rmax_all)] (prepare() returns [B, 2] windows:
     column 0 = q-heavy tokens as in v1, column 1 = all positive finite ratios); passes use CANDS 'abSG3' (the two
     certifying Newton probes, the secant and 3 log-spaced points of the Lipschitz interval instead of v1's 1);
     NPASS = 3 (v1: 5).  Choice: k1v3_sweep.py (results_k1v3_sweep_*.json).
  F3 (loose 'interp' bound, false flags): the device-side error is now the free post-hoc bound
        err = 2 |sum M_un - Ptot| / Ptot      (sum M_un is needed anyway to normalise M)
     for EVERY row, and flag = err > FLAG_TOL.  Sound for any A: every M_un,y(t) is nondecreasing in t, so
     L1(M_un(A) - M_un(A*)) = |g(A) - g(A*)| = |sum M_un(A) - Ptot| and normalising at most doubles it.  It also
     checks the certificate logic itself (a wrong certified A would show up here).
  F4 (geo grid built with torch.tensor(list)): every constant point is a device fill (full_like) now.

Conventions of tilt_law._solve_A_sort: low <=> r <= t, high <=> r > fl(t * c), mid = the rest.  All class sums are
masked float64 sums with a fixed order; signatures are integer counts.

API
  prepare(p, q) -> (P, Q, Qs, r, Ptot, rmin [B, 2], rmax [B, 2])
  solve_A(P, Qs, r, Ptot, s, rmin, rmax, npass=None, cands=None, grid=None, k_end=None, fallback=None,
          fb_m=None, fb_iters=None, eg_method='sort') -> dict of [B] tensors (A, kind, stage, conv, conv_pass, n_ev,
          fb_iter, ...); None = the module default at call time (NPASS, CANDS, GRID, K_END, FALLBACK, FB_M)
  clip_law_fast(p, q, s, ...) -> (M [B, V], A [B], info)   info['err'] = post-hoc bound, info['flag']
  plan_ss_target(Pin, Qin, s, fp=False, status=False, ...) -> (flat [B, 3V (+1) (+FP_W)] = [q, M, R_2, ...], info)
  layout_ss_target(fp, status) -> list of (name, width)
"""
from __future__ import annotations

import math
import re

import torch

F64 = torch.float64
I64 = torch.int64
EXP_CAP = 700.0
NPASS = 3                # evaluation passes of stage 0 (pass 1 = grid)
GRID = "data4g8"         # pass-1 points: 'data<k>[g<G>]' or 'geo<m>'
CANDS = "abSG3"          # candidates of passes 2.. (letters, optional counts: see _parse_cands)
K_END = 256              # endgame capacity (switching tokens of the final bracket)
FB_M = 15                # fallback: bit-multisection points per iteration
FB_PROBES = True         # test knob: False = fallback without the Newton probes (pure bit multisection)
FALLBACK = "masked"      # 'masked' (fixed shapes, default), 'compact' (CPU test speed; host sync), 'off'
FLAG_TOL = 1e-12         # flag a row whose post-hoc L1 bound exceeds this
EPS_ROOT = 1e-15         # an evaluated point with |g - Ptot| <= this is accepted ('endpoint': L1 <= 2 EPS_ROOT)
WIN_TAU = 1e-2           # pass-1 heavy windows use the tokens with Qs >= WIN_TAU * mean(Qs)
CERT_NAMES = ("none", "newton", "closed", "root", "endpoint", "interp", "endgame",
              "fb_newton", "fb_closed", "fb_root", "fb_ulp", "fb_endpoint")
UNCERTIFIED = (0, 5)
STAGE_NAMES = ("pass", "endgame", "fallback", "none")
FP_C = (0.6180339887498949, 0.41421356237309503)      # verifiers_gpu.FP_C
FP_MULT = -7046029254386353131                        # verifiers_gpu.FP_MULT (0x9E3779B97F4A7C15 as int64)
FP_W = 4


def consts(s):
    """(s_eff, c, lo) as tilt_law: s_eff = min(s, 700), c = e^s_eff, lo = e^-s_eff (python floats)."""
    s = float(s)
    if not (s > 0 and math.isfinite(s)):
        raise ValueError(f"clip law needs a finite s > 0, got {s}")
    se = min(s, EXP_CAP)
    return se, math.exp(se), math.exp(-se)


def fb_iters_bound(m=FB_M):
    """iterations after which the bit-multisection fallback has reached adjacent floats from ANY bracket in [lo, 1]
    (w0 = bits(1.0) - bits(0.0) > the bit width of [lo, 1]; w -> ceil(w / (m + 1)))."""
    w = 0x3FF0000000000000
    k = 0
    while w > 1:
        w = -(-w // (m + 1))
        k += 1
    return k


# ------------------------------------------------------------------------------------------------ inputs
def _rows(x):
    x = x.to(F64)
    return x / x.sum(-1, keepdim=True)


def prepare(p, q):
    """tilt_law's chain on (already normalised) rows p, q: P, Q renormalised, Qs = Q [P > 0], r = Qs / P on supp P
    (0 off it), Ptot = sum P [B, 1]; rmin / rmax [B, 2]: column 0 = smallest positive / largest finite ratio among the
    tokens with Qs >= WIN_TAU mean(Qs) (v1's window; all positive finite ratios if none), column 1 = over ALL positive
    finite ratios (the breakpoint range; 1 if there are none).  On the GPU: block min / max in the pass that writes r."""
    P, Q = _rows(p), _rows(q)
    pos = P > 0
    Qs = torch.where(pos, Q, torch.zeros_like(Q))
    r = torch.where(pos, Qs / torch.where(pos, P, torch.ones_like(P)), torch.zeros_like(P))
    Ptot = P.sum(-1, keepdim=True)
    V = P.shape[-1]
    inw = (r > 0) & (r < math.inf)
    heavy = inw & (Qs >= (WIN_TAU / V) * Qs.sum(-1, keepdim=True))
    use = torch.where(heavy.any(-1, keepdim=True), heavy, inw)
    pinf = torch.full_like(r, math.inf)
    ninf = torch.full_like(r, -math.inf)
    anyw = inw.any(-1, keepdim=True)
    one = torch.ones_like(Ptot)
    cols_lo, cols_hi = [], []
    for msk in (use, inw):
        mn = torch.where(msk, r, pinf).amin(-1, keepdim=True)
        mx = torch.where(msk, r, ninf).amax(-1, keepdim=True)
        cols_lo.append(torch.where(anyw, mn, one))
        cols_hi.append(torch.where(anyw, mx, one))
    return P, Q, Qs, r, Ptot, torch.cat(cols_lo, 1), torch.cat(cols_hi, 1)


def _logpts(w0, w1, n, ends):
    """n log-spaced points of [w0, w1] ([B, 1] tensors in [lo, 1]); ends=True includes both ends (n >= 2)."""
    l0, l1 = torch.log(w0), torch.log(w1)
    out = []
    for i in range(n):
        if ends:
            if i == 0:
                out.append(w0)
                continue
            if i == n - 1:
                out.append(w1)
                continue
            f = i / (n - 1)
        else:
            f = (i + 1) / (n + 1)
        out.append(torch.exp(l0 + f * (l1 - l0)))
    return out


def _grid(grid, se, c, lo, rmin, rmax):
    """[B, m0] pass-1 points, column 0 = lo, column 1 = 1 (the forced initial ends).  Device fills only."""
    r0 = rmin[:, :1]
    if grid.startswith("geo"):
        m0 = int(grid[3:] or 8)
        pts = [torch.full_like(r0, lo), torch.ones_like(r0)]
        pts += [torch.full_like(r0, math.exp(-se * (m0 - 1 - k) / (m0 - 1))) for k in range(1, m0 - 1)]
        return torch.cat(pts, 1)
    mt = re.fullmatch(r"data(\d*)(?:g(\d+))?", grid)
    if not mt:
        raise ValueError(grid)
    k = int(mt.group(1) or 3)                             # points per heavy window (ends included), k >= 2
    G = int(mt.group(2) or 0)                             # interior points over the all-token breakpoint range
    pts = [torch.full_like(r0, lo), torch.ones_like(r0)]
    for w0, w1 in ((rmin[:, :1] / c, rmax[:, :1] / c), (rmin[:, :1], rmax[:, :1])):
        pts += _logpts(w0.clamp(lo, 1.0), w1.clamp(lo, 1.0), k, True)
    if G > 0:
        w0 = (rmin[:, 1:2] / c).clamp(lo, 1.0)
        w1 = rmax[:, 1:2].clamp(lo, 1.0)
        w1 = torch.maximum(w0, w1)
        pts += _logpts(w0, w1, G, False)
    return torch.cat(pts, 1).clamp(lo, 1.0)


# ------------------------------------------------------------------------------------------------ one pass
def evaluate(P, Qs, r, T, c):
    """class sums at the points T [B, m] (one pass over V): SL, QM, SH [B, m] float64, nL, nH [B, m] int64, g.
    (Layout [B, m, V]: contiguous reductions over V, ~10x faster on the CPU than v1's [B, V, m].)"""
    Tc = T * c
    rr = r.unsqueeze(1)
    low = rr <= T.unsqueeze(-1)
    high = rr > Tc.unsqueeze(-1)
    mid = ~(low | high)
    P3 = P.unsqueeze(1)
    Q3 = Qs.unsqueeze(1)
    z = torch.zeros((), dtype=F64, device=P.device)
    SL = torch.where(low, P3, z).sum(-1)
    QM = torch.where(mid, Q3, z).sum(-1)
    SH = torch.where(high, P3, z).sum(-1)
    nL = low.sum(-1)
    nH = high.sum(-1)
    g = T * SL + QM + Tc * SH
    return dict(t=T, g=g, SL=SL, QM=QM, SH=SH, nL=nL, nH=nH)


FIELDS = ("t", "g", "SL", "QM", "SH", "nL", "nH")


def _pick(ev, idx):
    return {k: torch.gather(ev[k], 1, idx) for k in FIELDS}


def _merge(st_a, st_b, ev, Ptot):
    """new bracket ends from the evaluated points: a = largest t with g <= Ptot (if larger than the current a),
    b = smallest t with g > Ptot (if smaller than the current b)."""
    le = ev["g"] <= Ptot
    ta = torch.where(le, ev["t"], torch.full_like(ev["t"], -math.inf))
    ia = ta.argmax(1, keepdim=True)
    ca = _pick(ev, ia)
    take_a = torch.gather(ta, 1, ia) > st_a["t"]
    tb = torch.where(le, torch.full_like(ev["t"], math.inf), ev["t"])
    ib = tb.argmin(1, keepdim=True)
    cb = _pick(ev, ib)
    take_b = torch.gather(tb, 1, ib) < st_b["t"]
    na = {k: torch.where(take_a, ca[k], st_a[k]) for k in FIELDS}
    nb = {k: torch.where(take_b, cb[k], st_b[k]) for k in FIELDS}
    return na, nb


def _newton(e, Ptot, c):
    """(root of the line of e's partition (Ptot - QM) / (SL + c SH) (e's t where the slope is 0), slope, slope > 0)."""
    sig = e["SL"] + c * e["SH"]
    ok = sig > 0
    return torch.where(ok, (Ptot - e["QM"]) / torch.where(ok, sig, torch.ones_like(sig)), e["t"]), sig, ok


def _parse_cands(cands):
    """'abSG3' -> [('a', 1), ('b', 1), ('S', 1), ('G', 3)] (a letter optionally followed by a count)."""
    out = []
    for ch, n in re.findall(r"([abABSLHG])(\d*)", cands):
        out.append((ch, int(n or 1)))
    if "".join(ch + (str(n) if n != 1 else "") for ch, n in out) != cands:
        raise ValueError(cands)
    return out


def _candidates(sa, sb, Ptot, c, lo, cands):
    """[B, m] candidates from the bracket ends (O(1) per row), certifiable mask [B, m] and end id per column
    (0 = a, 1 = b for the Newton probes, -1 otherwise).  Letters: a / b = linear Newton probes of the end lines
    (NOT clipped: certification probes), A / B = Newton steps in ln t, S = secant, L / H = the ends of the Lipschitz
    interval [lo2, hi2] (g' in [SL(a) + c SH(b), SL(b) + c SH(a)] on [a, b]), G<k> = k log-spaced interior points of
    [lo2, hi2]; everything but a / b clipped into [lo2, hi2]."""
    a, b = sa["t"], sb["t"]
    d_a = Ptot - sa["g"]                                   # >= 0
    db = sb["g"] - Ptot                                   # > 0 unless degenerate
    smax = sb["SL"] + c * sa["SH"]
    smin = sa["SL"] + c * sb["SH"]
    one = torch.ones_like(a)
    okM = smax > 0
    okm = smin > 0
    sM = torch.where(okM, smax, one)
    sm = torch.where(okm, smin, one)
    lo2 = torch.maximum(torch.maximum(torch.where(okM, a + d_a / sM, a), torch.where(okm, b - db / sm, a)), a)
    hi2 = torch.minimum(torch.minimum(torch.where(okM, b - db / sM, b), torch.where(okm, a + d_a / sm, b)), b)
    hi2 = torch.maximum(hi2, lo2)                         # rounding: keep the interval nonempty
    lo2 = torch.minimum(lo2, b).clamp(lo, 1.0)
    hi2 = torch.minimum(hi2, b).clamp(lo, 1.0)
    hi2 = torch.maximum(hi2, lo2)

    def clip(v):
        return torch.minimum(torch.maximum(v, lo2), hi2)
    out, ok, end = [], [], []
    no = torch.zeros_like(a, dtype=torch.bool)
    for ch, n in _parse_cands(cands):
        if ch in "ab":                                    # linear Newton probe of end a / b (certifiable)
            e = sa if ch == "a" else sb
            N, _, sg = _newton(e, Ptot, c)
            v = N.clamp(lo, 1.0)
            vs, oks, ends = [v], [sg & (v == N)], [0 if ch == "a" else 1]
        elif ch in "AB":                                  # Newton step in log t from end a / b
            e = sa if ch == "A" else sb
            _, sig, sg = _newton(e, Ptot, c)
            den = e["t"] * sig
            st = torch.where(sg & (den > 0), (Ptot - e["g"]) / torch.where(den > 0, den, one), torch.zeros_like(a))
            vs, oks, ends = [clip(e["t"] * torch.exp(st.clamp(-745.0, 709.0)))], [no], [-1]
        elif ch == "S":
            den = sb["g"] - sa["g"]
            okd = den > 0
            vs, oks, ends = [clip(torch.where(okd, a + d_a * (b - a) / torch.where(okd, den, one), a))], [no], [-1]
        elif ch == "L":
            vs, oks, ends = [lo2], [no], [-1]
        elif ch == "H":
            vs, oks, ends = [hi2], [no], [-1]
        elif ch == "G":
            vs = [clip(v) for v in _logpts(lo2, hi2, n, False)]
            oks, ends = [no] * n, [-1] * n
        else:
            raise ValueError(ch)
        out += vs
        ok += oks
        end += ends
    return torch.cat(out, 1), torch.cat(ok, 1), end


# ------------------------------------------------------------------------------------------------ stage 1: endgame
def hi_switch(rj, c):
    """elementwise smallest float t >= 0 with fl(t * c) >= rj (the point where a token of ratio rj leaves the high
    class), for finite rj >= 0: t0 = fl(rj / c) is within a few ulps; fixed nextafter steps up, then down."""
    t = rj / c
    pinf = torch.full_like(t, math.inf)
    zero = torch.zeros_like(t)
    for _ in range(3):
        t = torch.where(t * c < rj, torch.nextafter(t, pinf), t)
    for _ in range(3):
        tp = torch.nextafter(t, zero)
        t = torch.where(tp * c >= rj, tp, t)
    return t


def _extract(P, Qs, r, c, sa, sb, kcap):
    """the tokens whose class differs between the bracket ends a, b (<= n_ev of them), in index order, in K = min(kcap,
    V) fixed slots: (Pj, Qj, rj, valid) [B, K] (invalid slots: P = Q = r = 0, i.e. always low with no mass).  torch:
    topk of the token index; GPU: the one-CTA-per-row kernel scans the row and compacts in index order."""
    B, V = P.shape
    a, b = sa["t"], sb["t"]
    sw = ((r <= b) & ~(r <= a)) | ((r > a * c) & ~(r > b * c))
    K = min(int(kcap), V)
    iota = torch.arange(V, dtype=I64, device=P.device).expand(B, V)
    key = torch.where(sw, iota, torch.full_like(iota, V))
    kv, idx = torch.topk(key, K, dim=1, largest=False, sorted=True)
    valid = kv < V
    zf = torch.zeros((), dtype=F64, device=P.device)
    Pj = torch.where(valid, torch.gather(P, 1, idx), zf)
    Qj = torch.where(valid, torch.gather(Qs, 1, idx), zf)
    rj = torch.where(valid, torch.gather(r, 1, idx), zf)
    return Pj, Qj, rj, valid, K


def _endgame(P, Qs, r, Ptot, c, lo, sa, sb, kcap, method="sort"):
    """stage 1.  (A [B, 1], ok [B, 1], n_ev [B, 1]).  ok: the bracket [a, b] holds n_ev <= K breakpoints (so all of its
    switching tokens are in the K slots), every switch point is exact, and the line root of the bracketing piece has
    that piece's signature (computed from the end sums of a plus the extracted tokens: every other token has the same
    class on all of [a, b]).
      method 'sort' (default; what the GPU kernel does in one CTA): the <= 2K events (token becomes low at t = r, leaves
            high at t = hi_switch(r)) sorted by time, cumulative class sums, g at every event time (the state after
            all events with time <= t), merge, local signature of the Newton root;
      method 'dense': the same quantities by O(K^2) masked sums ([B, 2 + 2K, K]; a cross-check)."""
    a, b = sa["t"], sb["t"]
    ca, cb = a * c, b * c
    nev = (sb["nL"] - sa["nL"]) + (sa["nH"] - sb["nH"])
    Pj, Qj, rj, valid, K = _extract(P, Qs, r, c, sa, sb, kcap)
    complete = (nev <= K) & (nev >= 0) & (a < b)
    zf = torch.zeros((), dtype=F64, device=P.device)
    tH = hi_switch(rj, c)
    lowA, hiA = rj <= a, rj > ca
    lowB, hiB = rj <= b, rj > cb
    if method == "dense":
        tau = torch.minimum(torch.maximum(torch.cat([a, b, rj, tH], 1), a), b)
        rr = rj[:, None, :]
        tt = tau[:, :, None]
        lowT = rr <= tt
        hiT = rr > tt * c
        midT = ~(lowT | hiT)
        lA, hA = lowA[:, None, :], hiA[:, None, :]
        mA = ~(lA | hA)
        P3, Q3 = Pj[:, None, :], Qj[:, None, :]

        def dsum(mT, mA_, X):
            return torch.where(mT, X, zf).sum(2) - torch.where(mA_, X, zf).sum(2)
        ev = dict(t=tau, SL=sa["SL"] + dsum(lowT, lA, P3), QM=sa["QM"] + dsum(midT, mA, Q3),
                  SH=sa["SH"] + dsum(hiT, hA, P3), nL=sa["nL"] + (lowT.sum(2) - lA.sum(2)),
                  nH=sa["nH"] + (hiT.sum(2) - hA.sum(2)))
        nLA = lowA.sum(1, keepdim=True)
        nHA = hiA.sum(1, keepdim=True)

        def sig_at(t):
            return (sa["nL"] + ((rj <= t).sum(1, keepdim=True) - nLA),
                    sa["nH"] + ((rj > t * c).sum(1, keepdim=True) - nHA))
    elif method == "sort":
        evL = valid & ~lowA & lowB                        # becomes low at t = r (in (a, b])
        evH = valid & hiA & ~hiB                          # leaves high at t = tH (in (a, b])
        hs_ok = ~evH | ((tH * c >= rj) & (torch.nextafter(tH, torch.zeros_like(tH)) * c < rj))
        complete = complete & hs_ok.all(1, keepdim=True)
        zl = torch.zeros_like(rj, dtype=I64)
        zz = torch.zeros_like(rj)
        times = torch.cat([torch.where(evL, rj, torch.full_like(rj, math.inf)),
                           torch.where(evH, tH, torch.full_like(rj, math.inf))], 1)
        dSL = torch.cat([torch.where(evL, Pj, zz), zz], 1)
        dSH = torch.cat([zz, torch.where(evH, -Pj, zz)], 1)
        dQM = torch.cat([torch.where(evL, -Qj, zz), torch.where(evH, Qj, zz)], 1)
        dnL = torch.cat([evL.to(I64), zl], 1)
        dnH = torch.cat([zl, -evH.to(I64)], 1)
        ts, perm = torch.sort(times, dim=1, stable=True)
        cum = {k: torch.cumsum(torch.gather(x, 1, perm), 1)
               for k, x in (("SL", dSL), ("SH", dSH), ("QM", dQM), ("nL", dnL), ("nH", dnH))}

        def state(tq):                                    # class sums / signature after all events with time <= tq
            j = torch.searchsorted(ts, tq.contiguous(), right=True) - 1
            has = j >= 0
            jj = j.clamp(min=0)
            return {k: sa[k] + torch.where(has, torch.gather(cum[k], 1, jj), torch.zeros_like(cum[k][:, :1]))
                    for k in ("SL", "SH", "QM", "nL", "nH")}
        tau = torch.cat([a, b, torch.where(torch.isfinite(ts), ts, a.expand_as(ts))], 1)
        ev = dict(t=tau, **state(tau))

        def sig_at(t):
            stt = state(t)
            return stt["nL"], stt["nH"]
    else:
        raise ValueError(method)
    ev["g"] = ev["t"] * ev["SL"] + ev["QM"] + (ev["t"] * c) * ev["SH"]
    na, nb = _merge(sa, sb, ev, Ptot)
    A = torch.zeros_like(a)
    ok = torch.zeros_like(complete)
    for e in (na, nb):
        N, _, sg = _newton(e, Ptot, c)
        sL, sH = sig_at(N)
        hit = complete & sg & (N >= a) & (N <= b) & (N >= lo) & (N <= 1.0) & (sL == e["nL"]) & (sH == e["nH"]) & ~ok
        A = torch.where(hit, N, A)
        ok = ok | hit
    hitr = ev["g"] == Ptot                                # an evaluated switch point is a root
    tr = torch.where(hitr, ev["t"], torch.full_like(ev["t"], math.inf)).amin(1, keepdim=True)
    hit = complete & hitr.any(1, keepdim=True) & ~ok
    A = torch.where(hit, tr, A)
    ok = ok | hit
    return A, ok, nev


# ------------------------------------------------------------------------------------------------ stage 2: fallback
def _fallback(P, Qs, r, Ptot, c, lo, sa, sb, iters, m):
    """stage 2: bracketed multisection on the float64 bit patterns of t (m points) + the two certifying Newton
    probes per iteration.  Returns (kind [B, 1] (0 / 7 / 8 / 9 / 10 / 11), A [B, 1], iteration [B, 1]).  After
    fb_iters_bound(m) iterations every bracket with monotone evaluated g is two adjacent floats ('fb_ulp')."""
    B = P.shape[0]
    dev = P.device
    kind = torch.zeros(B, 1, dtype=I64, device=dev)
    A = torch.zeros(B, 1, dtype=F64, device=dev)
    when = torch.full((B, 1), iters + 1, dtype=I64, device=dev)

    def rec(hit, val, kd, it):
        nonlocal kind, A, when
        new = hit & (kind == 0)
        A = torch.where(new, val, A)
        kind = torch.where(new, torch.full_like(kind, kd), kind)
        when = torch.where(new, torch.full_like(when, it), when)
    js = torch.arange(1, m + 1, dtype=I64, device=dev)[None, :]
    for it in range(1, iters + 1):
        ia = sa["t"].contiguous().view(I64)
        ib = sb["t"].contiguous().view(I64)
        w = (ib - ia).clamp(min=0)
        qq, rm = w // (m + 1), w % (m + 1)
        Tb = (ia + qq * js + (rm * js) // (m + 1)).view(F64)
        if FB_PROBES:
            Na, _, oka = _newton(sa, Ptot, c)
            Nb, _, okb = _newton(sb, Ptot, c)
            va, vb = Na.clamp(lo, 1.0), Nb.clamp(lo, 1.0)
            T = torch.cat([va, vb, Tb], 1)
        else:                                             # test knob: pure bit multisection (termination check)
            T = Tb
        ev = evaluate(P, Qs, r, T, c)
        if FB_PROBES:
            rec(oka & (va == Na) & (ev["nL"][:, :1] == sa["nL"]) & (ev["nH"][:, :1] == sa["nH"]), va, 7, it)
            rec(okb & (vb == Nb) & (ev["nL"][:, 1:2] == sb["nL"]) & (ev["nH"][:, 1:2] == sb["nH"]), vb, 7, it)
        hit0 = ev["g"] == Ptot
        rec(hit0.any(1, keepdim=True),
            torch.where(hit0, ev["t"], torch.full_like(ev["t"], math.inf)).amin(1, keepdim=True), 9, it)
        d = (ev["g"] - Ptot).abs()
        j = d.argmin(1, keepdim=True)
        rec(torch.gather(d, 1, j) <= EPS_ROOT, torch.gather(ev["t"], 1, j), 11, it)
        sa, sb = _merge(sa, sb, ev, Ptot)
        cl = (sa["nL"] == sb["nL"]) & (sa["nH"] == sb["nH"])
        rec(cl, _newton(sa, Ptot, c)[0].clamp(lo, 1.0), 8, it)
    ia = sa["t"].contiguous().view(I64)
    ib = sb["t"].contiguous().view(I64)
    Na = _newton(sa, Ptot, c)[0]
    rec((ib - ia == 1), torch.minimum(torch.maximum(Na, sa["t"]), sb["t"]), 10, iters + 1)
    return kind, A, when, sa, sb


def _fallback_compact(P, Qs, r, Ptot, c, lo, sa, sb, iters, m, need):
    """the same computation on the rows with need [B, 1] only (host sync: CPU test speed); bitwise 'masked'."""
    B = P.shape[0]
    rows = need[:, 0].nonzero()[:, 0]
    kind = torch.zeros(B, 1, dtype=I64, device=P.device)
    A = torch.zeros(B, 1, dtype=F64, device=P.device)
    when = torch.full((B, 1), iters + 1, dtype=I64, device=P.device)
    if rows.numel() == 0:
        return kind, A, when, sa, sb
    sub = lambda d: {k: v[rows] for k, v in d.items()}  # noqa: E731
    k2, A2, w2, sa2, sb2 = _fallback(P[rows], Qs[rows], r[rows], Ptot[rows], c, lo, sub(sa), sub(sb), iters, m)
    kind[rows], A[rows], when[rows] = k2, A2, w2
    sa = {k: v.clone() for k, v in sa.items()}
    sb = {k: v.clone() for k, v in sb.items()}
    for k in FIELDS:
        sa[k][rows] = sa2[k]
        sb[k][rows] = sb2[k]
    return kind, A, when, sa, sb


# ------------------------------------------------------------------------------------------------ A solver
def solve_A(P, Qs, r, Ptot, s, rmin, rmax, npass=None, cands=None, grid=None, k_end=None, fallback=None,
            fb_m=None, fb_iters=None, eg_method="sort", trace=False):
    """A for rows P, Qs, r [B, V] (prepare()), Ptot [B, 1], rmin, rmax [B, 2] (or v1's [B, 1]: then the all-token
    window is the heavy one).  Fixed loop counts, no host synchronisation unless fallback='compact'.

    Returned [B] tensors: A, kind (CERT_NAMES), stage (0 pass, 1 endgame, 2 fallback, 3 none), conv (certified),
    conv_pass (pass of a stage-0 certificate; npass + 1 if none, v1's meaning), n_ev (breakpoints in the bracket after
    the passes), fb_iter (fallback iteration of the certificate), err_pre (device bound before M: 0 for exact
    certificates, 2 |g - Ptot| / Ptot for 'endpoint', the bracket bound for 'interp')."""
    npass = NPASS if npass is None else npass             # None = the module defaults at call time
    cands = CANDS if cands is None else cands
    grid = GRID if grid is None else grid
    k_end = K_END if k_end is None else k_end
    fallback = FALLBACK if fallback is None else fallback
    fb_m = FB_M if fb_m is None else fb_m
    se, c, lo = consts(s)
    if rmin.shape[1] == 1:
        rmin, rmax = torch.cat([rmin, rmin], 1), torch.cat([rmax, rmax], 1)
    if fb_iters is None:
        fb_iters = fb_iters_bound(fb_m)
    B = P.shape[0]
    dev = P.device
    T0 = _grid(grid, se, c, lo, rmin, rmax)
    ev = evaluate(P, Qs, r, T0, c)
    # forced initial ends: lo (column 0) and 1 (column 1), whatever their computed g (the reference's defaults)
    sa = _pick(ev, torch.zeros(B, 1, dtype=I64, device=dev))
    sb = _pick(ev, torch.ones(B, 1, dtype=I64, device=dev))
    zeroB = torch.zeros(B, 1, dtype=F64, device=dev)
    st = dict(kind=torch.zeros(B, 1, dtype=I64, device=dev), A=zeroB.clone(),
              when=torch.full((B, 1), npass + 1, dtype=I64, device=dev),
              stage=torch.full((B, 1), 3, dtype=I64, device=dev))

    def record(hit, val, kd, k, stage=0):
        new = hit & (st["kind"] == 0)
        st["A"] = torch.where(new, val, st["A"])
        st["kind"] = torch.where(new, torch.full_like(st["kind"], kd), st["kind"])
        if stage == 0:
            st["when"] = torch.where(new, torch.full_like(st["when"], k), st["when"])
        st["stage"] = torch.where(new, torch.full_like(st["stage"], stage), st["stage"])

    def root_hits(ev, k):
        hit = ev["g"] == Ptot
        tt = torch.where(hit, ev["t"], torch.full_like(ev["t"], math.inf)).amin(1, keepdim=True)
        record(hit.any(1, keepdim=True), tt, 3, k)
        d = (ev["g"] - Ptot).abs()
        j = d.argmin(1, keepdim=True)
        record(torch.gather(d, 1, j) <= EPS_ROOT, torch.gather(ev["t"], 1, j), 4, k)

    def closed_now(k):
        cl = (sa["nL"] == sb["nL"]) & (sa["nH"] == sb["nH"])
        record(cl, _newton(sa, Ptot, c)[0].clamp(lo, 1.0), 2, k)

    root_hits(ev, 1)
    sa, sb = _merge(sa, sb, ev, Ptot)
    closed_now(1)
    hist = [(sa["t"].clone(), sb["t"].clone())] if trace else None
    for k in range(2, npass + 1):
        T, okc, end = _candidates(sa, sb, Ptot, c, lo, cands)
        ev = evaluate(P, Qs, r, T, c)
        for j, e in enumerate(end):
            if e < 0:
                continue
            ee = sa if e == 0 else sb
            cj = okc[:, j:j + 1] & (ev["nL"][:, j:j + 1] == ee["nL"]) & (ev["nH"][:, j:j + 1] == ee["nH"])
            record(cj, T[:, j:j + 1], 1, k)
        root_hits(ev, k)
        sa, sb = _merge(sa, sb, ev, Ptot)
        closed_now(k)
        if trace:
            hist.append((sa["t"].clone(), sb["t"].clone()))
    # ---- stage 1: endgame on the bracket after the passes
    if k_end and k_end > 0:
        Aeg, okeg, nev = _endgame(P, Qs, r, Ptot, c, lo, sa, sb, k_end, method=eg_method)
        record(okeg, Aeg, 6, npass + 1, stage=1)
    else:
        nev = (sb["nL"] - sa["nL"]) + (sa["nH"] - sb["nH"])
    # ---- stage 2: fallback with a termination guarantee
    fb_when = torch.full((B, 1), 0, dtype=I64, device=dev)
    if fallback != "off" and fb_iters > 0:
        need = st["kind"] == 0
        if fallback == "compact":
            fk, fA, fw, sa, sb = _fallback_compact(P, Qs, r, Ptot, c, lo, sa, sb, fb_iters, fb_m, need)
        elif fallback == "masked":
            fk, fA, fw, sa, sb = _fallback(P, Qs, r, Ptot, c, lo, sa, sb, fb_iters, fb_m)
        else:
            raise ValueError(fallback)
        hitf = need & (fk > 0)
        fb_when = torch.where(hitf, fw, fb_when)
        st["A"] = torch.where(hitf, fA, st["A"])
        st["stage"] = torch.where(hitf, torch.full_like(st["stage"], 2), st["stage"])
        st["kind"] = torch.where(hitf, fk, st["kind"])
    # ---- last resort (should not be reached): v1's rules
    a, b = sa["t"], sb["t"]
    closed = (sa["nL"] == sb["nL"]) & (sa["nH"] == sb["nH"])
    Na, _, _ = _newton(sa, Ptot, c)
    den = sb["g"] - sa["g"]
    okd = den > 0
    Ai = torch.where(okd, a + (Ptot - sa["g"]) * (b - a) / torch.where(okd, den, torch.ones_like(den)), a)
    ea = (Ptot - sa["g"]).abs()
    eb = (sb["g"] - Ptot).abs()
    Ae = torch.where(ea <= eb, a, b)
    emin = torch.minimum(ea, eb)
    use_e = emin <= EPS_ROOT
    k2 = torch.where(closed, torch.full_like(st["kind"], 2),
                     torch.where(use_e, torch.full_like(st["kind"], 4), torch.full_like(st["kind"], 5)))
    A2 = torch.where(closed, Na, torch.where(use_e, Ae, Ai))
    A2 = torch.minimum(torch.maximum(A2, torch.minimum(a, b)), torch.maximum(a, b))
    err2 = torch.where(closed, zeroB, torch.where(use_e, 2.0 * emin, 2.0 * den.clamp(min=0.0)) / Ptot)
    cert = st["kind"] > 0
    A = torch.where(cert, st["A"], A2).clamp(lo, 1.0)
    kind = torch.where(cert, st["kind"], k2)
    err_pre = torch.where(cert, zeroB, err2)
    out = dict(A=A[:, 0], kind=kind[:, 0], stage=st["stage"][:, 0], err_pre=err_pre[:, 0],
               conv=((kind[:, 0] != 0) & (kind[:, 0] != 5)), conv_pass=st["when"][:, 0], n_ev=nev[:, 0],
               fb_iter=fb_when[:, 0], a=a[:, 0], b=b[:, 0], ga=sa["g"][:, 0], gb=sb["g"][:, 0],
               A_interp=Ai[:, 0], A_newton=Na[:, 0], c=c, lo=lo, se=se)
    out["err"] = out["err_pre"]                           # replaced by the post-hoc bound in clip_law_fast
    out["flag"] = out["err"] > FLAG_TOL
    if trace:
        out["hist"] = hist
    return out


# ------------------------------------------------------------------------------------------------ the law / plans
def clip_law_fast(p, q, s, npass=None, cands=None, grid=None, k_end=None, fallback=None, fb_m=None,
                  fb_iters=None, eg_method="sort"):
    """(M [B, V], A [B], info) for finite s > 0: the clip law of tilt_law.tilt_law(p, q, s) (same normalisation
    chain and the same M formula; A from solve_A).  p, q: [B, V] or [V].  info['err'] = the post-hoc L1 bound
    2 |sum M_un - Ptot| / Ptot (every row), info['flag'] = err > FLAG_TOL, info['Z'] = sum M_un."""
    squeeze = p.dim() == 1
    if squeeze:
        p, q = p[None], q[None]
    P, Q, Qs, r, Ptot, rmin, rmax = prepare(p, q)
    info = solve_A(P, Qs, r, Ptot, s, rmin, rmax, npass=npass, cands=cands, grid=grid, k_end=k_end,
                   fallback=fallback, fb_m=fb_m, fb_iters=fb_iters, eg_method=eg_method)
    A2 = info["A"][:, None]
    c = info["c"]
    M = torch.minimum(torch.maximum(Qs, A2 * P), c * A2 * P)
    Z = M.sum(-1, keepdim=True)
    err = (2.0 * (Z - Ptot).abs() / Ptot)[:, 0]
    M = M / Z
    info["err"] = err
    info["flag"] = err > FLAG_TOL
    info["Z"] = Z[:, 0]
    info["P"] = P
    A = info["A"]
    if squeeze:
        return M[0], A[0], info
    return M, A, info


def _phi(r):
    """r ln r - r + 1 (tilt_law_gpu._phi, same ops)."""
    d = r - 1.0
    safe = torch.where(r > 0, r, torch.ones_like(r))
    direct = torch.where(r > 0, r * torch.log(safe) - d, torch.ones_like(r))
    d2 = d * d
    series = d2 * (0.5 - d / 6.0 + d2 / 12.0 - d2 * d / 20.0)
    return torch.where(d.abs() < 1e-3, series, direct)


def kl_rows(M, ref):
    """KL(M || ref) per row (tilt_law_gpu.kl_rows, same ops)."""
    pos = ref > 0
    r = torch.where(pos, M / torch.where(pos, ref, torch.ones_like(ref)), torch.ones_like(ref))
    val = torch.where(pos, ref * _phi(r), torch.zeros_like(ref)).sum(-1)
    off = ((M > 0) & ~pos).any(-1)
    return torch.where(off, torch.full_like(val, math.inf), val)


def fp_rows(M):
    """[B, FP_W] fingerprint of the rows of M: the torch path of verifiers_gpu.fp_rows (same ops; on CUDA the plan
    would call verifiers_gpu's fused _fp_a / _fp_b kernels)."""
    M = M.contiguous()
    B, V = M.shape
    ar = torch.arange(V, dtype=F64, device=M.device)
    w = []
    for cc in FP_C:
        t = ar * cc
        w.append(t - torch.floor(t))
    w = torch.stack(w)
    mom = M @ w.T
    mult = (2 * torch.arange(V, dtype=I64, device=M.device) + 1) * FP_MULT
    h = (M.view(I64) * mult).sum(1)
    lo = (h & 0xFFFFFFFF).to(F64)
    hi = ((h >> 32) & 0xFFFFFFFF).to(F64)
    return torch.cat([mom, lo[:, None], hi[:, None]], 1)


def _norm_in(Pin, Qin):
    p = Pin.to(F64)
    q = Qin.to(F64)
    return p / p.sum(1, keepdim=True), q / q.sum(1, keepdim=True)


def layout_ss_target(fp=False, status=False):
    return [("q", "V"), ("R", 2)] + ([("err", 1)] if status else []) + ([("fp", FP_W)] if fp else [])


def plan_ss_target(Pin, Qin, s, fp=False, status=False, **kw):
    """flat [B, 3V (+1) (+FP_W)] = [q, R_1 = M, R_2, (err), (fp of M)]: SpecInfer's K = 1 plan layout
    (verifiers_gpu._rrs2, beta off) with target M (accept y with min(1, M(y)/q(y)), fallback R_2 = (M - q)_+ / sum, M
    if that mass is 0)."""
    p, q = _norm_in(Pin, Qin)
    M, A, info = clip_law_fast(p, q, s, **kw)
    Rn = torch.clamp(M - q, min=0.0)
    t = Rn.sum(1, keepdim=True)
    R2 = torch.where(t > 0, Rn / torch.where(t > 0, t, torch.ones_like(t)), M)
    info["A_out"] = A
    cols = [q, M, R2] + ([info["err"][:, None]] if status else []) + ([fp_rows(M)] if fp else [])
    return torch.cat(cols, 1), info
