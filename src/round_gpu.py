"""Batched verification of one static-tree round: tree.run_round(..., round_mode='batched').

tree.run_round drafts and runs the target pass exactly as in the sequential mode (tree._draft), then calls
verify_round, which replaces the per-node loop (plan_node -> decide, one host synchronisation per visited node plus
one for the terminal draw) by:

  1. planning every node that MAY be visited, one verifiers.plan_nodes call per level on all candidate rows [n_l, V]
     (CUDA: verifiers_gpu.plan_nodes, no host synchronisation inside the planning);
  2. on the device, from the plans and the drafted children: the acceptance probability of every child of every
     candidate node, min(1, R_j(y) / q(y)) (SpecInfer / SpecInterp) or baselines.batch_level (baselines), with the
     float64 operations of the scalar decide path in the same order; a child with q(y) <= 0 gets -1 (the walk raises
     the RuntimeError of decide when it reaches it); for a tree.TorchRNG also the fallback token of every candidate
     node and the bonus token of every candidate leaf (Randomness below).  On CUDA (Triton, SPECTREE_ROUND_TRITON=1,
     default) one launch per level (_rk_tab) plus, per segment, the blocked inverse-CDF pipeline _TokCtx; else the
     same table with torch ops and torch.cumsum per row;
  3. ONE device-to-host copy of [acceptance table | fallback / bonus tokens | children | node-log scalars (only if
     node_logs)];
  4. the walk on the host: top-down from the root, one test per child in draw order (u < a, which is what
     TorchRNG.bernoulli(a) evaluates), first accepted child -> descend (flag 'a'), all rejected -> fallback token ('f'),
     accepted leaf -> bonus token ('b').
Result: the tokens, flags, acc_children and node logs of the sequential path for the same rng (same uniforms in the
same order).  node_logs=False computes and transfers no diagnostics.

CUDA graphs (SPECTREE_ROUND_GRAPHS=1, default on CUDA): steps 1-2 of a batched segment are ONE graph per
(verifier, tree, segment, V, dtypes, node_logs, predraw, triton, switches of verifiers_gpu): plan_nodes runs eagerly
inside the capture, so its kernels become part of this graph.  Per segment: 3 device copies into the static inputs,
one pinned upload of the uniforms, one replay, one transfer.  The first use of a key captures it (2 eager warm-up runs
+ capture; warmup() does this at engine start); LRU of MAX_GRAPHS keys (SPECTREE_ROUND_MAX_GRAPHS, default 32; the
paper's runs use 512), one shared memory pool.  A failed capture warns once and runs that key eagerly (same code,
same results).

Randomness.  The sequential path draws one uniform per tested child (bernoulli) and one for the terminal categorical,
in walk order, from TorchRNG's CPU generator g.  For a tree.TorchRNG ('predraw', default): state = g.get_state();
U = torch.rand(Umax) with Umax = sum K_l + 1 >= what the walk can use; the walk compares U[t] < a; afterwards
g.set_state(state); torch.rand(t_used), so g ends exactly where the sequential path leaves it.  The terminal
categorical of candidate node (l, i) takes the uniform at index t(l, i) + K_l (fallback) or t(d, i) (bonus), where
t(l, i) = sum over the path to the node of (accepted child index + 1): a FIXED index per candidate, so all candidate
tokens are drawn on the device before the walk, by inverse CDF exactly as TorchRNG.categorical.  On CPU tensors the
row cumsum is bitwise the 1-D cumsum of the sequential path; on CUDA the row cumsum associates differently, so a
terminal token can differ only if c[-1] u falls within rounding (~1e-16 relative) of a CDF step.  Any other rng
(tests/enum_rng.EnumRNG, or predraw=False): the walk calls rng.bernoulli(a) per tested child and rng.categorical(w) on
the terminal law, i.e. the same choice points in the same order as the sequential path.

Plans.  GPU plans (verifiers_gpu.GPUNodePlan with a flat row) are read through their flat rows (_row, _off, _sc,
_alias of GPUNodePlan, read-only).  The planners get diag=node_logs.  Plans without a row (CPU NodePlan) are read
through their public fields.  Batched plans agree with single-node plans to rounding, so a decision can differ from
the sequential path only if a uniform falls within that rounding of an acceptance probability.

Segments.  A round = consecutive segments of levels [l0, e), batched over the subtree of the segment's root node b0.
Each segment: one transfer.  The split policy (split=, SPECTREE_ROUND_SPLIT; seg_end) trades synchronisations for
speculative work: 'none' = one segment for the round; 'k1' (default) = also cut where the K = 1 suffix of the tree
starts ((2,2,1,1) plans 3 + 2 nodes in 2 syncs); 'levels' = one segment per level.

SpecInterp levels on CUDA ('tilt-mcsd', s > 0) are planned through the grouping / status transport of
k2fast/round_k2.py ('fast-mcsd' level descriptors, loaded by _rk()).  A VISITED candidate whose self-check status is
flagged is re-planned with plan_node ('tilt-mcsd-ref') and decided by the sequential decide() on the same uniforms.
SPECTREE_ROUND_MERGE ('0' default | '1'): one plan_nodes call per run of consecutive same-kind levels of a segment,
for every verifier; the speed benchmark of the paper sets it to 1 (kv/run_tilt_mcsd.py does too).

Public API
  verify_round(kind, s, Ks, P, qs, level_paths, stride, rng, node_logs, info, exact_mode=None, predraw=None,
               graphs=None, mutant=None, planner=None, split=None, triton=None, fp_record=None, merge=None)
                                                          -> (tokens, flags)
                                                          (fills info['acc_children'], info['nodes'], info['segments'])
  seg_end(Ks, l, host, split) -> e                        (the split policies)
  warmup(specs, V, device, dtype) -> dict                 (capture the graphs of (verifier, tree, node_logs) at start)
  level_plan_kind(kind, s, K) -> (kind, s)                (planning kind of a batched level)
  diag_kwargs(planner=None, node_logs=False) -> dict      (the keywords the planners actually receive)
  STATS                                                   (captures, evictions, replays, eager segments, failures)
"""
# (no "from __future__ import annotations": Triton needs real tl.constexpr annotations)
import collections
import itertools
import os
import sys
import warnings

import torch

import verifiers as VF

try:
    import triton
    import triton.language as tl
    _HAVE_TRITON = True
except Exception:                                      # noqa: BLE001  (CPU-only installs: the torch path)
    triton = tl = None
    _HAVE_TRITON = False

F64 = torch.float64
USE_TRITON = os.environ.get("SPECTREE_ROUND_TRITON", "1") != "0"      # fused level kernel on CUDA (else torch ops)
TRI_BLK = int(os.environ.get("SPECTREE_ROUND_TRI_BLK", "1024"))
SPLIT = os.environ.get("SPECTREE_ROUND_SPLIT", "k1")                  # segmentation: 'none' | 'k1' | 'levels'
USE_GRAPHS = os.environ.get("SPECTREE_ROUND_GRAPHS", "1") != "0"
EXACT_MODE = os.environ.get("SPECTREE_EXACT_ROUND", "lazy")             # 'lazy' (default) | 'spec'
MAX_GRAPHS = int(os.environ.get("SPECTREE_ROUND_MAX_GRAPHS", "32"))
MERGE = os.environ.get("SPECTREE_ROUND_MERGE", "0")                     # one plan_nodes call per run of
#   consecutive same-kind levels of a segment, for EVERY verifier (fairness: the SpecInterp levels on CUDA are always
#   planned that way): '1' on, '0' off (default)
STATS = collections.Counter()
MUTANTS = (None, "fallback-M", "u-shift")   # tests only (negative controls): 'fallback-M' draws the fallback from M
#   (SpecInfer: p) instead of the residual (a biased law); 'u-shift' gives every predrawn terminal draw the NEXT uniform
#   of the stream (same law, different tokens than the sequential path for the same seed)


def _prod(xs):
    out = 1
    for x in xs:
        out *= x
    return out


_RK = []


def _rk():
    """k2fast/round_k2 (grouped SpecInterp level plans on CUDA), imported on first use."""
    if not _RK:
        m = sys.modules.get("round_k2")
        if m is None:
            import importlib.util  # noqa: PLC0415
            path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "k2fast", "round_k2.py")
            spec = importlib.util.spec_from_file_location("round_k2", path)
            m = importlib.util.module_from_spec(spec)
            sys.modules["round_k2"] = m
            spec.loader.exec_module(m)
        _RK.append(m)
    return _RK[0]


def _merge_on(merge):
    """MERGE resolved for one call (verify_round's merge keyword wins)."""
    if merge is not None:
        return bool(merge)
    if MERGE not in ("0", "1"):
        raise ValueError(f"SPECTREE_ROUND_MERGE must be '0' or '1', got {MERGE!r}")
    return MERGE == "1"


def _is_torch_rng(rng):
    import tree as TR  # noqa: PLC0415  (tree imports this module lazily)
    return type(rng) is TR.TorchRNG and isinstance(getattr(rng, "g", None), torch.Generator)


def level_plan_kind(kind, s, K):
    """(kind, s) to plan a level with plan_nodes (None would mark a host level; no kept verifier has one)."""
    return (kind, s)


# ================================================================================================ geometry
class Geo:
    """one segment: levels l0 .. e-1 of a tree with branching Ks (d = len(Ks) levels), batched over the subtree of one
    node b0 of level l0.  Relative candidate j of level l = global node b0 * nc[l - l0] + j.
      nc[r]   candidates at level l0 + r (r = 0 .. e - l0; nc[0] = 1)
      pidx    rows of P_sub.reshape(-1, V) (P_sub = the subtree's leaves P[b0 S0 : (b0 + 1) S0], S0 = stride[l0]) for
              every candidate (p at its first leaf), level by level (po = offsets), then the bonus rows (pb) if e = d
      qo      offsets of every level's q rows in the concatenated Q block
      sk[r]   rows of the [nc[e - l0], e - l0] path block below one candidate of level l0 + r; the children of level
              l0 + r are column r at rows ::sk[r + 1]
      ufb[r]  uniform index of each candidate's fallback draw (t + K), ubo of each leaf's bonus draw (t)"""

    def __init__(self, Ks, l0, e):
        self.Ks, self.l0, self.e, self.d = tuple(Ks), int(l0), int(e), len(Ks)
        d = self.d
        self.key = (self.Ks, self.l0, self.e)
        self.lv = list(range(l0, e))
        self.ks = [self.Ks[l] for l in self.lv]
        self.nc = [_prod(self.Ks[l0:l]) for l in range(l0, e + 1)]
        self.stride = [_prod(self.Ks[l:]) for l in range(d + 1)]
        self.bonus = e == d
        idx, self.po = [], []
        for r, l in enumerate(self.lv):
            self.po.append(len(idx))
            idx += [(j * self.stride[l]) * (d + 1) + l for j in range(self.nc[r])]
        self.pb = len(idx)
        if self.bonus:
            idx += [j * (d + 1) + d for j in range(self.nc[-1])]
        self.pidx = idx
        self.qo = list(itertools.accumulate([0] + self.nc[:-1]))[:len(self.lv)]
        self.nq = sum(self.nc[:-1])
        self.sk = [_prod(self.ks[r:]) for r in range(len(self.ks) + 1)]
        t = [[0]]
        for r, K in enumerate(self.ks):
            t.append([t[r][j] + c + 1 for j in range(self.nc[r]) for c in range(K)])
        self.ufb = [[t[r][j] + K for j in range(self.nc[r])] for r, K in enumerate(self.ks)]
        self.ubo = t[-1] if self.bonus else []
        self.umax = sum(self.ks) + 1
        self.nterm = sum(self.nc[:-1]) + (self.nc[-1] if self.bonus else 0)       # terminal draws (rows)


_GEOS = {}
_CONSTS = {}


def _geo(Ks, l0, e):
    key = (tuple(Ks), l0, e)
    g = _GEOS.get(key)
    if g is None:
        g = _GEOS[key] = Geo(Ks, l0, e)
    return g


def _consts(geo, V, dev):
    """device index constants of a segment (created outside any capture)."""
    key = (geo.key, int(V), str(dev))
    c = _CONSTS.get(key)
    if c is None:
        def mk(v):
            return torch.tensor(v, dtype=torch.long, device=dev)
        c = dict(pidx=mk(geo.pidx), ufb=[mk(u) for u in geo.ufb], ubo=mk(geo.ubo) if geo.bonus else None,
                 uall=mk([u for g in geo.ufb for u in g] + list(geo.ubo)))
        _CONSTS[key] = c
    return c


# ================================================================================================ acceptance tables
def acc_rrs(Ry, qy):
    """min(1, R_j(y_j) / q(y_j)) elementwise (verifiers_gpu.decide / verifiers.decide); -1 where q(y) <= 0."""
    a = torch.clamp(Ry / qy, max=1.0)
    return torch.where(qy > 0, a, torch.full_like(a, -1.0))


if _HAVE_TRITON:
    @triton.jit
    def _rk_w(base, offs, m, oW):
        # the fallback-law block of one row: w = row[oW + offs]
        return tl.load(base + oW + offs, mask=m, other=0.0)

    # the row stride sx is not specialised (Triton's divisibility-by-16 specialisation of an
    # int argument changes the load layout and with it the association of tl.cumsum; sx = the plan's row width differs
    # between kinds and between diag on / off): the block scans depend only on V and the values
    @triton.jit(do_not_specialize=["sx"])
    def _rk_tab(X, sx, PTH, c0, sc, A_OUT, C_OUT, T, row0, NB, V, K, oM, oQ, oW,
                KP: tl.constexpr, TABLE: tl.constexpr, PRED: tl.constexpr, BLK: tl.constexpr):
        # grid (n, NB): candidate row r of a flat plan block X (row stride sx), block b of its fallback law.
        # TABLE (program b = 0): the acceptance of its K children (acc_rrs, the same float64 operations in the same
        # order: min(1, R_j(y_j) / q(y_j)) with R_j the j-th row of the residual chain at oM) and the children
        # themselves (C_OUT, float64).  PRED: the block total T[row0 + r, b] = the
        # last valid element of tl.cumsum(w_b).
        r = tl.program_id(0)
        b = tl.program_id(1)
        base = X + r.to(tl.int64) * sx
        if TABLE:
            if b == 0:
                j = tl.arange(0, KP)
                mk = j < K
                y = tl.load(PTH + c0 + (r * K + j).to(tl.int64) * sc, mask=mk, other=0)
                qy = tl.load(base + oQ + y, mask=mk, other=1.0)
                ry = tl.load(base + oM + j.to(tl.int64) * V + y, mask=mk, other=0.0)
                a = tl.minimum(ry / qy, 1.0)
                a = tl.where(qy > 0, a, -1.0)
                tl.store(A_OUT + r * K + j, a, mask=mk)
                tl.store(C_OUT + r * K + j, y.to(tl.float64), mask=mk)
        if PRED:
            offs = b * BLK + tl.arange(0, BLK)
            m = offs < V
            w = _rk_w(base, offs, m, oW)
            cl = tl.cumsum(w, 0)
            last = tl.minimum(b * BLK + BLK, V) - 1
            tl.store(T + (row0 + r) * NB + b, tl.sum(tl.where(offs == last, cl, 0.0), 0))

    @triton.jit
    def _rk_run(T, RUN, TT, U, UI, NB, NBP: tl.constexpr):
        # grid (n_rows,): run_b = exclusive prefix of the block totals (one tl.cumsum), the row total
        # c[V - 1] = run_last + T_last and the target t = c[V - 1] u with u = U[UI[row]]
        r = tl.program_id(0)
        j = tl.arange(0, NBP)
        mk = j < NB
        tsh = tl.load(T + r * NB + j - 1, mask=mk & (j >= 1), other=0.0)
        run = tl.cumsum(tsh, 0)
        tl.store(RUN + r * NB + j, run, mask=mk)
        tb = tl.load(T + r * NB + j, mask=mk, other=0.0)
        total = tl.sum(tl.where(j == NB - 1, run + tb, 0.0), 0)
        u = tl.load(U + tl.load(UI + r))
        tl.store(TT + r, total * u)

    @triton.jit(do_not_specialize=["sx"])
    def _rk_find(X, sx, row0, RUN, TT, IDX, NB, V, oW, BLK: tl.constexpr):
        # grid (n, NB): c = run_b + tl.cumsum(w_b) (the same block scan as _rk_tab); the first index of the block
        # with c > t and w > 0 (V if none)
        r = tl.program_id(0)
        b = tl.program_id(1)
        base = X + r.to(tl.int64) * sx
        offs = b * BLK + tl.arange(0, BLK)
        m = offs < V
        w = _rk_w(base, offs, m, oW)
        cl = tl.cumsum(w, 0)
        row = row0 + r
        c = tl.load(RUN + row * NB + b) + cl
        t = tl.load(TT + row)
        hit = (c > t) & (w > 0) & m
        tl.store(IDX + row * NB + b, tl.min(tl.where(hit, offs, V), 0))

    @triton.jit
    def _rk_tok(IDX, OUT, NB, V, NBP: tl.constexpr):
        # grid (n_rows,): token = the first hit over the blocks, clamped to V - 1 (TorchRNG's clamp)
        r = tl.program_id(0)
        j = tl.arange(0, NBP)
        v = tl.load(IDX + r * NB + j, mask=j < NB, other=V)
        tl.store(OUT + r, tl.minimum(tl.min(v, 0), V - 1).to(tl.float64))


class _TokCtx:
    """the blocked inverse-CDF pipeline of one segment (CUDA, Triton): every group (a level's candidate rows, or the
    bonus rows) registers its rows; _rk_tab writes the block totals, finish() runs _rk_run over all rows, _rk_find per
    group and _rk_tok, and returns the tokens [n_rows] (float64, group order).
    Semantics: inverse CDF on c = cumsum(w) with the association: block b of TRI_BLK entries scanned by tl.cumsum,
    blocks chained by an exclusive tl.cumsum of their totals; target c[V - 1] u; first index with c > t and w > 0,
    clamped to V - 1 -- TorchRNG.categorical up to the summation order (and the w > 0 guard, which only matters where
    a parallel scan is not monotone at the last ulp)."""

    def __init__(self, n_rows, V, dev, U, UI):
        self.NB = triton.cdiv(V, TRI_BLK)
        self.NBP = _np2(self.NB)
        self.V, self.n_rows, self.U, self.UI = V, n_rows, U, UI
        self.T = torch.empty(n_rows, self.NB, dtype=F64, device=dev)
        self.groups = []
        self.row = 0

    def add(self, X, sx, n, oW):
        r0 = self.row
        self.groups.append((X, sx, n, r0, oW))
        self.row += n
        return r0

    def rows_only(self, X, sx, n):
        """a group of plain law rows X [n, *] (stride sx; bonus rows, materialised fallback laws)."""
        r0 = self.add(X, sx, n, 0)
        _rk_tab[(n, self.NB)](X, sx, X, 0, 1, self.T, self.T, self.T, r0, self.NB, self.V, 1, 0, 0, 0,
                              KP=2, TABLE=False, PRED=True, BLK=TRI_BLK, num_warps=4, enable_fp_fusion=False)

    def finish(self):
        dev = self.T.device
        RUN = torch.empty_like(self.T)
        TT = torch.empty(self.n_rows, dtype=F64, device=dev)
        IDX = torch.empty(self.n_rows, self.NB, dtype=torch.int32, device=dev)
        out = torch.empty(self.n_rows, dtype=F64, device=dev)
        _rk_run[(self.n_rows,)](self.T, RUN, TT, self.U, self.UI, self.NB, NBP=self.NBP, num_warps=1,
                                enable_fp_fusion=False)
        for X, sx, n, r0, oW in self.groups:
            _rk_find[(n, self.NB)](X, sx, r0, RUN, TT, IDX, self.NB, self.V, oW, BLK=TRI_BLK, num_warps=4,
                                   enable_fp_fusion=False)
        _rk_tok[(self.n_rows,)](IDX, out, self.NB, self.V, NBP=self.NBP, num_warps=1)
        return out


def _flat_of(plans):
    """the [B, L] flat tensor whose rows are the plans' rows (no copy when they are the rows of one contiguous
    tensor, as plan_nodes returns them; else a stack).  Grouped plans (round_k2.plan_group, merged plan calls) carry
    their level's [n, L] block (_blk: a row range of the group's block when several levels were planned in one call)."""
    if plans[0].__dict__.get("_blk") is not None:
        blk = _blk_of(plans)
        if blk is not None:
            return blk
    rows = [pl.__dict__["_row"] for pl in plans]
    r0 = rows[0]
    B, L = len(rows), r0.numel()
    base = r0._base
    if (base is not None and base.dim() == 2 and tuple(base.shape) == (B, L) and base.is_contiguous()
            and all(r.data_ptr() == base.data_ptr() + b * L * base.element_size() for b, r in enumerate(rows))):
        return base
    return torch.stack(rows)


def _blk_of(plans):
    """ the level's [n, L] block _blk if the plans are exactly its rows in order, else None (merged plan
    calls: fast levels, MERGE)."""
    blk = plans[0].__dict__.get("_blk")
    if blk is None or blk.dim() != 2 or blk.shape[0] != len(plans):
        return None
    L, st, es = blk.shape[1], blk.stride(0), blk.element_size()
    for b, pl in enumerate(plans):
        d = pl.__dict__
        r = d.get("_row")
        if d.get("_blk") is not blk or r is None or r.numel() != L or r.data_ptr() != blk.data_ptr() + b * st * es:
            return None
    return blk


def _flat_plans(plans):
    """True if EVERY plan has a flat row (else the level is read through the plans' public fields: CPU NodePlan)."""
    for pl in plans:
        d = getattr(pl, "__dict__", None)
        if d is None or d.get("_row") is None:
            return False
    return True


def _cat_torch(W, U, UI):
    """inverse-CDF tokens of the rows of W [n, V] (float64 [n]): torch.cumsum of each row, the uniform U[UI[i]],
    searchsorted(c, c[-1] u, right=True) clamped to V - 1 (TorchRNG.categorical row by row; on the CPU bitwise the
    1-D cumsum of the sequential path)."""
    c = torch.cumsum(W.to(F64), 1)
    tgt = c[:, -1:] * U.index_select(0, UI)[:, None]
    return torch.searchsorted(c, tgt, right=True).clamp_(max=W.shape[1] - 1).reshape(-1).to(F64)


def _np2(n):
    return 1 << max(1, (int(n) - 1).bit_length())


def _cat_tri(W, U, UI):
    """_cat_torch by the blocked Triton pipeline (_TokCtx; CUDA)."""
    W = W.to(F64).contiguous()
    n, V = W.shape
    tok = _TokCtx(n, V, W.device, U, UI)
    tok.rows_only(W, V, n)
    return tok.finish()


def _level_dev(plans, K, V, Pth, c0, sc, pre, node_logs, mutant, U, UI, tri, tok=None):
    """one level of a segment: (table [n K], children [n K], tokens [n] or None, W [n, V] or None, node-log scalars
    [n, w] or None, log template or None), float64 on the device of the plans.  Pth: the segment's contiguous path
    block; child c of candidate i is Pth.view(-1)[c0 + (i K + c) sc].  pre: draw the fallback token of every candidate
    with the uniform U[UI[i]].  W (the fallback laws) is returned when the walk needs it (no pre) and on the field path.
    tri: the Triton kernels (flat GPU plans: table, children and the block totals of the fallback laws in one
    launch, _rk_tab; field plans: tokens only).  tok: the segment's _TokCtx (tri and pre): the level's rows join it and
    their tokens come from tok.finish() (tokens returned None); without tok a local one is finished here."""
    n = len(plans)
    pl0 = plans[0]
    spec = pl0.kind in ("specinfer", "wrong-deepest", "tilt-mcsd", "tilt-mcsd-ref")
    if not spec:
        raise ValueError(f"round_gpu: no batched acceptance table for plan kind {pl0.kind!r}")
    Y = Pth.reshape(-1)[c0::sc][:n * K].reshape(n, K)
    if _flat_plans(plans):
        d0 = pl0.__dict__
        flat = _flat_of(plans)
        off = d0["_off"]
        oq = off["q"][0]
        oM = off["R"][0]
        oW = oM + (0 if mutant == "fallback-M" else K * V)
        ktri = tri
        sc_spec = list(d0["_sc"]) if d0.get("_sc") else []
        scv = None
        if node_logs and sc_spec:
            cs = off[sc_spec[0][0]][0]
            scv = flat[:, cs:cs + sum(w for _, w in sc_spec)]
        tmpl = dict(sc=sc_spec, alias=dict(d0.get("_alias") or {}),
                    const={k: d0[k] for k in ("beta", "kl") if k in d0})
        W = None
        if not pre or not ktri:
            W = flat[:, oW:oW + V]
        if ktri:
            a = torch.empty(n * K, dtype=F64, device=flat.device)
            ch = torch.empty(n * K, dtype=F64, device=flat.device)
            own = pre and tok is None
            if own:
                tok = _TokCtx(n, V, flat.device, U, UI)
            r0 = tok.add(flat, flat.stride(0), n, oW) if pre else 0
            _rk_tab[(n, tok.NB if pre else 1)](flat, flat.stride(0), Pth, c0, sc, a, ch, tok.T if pre else a, r0,
                                               tok.NB if pre else 1, V, K, oM, oq, oW, KP=_np2(K), TABLE=True,
                                               PRED=pre, BLK=TRI_BLK, num_warps=4, enable_fp_fusion=False)
            return a, ch, (tok.finish() if own else None), W, scv, tmpl
        qy = flat.gather(1, Y + oq)
        rk = torch.arange(K, device=flat.device) * V
        a = acc_rrs(flat.gather(1, Y + rk + oM), qy)
        toks = None
        if pre:
            if tri and tok is not None:                # (a layout without the flag inside a Triton segment)
                tok.rows_only(W.to(F64).contiguous(), V, n)
            else:
                toks = _cat_tri(W, U, UI) if tri else _cat_torch(W, U, UI)
        return a.reshape(-1), Y.reshape(-1).to(F64), toks, (None if pre else W), scv, tmpl
    # plans read through their public fields (CPU NodePlan)
    q = torch.stack([pl.q for pl in plans])
    if q.is_cuda:
        raise RuntimeError("a GPU SpecInfer plan without a flat row")
    rows_a, rows_w = [], []
    for pl, ys in zip(plans, Y.tolist()):
        R, qb = pl.M, pl.q
        ar = []
        for y in ys:                                      # the chain of verifiers.decide, python floats
            qy = float(qb[y])
            ar.append(min(1.0, float(R[y]) / qy) if qy > 0 else -1.0)
            Rn = torch.clamp(R - qb, min=0.0)
            t = float(Rn.sum())
            if t > 0:
                R = Rn / t
        rows_a.append(ar)
        rows_w.append(pl.M if mutant == "fallback-M" else R)
    a, W = torch.tensor(rows_a, dtype=F64), torch.stack(rows_w)
    toks = None
    if pre:
        if tri and tok is not None:
            tok.rows_only(W.to(F64).contiguous(), V, n)
        else:
            toks = _cat_tri(W, U, UI) if tri else _cat_torch(W, U, UI)
    return a.reshape(-1).to(F64), Y.reshape(-1).to(F64), toks, W, None, None


def _has_bl(levels):
    """ True if a level of the segment is a baseline (baselines.py): such segments use fn, never groups."""
    return any(lv is not None and lv[0] in VF.BL.KINDS for lv in levels)


def _level_bl(lv, K, V, Pn, Qn, Pth, c0, sc, pre, node_logs, U, UI, tri, tok):
    """ one baseline level (baselines.batch_level): the outputs of _level_dev plus the plans for the node
    logs (node_logs only: per-node baselines.plan_node, which synchronises; verify_round runs such rounds eagerly).
    The fallback tokens go through the same token code as SpecInfer's levels (tok / _cat_tri / _cat_torch)."""
    n = Pn.shape[0]
    Y = Pth.reshape(-1)[c0::sc][:n * K].reshape(n, K)
    a, W = VF.BL.batch_level(lv[0], lv[1], Pn, Qn, Y, K)
    toks = None
    if pre:
        if tri and tok is not None:
            tok.rows_only(W.contiguous(), V, n)
        else:
            toks = _cat_tri(W, U, UI) if tri else _cat_torch(W, U, UI)
    plans = [VF.BL.plan_node(lv[0], lv[1], Pn[i], Qn[i], K) for i in range(n)] if node_logs else None
    return a.reshape(-1), Y.reshape(-1).to(F64), toks, (None if pre else W), None, None, plans


_DIAG_OK = {}


def _diag_kw(fn, node_logs):
    """{'diag': node_logs} if the planner accepts a 'diag' keyword (verifiers / verifiers_gpu: diag=False computes
    only what sampling needs, the same decisions bitwise per its tests), else {} (a test planner without it)."""
    ok = _DIAG_OK.get(fn)
    if ok is None:
        try:
            import inspect  # noqa: PLC0415
            ok = "diag" in inspect.signature(fn).parameters
        except (TypeError, ValueError):
            ok = False
        _DIAG_OK[fn] = ok
    return {"diag": bool(node_logs)} if ok else {}


def diag_kwargs(planner=None, node_logs=False):
    """the keywords verify_round passes to its planners for this node_logs setting (benches / tests record it, so that
    a silently inactive diag cannot recur): dict(plan_nodes={...}, plan_node={...})."""
    pn, p1 = _planners(planner)
    return dict(plan_nodes=_diag_kw(pn, node_logs), plan_node=_diag_kw(p1, node_logs))


def _planners(planner):
    """(plan_nodes, plan_node): verifiers' dispatch (default), or 'gpu-code' = verifiers_gpu's also on CPU tensors
    (tests: the flat-row path without a GPU)."""
    if planner is None:
        return VF.plan_nodes, VF.plan_node
    if planner == "gpu-code":
        import verifiers_gpu as VG  # noqa: PLC0415
        return VG.plan_nodes, VG.plan_node
    if isinstance(planner, tuple) and len(planner) == 2 and all(callable(f) for f in planner):
        return planner                                   # tests: (plan_nodes, plan_node) with the same signatures
    raise ValueError(f"unknown planner {planner!r}")


def _tri_ok(X, use=None):
    return (USE_TRITON if use is None else bool(use)) and _HAVE_TRITON and X.is_cuda


def _groups(geo, levels, given, fast, merge):
    """ {r: (r0, r1, lv, tag)}: maximal runs [r0, r1) of consecutive levels of the segment planned here
    with the same planning kind -- tag 'fast': a round_k2 fast descriptor (always grouped); tag 'gen': an ordinary
    (kind, s) of plan_nodes at the same K, only with merge (MERGE) and only runs of >= 2 levels.  The candidate rows of
    consecutive levels are contiguous in Pst / Qst (po, qo), so ONE plan call plans the whole run."""
    RK = _rk() if fast is not None else None
    out, r = {}, 0
    nl = len(geo.ks)
    while r < nl:
        lv = levels[r]
        free = given is None or given[r] is None
        tag = None
        if free and RK is not None and RK.is_fast(lv):
            tag = "fast"
        elif free and merge and lv is not None:
            tag = "gen"
        if tag is None:
            r += 1
            continue
        r1 = r + 1
        while r1 < nl and levels[r1] == lv and geo.ks[r1] == geo.ks[r] and (given is None or given[r1] is None):
            r1 += 1
        if tag == "fast" or r1 - r >= 2:
            for m in range(r, r1):
                out[m] = (r, r1, lv, tag)
        r = r1
    return out


def _group_level(grp, r, geo, Pst, Qst, K, node_logs, fast, memo, plan_nodes):
    """(plans, status [n] or None) of level r of a group: the group's ONE plan call (at its first level), then the
    level's rows; every plan with a flat row gets the level's block as _blk (so _flat_of needs no copy)."""
    r0, r1, lv, tag = grp
    if r0 not in memo:
        a, b = geo.po[r0], geo.po[r1 - 1] + geo.nc[r1 - 1]
        qa, qb = geo.qo[r0], geo.qo[r1 - 1] + geo.nc[r1 - 1]
        if tag == "fast":
            memo[r0] = _rk().plan_group(lv, fast["kind"], Pst[a:b], Qst[qa:qb], K, node_logs, fast["fp"])
        else:
            pk, ps = lv
            pls = plan_nodes(pk, ps, Pst[a:b], Qst[qa:qb], K, need_beta=node_logs, **_diag_kw(plan_nodes, node_logs))
            d0 = getattr(pls[0], "__dict__", None)
            row0 = d0.get("_row") if d0 is not None else None
            base = row0._base if row0 is not None else None
            block = d0.get("_blk") if d0 is not None else None
            flat = block if block is not None else (base if (base is not None and base.dim() == 2 and base.shape[0] == len(pls)) else None)
            memo[r0] = (pls, None, flat)
    plans_all, st_all, flat = memo[r0]
    o = geo.po[r] - geo.po[r0]
    n = geo.nc[r]
    plans = plans_all[o:o + n]
    if flat is not None:
        blk = flat[o:o + n]
        for pl in plans:
            d = getattr(pl, "__dict__", None)
            if d is not None and d.get("_row") is not None:
                d["_blk"] = blk
    return plans, (None if st_all is None else st_all[o:o + n])


def _segment_fn(geo, levels, V, node_logs, predraw, consts, given, mutant, plan_nodes=VF.plan_nodes, triton_=None,
                fast=None, merge=False):
    """fn(Pst, Qst, Pth, U) -> (result [R] float64, W list, layout): steps 1-2 for one segment (graph-capturable when
    every level is planned here on CUDA).  given[r]: plans of level r computed outside (host levels), else None.
    result = [tables of every level | tokens (fallback per level, then bonus; predraw) | children of every level |
    node-log scalars (node_logs) | self-check status of every fast level (fast,; absent otherwise)].
    fast: None (no fast level) or verify_round's dict (kind, fp, record); merge: MERGE (one plan_nodes call per run of
    consecutive same-kind levels).  Without fast levels and merge the original code runs (fn below, unchanged)."""
    groups = _groups(geo, levels, given, fast, merge) if (fast is not None or merge) and not _has_bl(levels) else {}

    def fn(Pst, Qst, Pth, U=None):
        if groups:
            return _fn_grp(Pst, Qst, Pth, U)
        tri = _tri_ok(Pst, triton_)
        w = geo.e - geo.l0
        us = list(consts["ufb"]) + ([consts["ubo"]] if geo.bonus else [])
        uall = consts["uall"]
        if predraw and mutant == "u-shift":
            us = [(ui + 1) % geo.umax for ui in us]
            uall = (uall + 1) % geo.umax
        tok = _TokCtx(geo.nterm, V, Pst.device, U, uall) if predraw and tri else None
        tabs, toks, chs, scs, Ws, lay = [], [], [], [], [], []
        for r, K in enumerate(geo.ks):
            n = geo.nc[r]
            plans = given[r] if given is not None and given[r] is not None else None
            if plans is None and levels[r] is not None and levels[r][0] in VF.BL.KINDS:     # baselines
                a, ch, tk, W, sc, tmpl, plans = _level_bl(levels[r], K, V, Pst[geo.po[r]:geo.po[r] + n],
                                                          Qst[geo.qo[r]:geo.qo[r] + n], Pth, r, geo.sk[r + 1] * w,
                                                          predraw, node_logs, U, us[r] if predraw else None, tri, tok)
            else:
                if plans is None:
                    pk, ps = levels[r]
                    plans = plan_nodes(pk, ps, Pst[geo.po[r]:geo.po[r] + n], Qst[geo.qo[r]:geo.qo[r] + n], K,
                                       need_beta=node_logs, **_diag_kw(plan_nodes, node_logs))
                a, ch, tk, W, sc, tmpl = _level_dev(plans, K, V, Pth, r, geo.sk[r + 1] * w, predraw, node_logs,
                                                    mutant, U, us[r] if predraw else None, tri, tok)
            tabs.append(a)
            chs.append(ch)
            Ws.append(W)
            if tk is not None:
                toks.append(tk)
            if sc is not None:
                scs.append(sc.reshape(-1))
            lay.append(dict(n=n, K=K, tmpl=tmpl, nsc=0 if sc is None else int(sc.shape[1]),
                            plans=None if tmpl is not None else plans))
        if geo.bonus:
            Wb = Pst[geo.pb:geo.pb + geo.nc[-1]]
            Ws.append(Wb)
            if predraw:
                if tok is not None:
                    tok.rows_only(Wb.to(F64).contiguous(), V, geo.nc[-1])
                else:
                    toks.append(_cat_torch(Wb, U, us[-1]))
        if tok is not None:
            toks = [tok.finish()]
        return torch.cat(tabs + toks + chs + scs), Ws, lay

    def _fn_grp(Pst, Qst, Pth, U=None):
        # the code of fn above with the grouped levels planned by one call per group (round_k2 for fast levels,
        # plan_nodes for merged ones) and the fast levels' status vectors appended to the result
        tri = _tri_ok(Pst, triton_)
        w = geo.e - geo.l0
        us = list(consts["ufb"]) + ([consts["ubo"]] if geo.bonus else [])
        uall = consts["uall"]
        if predraw and mutant == "u-shift":
            us = [(ui + 1) % geo.umax for ui in us]
            uall = (uall + 1) % geo.umax
        tok = _TokCtx(geo.nterm, V, Pst.device, U, uall) if predraw and tri else None
        tabs, toks, chs, scs, sts, Ws, lay = [], [], [], [], [], [], []
        memo = {}
        for r, K in enumerate(geo.ks):
            n = geo.nc[r]
            plans = given[r] if given is not None and given[r] is not None else None
            st = None
            if plans is None and r in groups:
                plans, st = _group_level(groups[r], r, geo, Pst, Qst, K, node_logs, fast, memo, plan_nodes)
            elif plans is None:
                pk, ps = levels[r]
                plans = plan_nodes(pk, ps, Pst[geo.po[r]:geo.po[r] + n], Qst[geo.qo[r]:geo.qo[r] + n], K,
                                   need_beta=node_logs, **_diag_kw(plan_nodes, node_logs))
            a, ch, tk, W, sc, tmpl = _level_dev(plans, K, V, Pth, r, geo.sk[r + 1] * w, predraw, node_logs, mutant,
                                                U, us[r] if predraw else None, tri, tok)
            tabs.append(a)
            chs.append(ch)
            Ws.append(W)
            if tk is not None:
                toks.append(tk)
            if sc is not None:
                scs.append(sc.reshape(-1))
            L = dict(n=n, K=K, tmpl=tmpl, nsc=0 if sc is None else int(sc.shape[1]),
                     plans=None if tmpl is not None else plans)
            if st is not None:
                sts.append(st.to(F64))
                L["nst"] = n
                if fast.get("record"):
                    L["fplans"] = plans
            lay.append(L)
        if geo.bonus:
            Wb = Pst[geo.pb:geo.pb + geo.nc[-1]]
            Ws.append(Wb)
            if predraw:
                if tok is not None:
                    tok.rows_only(Wb.to(F64).contiguous(), V, geo.nc[-1])
                else:
                    toks.append(_cat_torch(Wb, U, us[-1]))
        if tok is not None:
            toks = [tok.finish()]
        return torch.cat(tabs + toks + chs + scs + sts), Ws, lay
    return fn


# ================================================================================================ graphs
class _Graphs:
    """one CUDA graph per segment key (LRU, shared pool; see the module docstring)."""

    def __init__(self):
        self.g = collections.OrderedDict()
        self.bad = set()
        self.pool = None

    def clear(self):
        self.g.clear()
        self.pool = None

    def capture(self, key, fn, ins):
        while len(self.g) >= MAX_GRAPHS:
            self.g.popitem(last=False)
            STATS["evictions"] += 1
        if not self.g:
            # no live graph references the shared pool any more
            # (MAX_GRAPHS = 1, or every entry evicted): capturing into it again can trip PyTorch's 'use_count > 0'
            # assert, after which the key would run eagerly for good -- start a fresh pool
            self.pool = None
        dev = ins[0].device
        static = [torch.empty(x.shape, dtype=x.dtype, device=dev) for x in ins]
        for d_, x in zip(static, ins):
            d_.copy_(x)
        cur = torch.cuda.current_stream(dev)
        side = torch.cuda.Stream(device=dev)
        side.wait_stream(cur)
        with torch.cuda.stream(side):
            for _ in range(2):                      # warm-up: Triton compiles, verifiers_gpu constants and graphs
                fn(*static)
        cur.wait_stream(side)
        if self.pool is None:
            self.pool = torch.cuda.graph_pool_handle()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self.pool, capture_error_mode="thread_local"):
            out = fn(*static)
        STATS["captures"] += 1
        ent = (static, g, out)
        self.g[key] = ent
        return ent


GRAPHS = _Graphs()
_UBUF = {}


def _ubuf(n, dev):
    """a persistent (pinned on CUDA) host buffer for the uniforms of a segment; reused only after the transfer of the
    segment that used it (which waits for its upload)."""
    key = (n, str(dev))
    b = _UBUF.get(key)
    if b is None:
        b = _UBUF[key] = torch.empty(n, dtype=F64, pin_memory=dev.type == "cuda")
    return b


def _vg_switches():
    """the verifiers_gpu switches that change what plan_nodes computes (part of the graph key): verifiers_gpu.switches()
    -- the tuple of its own core cache key (USE_FUSED, FUSED_NORM, USE_FP, triton, tilt_mcsd's switches) -- plus
    verifiers' GPU dispatch."""
    import verifiers_gpu as VG  # noqa: PLC0415  (CUDA only)
    return tuple(VG.switches()) + (VF._GPU_IMPL,)


# ================================================================================================ one segment
def _run_segment(geo, b0, levels, P, qs, level_paths, rng, node_logs, predraw, given, use_graphs, mutant, info,
                 plan_nodes=VF.plan_nodes, triton_=None, fast=None, merge=False):
    """steps 1-3 for one segment and the walk; returns (terminated, j_end, toks, flags, visits) with visits =
    [(r, j, k)] and the parsed layout / values for the node logs.  fast: None, or verify_round's dict
    for rounds with fast levels (kind, fp, record, fixer; the walk re-decides a visited flagged node with
    fast['fixer'] and leaves the parsed status values in fast['last_sts'])."""
    V = P.shape[-1]
    dev = P.device
    c = _consts(geo, V, dev)
    lv = [levels[l] for l in geo.lv]
    fn = _segment_fn(geo, lv, V, node_logs, predraw, c, given, mutant, plan_nodes, triton_,
                     fast if fast is not None and any(_rk().is_fast(x) for x in lv) else None, merge)
    if predraw:
        g = rng.g
        state = g.get_state()
        Ub = _ubuf(geo.umax, dev)
        torch.rand(geo.umax, dtype=F64, generator=g, out=Ub)
    S0 = geo.stride[geo.l0]
    ne = geo.nc[-1]
    Psub = P[b0 * S0:(b0 + 1) * S0].reshape(-1, V)
    qparts = [qs[l][b0 * n:(b0 + 1) * n] for l, n in zip(geo.lv, geo.nc)]
    pth = level_paths[geo.e][b0 * ne:(b0 + 1) * ne, geo.l0:geo.e]
    out = None
    key = None
    if use_graphs and given is None and P.is_cuda:
        key = (geo.key, V, str(dev), P.dtype, qs[geo.l0].dtype, tuple(lv), bool(node_logs), bool(predraw), mutant,
               plan_nodes, _tri_ok(P, triton_), TRI_BLK, _vg_switches())
        if fast is not None and any(_rk().is_fast(x) for x in lv):
            key = key + (_rk().switches(), bool(fast["fp"]))      # fast levels: their switches too
        if merge:
            key = key + ("merge",)
        ent = GRAPHS.g.get(key) if key not in GRAPHS.bad else None
        if ent is not None:
            GRAPHS.g.move_to_end(key)
            static, gr, out = ent
            torch.index_select(Psub, 0, c["pidx"], out=static[0])
            torch.cat(qparts, 0, out=static[1])
            static[2].copy_(pth)
            if predraw:
                static[3].copy_(Ub, non_blocking=True)
            gr.replay()
            STATS["replays"] += 1
        elif key not in GRAPHS.bad:
            ins = [Psub.index_select(0, c["pidx"]), torch.cat(qparts, 0), pth.contiguous()]
            if predraw:
                ins.append(Ub.to(dev, non_blocking=True))
            try:
                static, gr, out = GRAPHS.capture(key, fn, ins)
                gr.replay()
                STATS["replays"] += 1
            except Exception as e:                    # noqa: BLE001
                warnings.warn(f"round_gpu: CUDA graph capture failed for {key[:3]}: {e!r}; running eagerly")
                GRAPHS.bad.add(key)
                STATS["capture_failures"] += 1
                torch.cuda.synchronize(dev)
                out = None
    if out is None:
        ins = [Psub.index_select(0, c["pidx"]), torch.cat(qparts, 0), pth.contiguous()]
        if predraw:
            ins.append(Ub.to(dev, non_blocking=True) if dev.type == "cuda" else Ub.clone())
        out = fn(*ins)
        STATS["eager"] += 1
    res, Ws, lay = out
    vals = res.tolist()                                   # THE transfer of this segment
    STATS["segments"] += 1
    info["segments"] = info.get("segments", 0) + 1
    # ---- parse
    pos = 0
    tabs, ftok, chs, scs = [], [], [], []
    for L in lay:
        m = L["n"] * L["K"]
        tabs.append(vals[pos:pos + m])
        pos += m
    btok = None
    if predraw:
        for L in lay:
            ftok.append(vals[pos:pos + L["n"]])
            pos += L["n"]
        if geo.bonus:
            btok = vals[pos:pos + ne]
            pos += ne
    for L in lay:
        m = L["n"] * L["K"]
        chs.append(vals[pos:pos + m])
        pos += m
    for L in lay:
        if L["nsc"]:
            m = L["n"] * L["nsc"]
            scs.append(vals[pos:pos + m])
            pos += m
        else:
            scs.append(None)
    sts, fixer = None, None
    if fast is not None:                                  # the fast levels' status values
        sts = []
        for L in lay:
            if L.get("nst"):
                sts.append(vals[pos:pos + L["n"]])
                pos += L["n"]
            else:
                sts.append(None)
        fast["last_sts"] = sts
        fixer = fast.get("fixer")
        if "fast" in info:
            for L, sv in zip(lay, sts):
                if sv is not None:
                    STATS["fast_flagged"] += _rk().count(info["fast"], L["n"], sv)
                    STATS["fast_planned"] += L["n"]
    # ---- walk
    U = Ub.tolist() if predraw else None
    t = 0
    j = 0
    toks, flags, visits = [], [], []
    terminated = False
    for r, K in enumerate(geo.ks):
        tab, ch = tabs[r], chs[r]
        k = -1
        if fixer is not None and sts[r] is not None and sts[r][j] > 0:
            # a VISITED flagged fast node: re-planned with the reference path and decided by the
            # sequential decide() on the same uniforms (U from index t, or the rng itself); the levels below keep
            # their tables (they do not depend on this node's plan)
            ys = [int(v) for v in ch[j * K:(j + 1) * K]]
            k, ftk, t = fixer(geo, b0, r, j, ys, U, t)
            visits.append((r, j, k))
            if k < 0:
                toks.append(ftk)
                flags.append("f")
                terminated = True
                break
            toks.append(ys[k])
            flags.append("a")
            j = j * K + k
            continue
        for cc in range(K):
            a = tab[j * K + cc]
            if a < 0:
                raise RuntimeError(f"child {int(ch[j * K + cc])} has q = 0")
            if predraw:
                hit = U[t] < a
                t += 1
            else:
                hit = rng.bernoulli(a)
            if hit:
                k = cc
                break
        visits.append((r, j, k))
        if k < 0:
            if predraw:
                tok = int(ftok[r][j])
                t += 1
            else:
                tok = rng.categorical(Ws[r][j])
            toks.append(tok)
            flags.append("f")
            terminated = True
            break
        toks.append(int(ch[j * K + k]))
        flags.append("a")
        j = j * K + k
    if not terminated and geo.bonus:
        if predraw:
            tok = int(btok[j])
            t += 1
        else:
            tok = rng.categorical(Ws[-1][j])
        toks.append(tok)
        flags.append("b")
        terminated = True
    if predraw:
        g.set_state(state)
        if t:
            torch.rand(t, dtype=F64, generator=g)
    return terminated, j, toks, flags, visits, lay, scs


def _log_flat(tmpl, vals):
    """(beta, kl) of a GPUNodePlan from its transferred scalar block (GPUNodePlan._fill semantics)."""
    d = dict(tmpl["const"])
    c = 0
    for name, w in tmpl["sc"]:
        v = vals[c:c + w]
        c += w
        d[name] = v[0] if w == 1 else v
    for a, b in tmpl["alias"].items():
        d[a] = d[b]
    return d.get("beta"), d.get("kl")


def _log_plan(l, K, pl, k):
    return dict(l=l, K=K, beta=pl.beta, kl=pl.kl, acc=k)


# ================================================================================================ the round
def seg_end(Ks, l, host, split):
    """end e of the batched segment that starts at level l (host[m]: level m is a host level).  'none': up to the
    next host level; 'k1': also cut where the K = 1 suffix of the tree starts (its levels then form a chain segment
    over the reached node only, instead of every candidate of the K >= 2 levels above); 'levels': one level."""
    d = len(Ks)
    if split not in ("none", "k1", "levels"):
        raise ValueError(f"split must be 'none', 'k1' or 'levels', got {split!r}")
    e = l + 1
    if split == "levels":
        return e
    while e < d and not host[e]:
        e += 1
    if split == "k1":
        m = d
        while m > 0 and Ks[m - 1] == 1:
            m -= 1
        if l < m < e:
            e = m
    return e


def verify_round(kind, s, Ks, P, qs, level_paths, stride, rng, node_logs, info, exact_mode=None, predraw=None,
                 graphs=None, mutant=None, planner=None, split=None, triton=None, fp_record=None, merge=None):
    """batched verification of one round (tree.run_round, round_mode='batched').  P [n_leaves, d + 1, V], qs[l]
    [n_l, V], level_paths[l] [n_l, l], stride as tree._draft returns them.  Appends to info['acc_children'] and
    info['nodes'] (node_logs) like the sequential path; info['segments'] = number of transfers' segments.
    exact_mode: 'lazy' | 'spec' (default EXACT_MODE); predraw: None (= rng is a tree.TorchRNG) | bool; graphs: None
    (= USE_GRAPHS) | bool; mutant: tests only (MUTANTS); planner: None | 'gpu-code' | (plan_nodes, plan_node)
    (tests, _planners); split: None (= SPLIT) | 'none' | 'k1' | 'levels' (seg_end; 'spec' always one segment);
    triton: None (= USE_TRITON) | bool (the fused level kernel on CUDA; False = the torch ops, same table bitwise);
    fp_record: True = eager, and info['fp_records'] gets one record per visited fast node (SpecInterp levels on
    CUDA, k2fast/round_k2.py).  With fast levels, info['fast'] holds the round's counters (planned, flagged, visited, visited_flagged, fallbacks, status_max).  merge: None (= MERGE) |
    bool: one plan_nodes call per run of consecutive same-kind levels of a segment (every verifier; info['merge']).
    Returns (tokens, flags)."""
    if mutant not in MUTANTS:
        raise ValueError(f"unknown mutant {mutant!r}")
    d = len(Ks)
    exact_mode = exact_mode or EXACT_MODE
    if exact_mode not in ("lazy", "spec"):
        raise ValueError(f"exact_mode must be 'lazy' or 'spec', got {exact_mode!r}")
    is_trng = _is_torch_rng(rng)
    pre = is_trng if predraw is None else bool(predraw)
    if pre and not is_trng:
        raise ValueError("predraw needs a tree.TorchRNG (its generator is read ahead and rewound)")
    use_graphs = (USE_GRAPHS if graphs is None else bool(graphs)) and P.is_cuda
    if node_logs and kind in VF.BL.KINDS:
        use_graphs = False                         # baseline node logs plan per node (host syncs)
    pnodes, pnode = _planners(planner)
    levels = [level_plan_kind(kind, s, K) for K in Ks]
    fcfg = None
    if kind == "tilt-mcsd" and s > 0 and P.is_cuda:
        # SpecInterp levels on CUDA: grouped plans with a self-check status per candidate (round_k2.plan_group's
        # 'fast-mcsd' descriptor: SpecInterp law + RRS).
        fcfg = dict(tilt=True)
    mrg = _merge_on(merge)
    if mrg:
        info["merge"] = True
    fast, fixed = None, {}
    if fcfg is not None:                           # SpecInterp levels on CUDA (k2fast/round_k2.py)
        RK = _rk()
        levels = [RK.level_desc(kind, s, K, node_logs, fcfg) or lv for K, lv in zip(Ks, levels)]
        if any(RK.is_fast(lv) for lv in levels):
            rec = bool(fp_record)
            if rec:
                use_graphs = False                 # recording reads the plans' rows after the walk: eager segments
                info.setdefault("fp_records", [])
            info["fast"] = RK.new_round_info()
            info["fast"]["levels"] = [lv[0] if RK.is_fast(lv) else None for lv in levels]

            def fixer(geo_, b0_, r_, j_, ys, U_, t_):
                lg_ = geo_.l0 + r_
                node_ = b0_ * geo_.nc[r_] + j_
                fallback_kind = "tilt-mcsd-ref" if kind == "tilt-mcsd" else kind
                pl_ = pnode(fallback_kind, s, P[node_ * stride[lg_], lg_], qs[lg_][node_], Ks[lg_], **_diag_kw(pnode, node_logs))
                fixed[(lg_, node_)] = pl_
                info["fast"]["fallbacks"] += 1
                STATS["fast_fallbacks"] += 1
                if U_ is not None:
                    rr = RK.ReplayRNG(U_, t_)
                    k_, tok_ = VF.decide(pl_, ys, rr)
                    return k_, tok_, rr.t
                k_, tok_ = VF.decide(pl_, ys, rng)
                return k_, tok_, t_
            fast = dict(kind=kind, fp=RK.use_fp(P.device, rec), record=rec, fixer=fixer)
    host = [lv is None for lv in levels]
    toks, flags = [], []
    visited = []                                   # (l, global node, k, log source)
    segs = []
    if exact_mode == "spec" and any(host):
        given = [pnodes(kind, s, P[::stride[l], l], qs[l], Ks[l], **_diag_kw(pnodes, node_logs)) if host[l] else None
                 for l in range(d)]
        segs.append((0, d, given))
    l, b0 = 0, 0
    while l < d:
        if segs:
            l0, e, given = segs.pop()
        elif host[l]:
            l0, e = l, l + 1
            given = [[pnode(kind, s, P[b0 * stride[l], l], qs[l][b0], Ks[l], **_diag_kw(pnode, node_logs))]]
        else:
            l0, e = l, seg_end(Ks, l, host, split or SPLIT)
            given = None
        geo = _geo(Ks, l0, e)
        term, j, tk, fl, visits, lay, scs = _run_segment(geo, b0, levels, P, qs, level_paths, rng, node_logs, pre,
                                                          given, use_graphs, mutant, info, pnodes, triton, fast, mrg)
        toks += tk
        flags += fl
        for r, jj, k in visits:
            lg = l0 + r
            node = b0 * geo.nc[r] + jj
            if k >= 0:
                info["acc_children"].append(k)
            if fast is not None and lay[r].get("nst"):
                stv = fast["last_sts"][r][jj]
                info["fast"]["visited"] += 1
                STATS["fast_visited"] += 1
                if stv > 0:
                    info["fast"]["visited_flagged"] += 1
                if fast["record"]:
                    K_ = Ks[lg]
                    ch_ = level_paths[lg + 1][node * K_:(node + 1) * K_, lg].tolist()
                    info["fp_records"].append(RK.make_record(kind, s, K_, P[node * stride[lg], lg], qs[lg][node], ch_,
                                                             lay[r]["fplans"][jj], stv, (lg, node) in fixed))
            if node_logs:
                L = lay[r]
                if (lg, node) in fixed:
                    src = ("plan", fixed[(lg, node)])     # a flagged fast node: the reference plan
                elif L["plans"] is not None:
                    src = ("plan", L["plans"][jj])
                else:
                    nsc = L["nsc"]
                    src = ("flat", _log_flat(L["tmpl"], scs[r][jj * nsc:(jj + 1) * nsc]) if nsc else
                           _log_flat(L["tmpl"], []))
                visited.append((lg, node, k, src))
        if term:
            break
        b0 = b0 * geo.nc[-1] + j
        l = e
    if node_logs:
        for lg, node, k, (how, v) in visited:
            K = Ks[lg]
            if how == "plan":
                info["nodes"].append(_log_plan(lg, K, v, k))
            else:
                beta, kl = v
                info["nodes"].append(dict(l=lg, K=K, beta=beta, kl=kl, acc=k))
    info["round_mode"] = "batched"
    return toks, flags


# ================================================================================================ warm-up
def warmup(specs, V, device="cuda", dtype=F64, node_logs=False, seed=20261106, splits=None, opts=None):
    """capture the graphs of every (verifier, tree) in specs at vocabulary V and compile the kernels: one synthetic
    round with p = q on every node per (split, node_logs) (acceptance 1, so every segment of every split policy is
    reached).  node_logs: a bool or a tuple of bools; splits: None (= [SPLIT]) or a list;
    opts: extra verify_round keywords.  Call at engine start with the configuration in use (plus verifiers_gpu.warmup
    for the node-plan graphs).  Returns dict(secs, captures, evictions)."""
    import time  # noqa: PLC0415

    import tree as TR  # noqa: PLC0415
    dev = torch.device(device)
    gen = torch.Generator().manual_seed(int(seed))
    p = torch.softmax(2.5 * torch.randn(V, generator=gen, dtype=F64), 0).to(dtype)
    c0, e0 = STATS["captures"], STATS["evictions"]
    nls = node_logs if isinstance(node_logs, (tuple, list)) else (node_logs,)
    t0 = time.perf_counter()
    for ver, tr in specs:
        kind, s = VF.parse_verifier(ver)
        Ks = list(tr)
        d = len(Ks)
        nl = [_prod(Ks[:l]) for l in range(d + 1)]
        P = p.to(dev).expand(nl[d], d + 1, V).contiguous()
        qs = [p.to(dev).expand(nl[l], V).contiguous() for l in range(d)]
        rng = TR.TorchRNG(seed)
        paths = torch.zeros((1, 0), dtype=torch.long, device=dev)
        lp = [paths]
        for l, K in enumerate(Ks):
            ch = rng.children(qs[l], K).to(dev)
            paths = torch.cat([paths.repeat_interleave(K, 0), ch.reshape(-1, 1)], 1)
            lp.append(paths)
        stride = [_prod(Ks[l:]) for l in range(d + 1)]
        for sp in (splits or [SPLIT]):
            for nlg in nls:
                info = dict(acc_children=[], nodes=[])
                verify_round(kind, s, Ks, P, qs, lp, stride, rng, nlg, info, split=sp, **(opts or {}))
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    return dict(secs=time.perf_counter() - t0, captures=STATS["captures"] - c0, evictions=STATS["evictions"] - e0)
