"""Node plans on the device (CUDA float64), batched over nodes and free of host synchronisation.

verifiers.plan_node routes CUDA inputs here (environment SPECTREE_GPU_VERIFIERS=torch runs the generic torch code of
verifiers.py on the device instead).  The CPU path of verifiers.py is not touched.

Kinds: 'specinfer' (and the test-only 'wrong-deepest'), 'tilt-mcsd' / 'tilt-mcsd-ref' (SpecInterp: the law of
tilt_mcsd.target, then SpecInfer's residual chain on it).  The baselines are planned by baselines.py on any device.
Same math as verifiers.py; what differs is only how it is evaluated:
  * fixed shapes: no boolean-mask indexing (which needs the host to know the count) is used anywhere.
  * plan_nodes / plan_node(..., diag=False) compute only what sampling needs (no beta, kl: no RRS acceptance product,
    no KL logs); p, q, M, R and every decision are bitwise those of diag=True.
  * fingerprint of the emitted law in every plan row (fp_rows: two moments and a 64-bit hash of M's bits; USE_FP),
    read with decide()'s one transfer or once per image (read_fingerprints).
  * normalisation and SpecInfer's residual chain run as Triton block-partial kernels (FUSED_NORM) instead of torch row
    reductions.  Per element the same float operations in the same order (FMA contraction off); the reductions are
    per-block partial sums followed by a fixed-order sum of the partials (no atomics), so the fused plans are bitwise
    reproducible run to run and differ from the torch path by rounding only.
  * every plan is one flat float64 row on the device (laws, then a contiguous block of scalars); the scalars are copied
    to the host in ONE transfer together with the children's values R_j(y), q(y) when decide() runs (one index_select
    on the row), or when any of them is first read.  plan + decide = one host synchronisation, plus one for the
    fallback draw when every child is rejected.
  * whole plans are captured as CUDA graphs per (kind, V, B, K, s) and switches (USE_GRAPHS; eager fallback if a
    capture fails; bitwise the same result as the eager code), so one node plan is a handful of host calls.

Results agree with the CPU reference to rounding (cumsums and reductions associate differently on the GPU).  decide()
consumes the rng exactly as verifiers.decide (one bernoulli per tested child, one categorical on fallback) and
computes the acceptance probabilities on the host from the transferred values with the same formula min(1, R/q), so
identical uniforms give identical decisions unless a uniform falls within ~1e-16 of a threshold.

Public API
  plan_nodes(kind, s, P, Q, K, need_beta=True, diag=True) -> list of GPUNodePlan   (P, Q: [B, V] or [V], one level)
  plan_node(kind, s, p, q, K, need_beta=True, diag=True) -> GPUNodePlan
  decide(plan, children, rng) -> (k, token)                            (same contract as verifiers.decide)
  plan.fingerprint() -> dict(m1, m2, h); read_fingerprints(plans) (one transfer); fp_rows(M)
  rrs_dev                                                              (batched building block, any device)
  warmup(specs, V, device) -> dict                                     (pre-capture graphs at engine start)
"""
# (no "from __future__ import annotations": the Triton interpreter needs real constexpr annotations)

import collections
import os
import time
import warnings

import torch

import verifiers as VF

F64 = torch.float64
USE_GRAPHS = os.environ.get("SPECTREE_GPU_GRAPHS", "1") != "0"
MAX_GRAPHS = 64

_CONST = {}


def _const(name, dev, make):
    key = (name, str(dev))
    t = _CONST.get(key)
    if t is None:
        t = make().to(dev)
        _CONST[key] = t
    return t


def _libcuda_fix():
    """Triton links its launcher with -lcuda.  Hosts that have only the versioned libcuda.so.1 (no
    libcuda.so next to /lib/x86_64-linux-gnu/libcuda.so.1, only a 32-bit one in i386) fail with 'cannot find -lcuda';
    then TRITON_LIBCUDA_PATH is pointed at a private directory <code>/_build/libcuda holding a libcuda.so symlink to
    the 64-bit libcuda.so.1.  Nothing is done if TRITON_LIBCUDA_PATH is set or an unversioned 64-bit library exists."""
    if os.name != "posix" or os.environ.get("TRITON_LIBCUDA_PATH"):
        return
    try:
        import subprocess  # noqa: PLC0415
        libs = subprocess.check_output(["/sbin/ldconfig", "-p"], stderr=subprocess.DEVNULL).decode()
        locs = [ln.split()[-1] for ln in libs.splitlines() if "libcuda.so.1 " in ln and "x86-64" in ln]
        if not locs or any(os.path.exists(os.path.join(os.path.dirname(c), "libcuda.so")) for c in locs):
            return
        d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_build", "libcuda")
        os.makedirs(d, exist_ok=True)
        link = os.path.join(d, "libcuda.so")
        if not os.path.lexists(link):
            os.symlink(locs[0], link)
        os.environ["TRITON_LIBCUDA_PATH"] = d
    except Exception:                                      # noqa: BLE001  (best effort; the torch ops remain)
        pass


_libcuda_fix()
try:                                                       # noqa: SIM105
    import triton
    import triton.language as tl
    _HAVE_TRITON = True
except Exception:                                          # noqa: BLE001  (CPU-only installs, Windows)
    _HAVE_TRITON = False

# ---- Triton block-partial reductions: per-block partial sums, then a fixed-order sum of the partials (no atomics),
# so every fused result is deterministic run to run and independent of the batch size.
CL_BLK = 1024
USE_FUSED = os.environ.get("SPECTREE_GPU_FUSED", "1") != "0"
_INTERP = os.environ.get("TRITON_INTERPRET") == "1"          # tests: the fused kernels on CPU tensors (interpreter)

if _HAVE_TRITON:
    @triton.jit
    def _cl_red(part, row, NB, NBP: tl.constexpr):
        k = tl.arange(0, NBP)
        return tl.sum(tl.load(part + row * NB + k, mask=k < NB, other=0.0), 0)


def _np2(n):
    return 1 << max(0, (int(n) - 1).bit_length())


# ---- fused normalisation and RRS chain (the same engineering for every kind:
# a torch row reduction of a [1, V] row costs 6-15 us of device time on the RTX 4090 at V = 16384 / 64000, a Triton
# block-partial reduction + fixed-order total ~2-3 us).  Same elementwise operations as the torch ops (_norm,
# rrs_dev); the sums associate differently (per-block partials, then a fixed-order sum: deterministic, independent of
# the batch size), so p, q, R, beta agree with the torch path to rounding.  FUSED_NORM = 0 (env SPECTREE_GPU_FUSED_NORM)
# restores the torch ops.
FUSED_NORM = os.environ.get("SPECTREE_GPU_FUSED_NORM", "1") != "0"

if _HAVE_TRITON:
    @triton.jit
    def _nm_a(Pin, Qin, part, V, NB, BLK: tl.constexpr):
        b = tl.program_id(0).to(tl.int64)
        j = tl.program_id(1)
        i = j * BLK + tl.arange(0, BLK)
        m = i < V
        tl.store(part + (b * 2) * NB + j, tl.sum(tl.load(Pin + b * V + i, mask=m, other=0.0), 0))
        tl.store(part + (b * 2 + 1) * NB + j, tl.sum(tl.load(Qin + b * V + i, mask=m, other=0.0), 0))

    @triton.jit
    def _rr_b(Pin, Qin, part, R, Q, rpart, K, V, NB, NBP: tl.constexpr, BLK: tl.constexpr):
        """normalise (p = R_1, q) and the block partials of (R_1 - q)_+."""
        b = tl.program_id(0).to(tl.int64)
        j = tl.program_id(1)
        i = j * BLK + tl.arange(0, BLK)
        m = i < V
        sp = _cl_red(part, b * 2, NB, NBP)
        sq = _cl_red(part, b * 2 + 1, NB, NBP)
        p = tl.load(Pin + b * V + i, mask=m, other=0.0) / sp
        q = tl.load(Qin + b * V + i, mask=m, other=0.0) / sq
        tl.store(R + (b * (K + 1)) * V + i, p, mask=m)
        tl.store(Q + b * V + i, q, mask=m)
        tl.store(rpart + (b * K) * NB + j, tl.sum(tl.where(m, tl.maximum(p - q, 0.0), 0.0), 0))

    @triton.jit
    def _rr_c(R, Q, rpart, beta, lev, K, V, NB, LAST: tl.constexpr, BETA: tl.constexpr, NBP: tl.constexpr,
              BLK: tl.constexpr):
        """level lev = 1..K: t = sum (R_lev - q)_+, R_{lev+1} = (R_lev - q)_+ / t (R_lev if t = 0) and, below the
        last level, the partials of (R_{lev+1} - q)_+; on the last level beta = 1 - prod_l t_l (rrs_dev)."""
        b = tl.program_id(0).to(tl.int64)
        j = tl.program_id(1)
        i = j * BLK + tl.arange(0, BLK)
        m = i < V
        t = _cl_red(rpart, b * K + lev - 1, NB, NBP)
        Rl = tl.load(R + (b * (K + 1) + lev - 1) * V + i, mask=m, other=0.0)
        q = tl.load(Q + b * V + i, mask=m, other=0.0)
        Rn = tl.maximum(Rl - q, 0.0)
        Rn = tl.where(t > 0, Rn / tl.where(t > 0, t, 1.0), Rl)
        tl.store(R + (b * (K + 1) + lev) * V + i, Rn, mask=m)
        if not LAST:
            tl.store(rpart + (b * K + lev) * NB + j, tl.sum(tl.where(m, tl.maximum(Rn - q, 0.0), 0.0), 0))
        if BETA:
            if LAST:
                if j == 0:
                    W = t * 0.0 + 1.0
                    for l in range(K):
                        W = W * _cl_red(rpart, b * K + l, NB, NBP)
                    tl.store(beta + b, 1.0 - W)


def _rrs2(Pin, Qin, K, beta=True):
    """(p, q, R [B, K+1, V], beta [B] or None): _norm + rrs_dev, fused when FUSED_NORM (K + 2 launches)."""
    if not (FUSED_NORM and _tri_ok(Pin)):
        p, q = _norm(Pin), _norm(Qin)
        R, b = rrs_dev(p, q, K, beta=beta)
        return p, q, R, b
    Pin = Pin.contiguous()
    Qin = Qin.contiguous()
    B, V = Pin.shape
    dev = Pin.device
    NB = triton.cdiv(V, CL_BLK)
    NBP = _np2(NB)
    part = torch.empty(B, 2, NB, dtype=F64, device=dev)
    R = torch.empty(B, K + 1, V, dtype=F64, device=dev)
    Q = torch.empty(B, V, dtype=F64, device=dev)
    rpart = torch.empty(B, K, NB, dtype=F64, device=dev)
    bt = torch.empty(B, dtype=F64, device=dev) if beta else None
    kw = dict(num_warps=4, enable_fp_fusion=False)
    g2 = (B, NB)
    _nm_a[g2](Pin, Qin, part, V, NB, BLK=CL_BLK, **kw)
    _rr_b[g2](Pin, Qin, part, R, Q, rpart, K, V, NB, NBP=NBP, BLK=CL_BLK, **kw)
    for lev in range(1, K + 1):
        _rr_c[g2](R, Q, rpart, bt if beta else Q, lev, K, V, NB, LAST=lev == K, BETA=bool(beta), NBP=NBP,
                  BLK=CL_BLK, **kw)
    return R[:, 0], Q, R, bt



# ---- per-plan fingerprint of the emitted law M: fp = [<M, w1>, <M, w2>, h_lo, h_hi] with
# w1_i = frac(i * 0.6180339887498949), w2_i = frac(i * 0.41421356237309503) (float64; the same bits on every device:
# one rounded product, then t - floor(t), exact) and h = sum_i bits(M_i) * ((2 i + 1) * 0x9E3779B97F4A7C15) mod 2^64
# (bits = the IEEE pattern of M_i as int64; integer arithmetic, so h does not depend on the summation order), split
# into two 32-bit halves stored exactly as float64.  h identifies M BITWISE (device runs, diag True vs False); the
# moments compare M with a CPU float64 recomputation to rounding (|<M_a - M_b, w>| <= |M_a - M_b|_1).  fp_rows'
# torch path recomputes both on any device.
FP_C = (0.6180339887498949, 0.41421356237309503)
FP_MULT = -7046029254386353131                          # 0x9E3779B97F4A7C15 as a signed int64
FP_W = 4
USE_FP = os.environ.get("SPECTREE_GPU_FP", "1") != "0"

if _HAVE_TRITON:
    # SM / SO (row strides: OUTW of a flat plan) not specialised (the moments are float sums)
    @triton.jit(do_not_specialize=["SM"])
    def _fp_a(M, SM, CST, part, hpart, V, NB, BLK: tl.constexpr):
        b = tl.program_id(0).to(tl.int64)
        j = tl.program_id(1)
        i = j * BLK + tl.arange(0, BLK)
        m = i < V
        mv = tl.load(M + b * SM + i, mask=m, other=0.0)
        fi = i.to(tl.float64)
        t1 = fi * tl.load(CST)
        t2 = fi * tl.load(CST + 1)
        w1 = t1 - tl.floor(t1)
        w2 = t2 - tl.floor(t2)
        tl.store(part + (b * 2) * NB + j, tl.sum(tl.where(m, mv * w1, 0.0), 0))
        tl.store(part + (b * 2 + 1) * NB + j, tl.sum(tl.where(m, mv * w2, 0.0), 0))
        bits = mv.to(tl.int64, bitcast=True)
        mult = (2 * i.to(tl.int64) + 1) * -7046029254386353131
        tl.store(hpart + b * NB + j, tl.sum(tl.where(m, bits * mult, 0), 0))

    @triton.jit(do_not_specialize=["SO"])
    def _fp_b(part, hpart, out, SO, NB, NBP: tl.constexpr):
        b = tl.program_id(0).to(tl.int64)
        kk = tl.arange(0, NBP)
        km = kk < NB
        s1 = tl.sum(tl.load(part + (b * 2) * NB + kk, mask=km, other=0.0), 0)
        s2 = tl.sum(tl.load(part + (b * 2 + 1) * NB + kk, mask=km, other=0.0), 0)
        h = tl.sum(tl.load(hpart + b * NB + kk, mask=km, other=0), 0)
        hi = h >> 32                                       # arithmetic shift: hi in [-2^31, 2^31)
        lo = h - (hi << 32)                                # in [0, 2^32)
        hi = tl.where(hi < 0, hi + 4294967296, hi)         # unsigned high half
        tl.store(out + b * SO, s1)
        tl.store(out + b * SO + 1, s2)
        tl.store(out + b * SO + 2, lo.to(tl.float64))
        tl.store(out + b * SO + 3, hi.to(tl.float64))


def _fp_weights(V, dev):
    def make():
        ar = torch.arange(V, dtype=F64)
        out = []
        for c in FP_C:
            t = ar * c
            out.append(t - torch.floor(t))
        return torch.stack(out)
    return _const(("fpw", V), dev, make)


def fp_rows(M, out=None):
    """[B, FP_W] fingerprints of the rows of M (any device; fused Triton kernels on CUDA, torch ops otherwise).  M may
    be a row-strided view (unit column stride); out (optional): a [B, FP_W] view (unit column stride) written in
    place (no extra copy on CUDA)."""
    B, V = M.shape
    dev = M.device
    if _tri_ok(M) and M.is_cuda:
        if M.stride(1) != 1:
            M = M.contiguous()
        NB = triton.cdiv(V, CL_BLK)
        part = torch.empty(B, 2, NB, dtype=F64, device=dev)
        hpart = torch.empty(B, NB, dtype=torch.int64, device=dev)
        o = out if out is not None and out.stride(1) == 1 else torch.empty(B, FP_W, dtype=F64, device=dev)
        cst = _const(("fpc",), dev, lambda: torch.tensor(FP_C, dtype=F64))
        _fp_a[(B, NB)](M, M.stride(0), cst, part, hpart, V, NB, BLK=CL_BLK, num_warps=4, enable_fp_fusion=False)
        _fp_b[(B,)](part, hpart, o, o.stride(0), NB, NBP=_np2(NB), num_warps=1, enable_fp_fusion=False)
        if out is not None and o is not out:
            out.copy_(o)
        return out if out is not None else o
    M = M.contiguous()
    w = _fp_weights(V, dev)
    mom = M @ w.T                                                           # [B, 2]
    mult = _const(("fpm", V), dev, lambda: (2 * torch.arange(V, dtype=torch.int64) + 1) * FP_MULT)
    h = (M.view(torch.int64) * mult).sum(1)                                # int64, wraps mod 2^64
    lo = (h & 0xFFFFFFFF).to(F64)
    hi = ((h >> 32) & 0xFFFFFFFF).to(F64)
    res = torch.cat([mom, lo[:, None], hi[:, None]], 1)
    if out is not None:
        out.copy_(res)
        return out
    return res


# ================================================================================================ RRS / tilt
def rrs_dev(p, q, K, beta=True):
    """residual chain R_1 = p, R_{j+1} = norm((R_j - q)_+) (unchanged if the mass is 0) -> R [B, K+1, V] and the RRS
    acceptance 1 - prod_j TV(R_j, q) [B] (verifiers.rrs_chain_beta; beta=False: None, the chain is the same)."""
    R = p
    W = torch.ones(p.shape[0], dtype=F64, device=p.device) if beta else None
    Rs = [p]
    for _ in range(K):
        Rn = torch.clamp(R - q, min=0.0)
        t = Rn.sum(1, keepdim=True)
        if beta:
            W = W * t[:, 0]
        R = torch.where(t > 0, Rn / torch.where(t > 0, t, torch.ones_like(t)), R)
        Rs.append(R)
    return torch.stack(Rs, 1), (1.0 - W if beta else None)


# ================================================================================================ plan kernels
def _norm(x):
    return x / x.sum(1, keepdim=True)


def _tri_ok(X):
    """the fused Triton kernels run on CUDA rows when triton imports (SPECTREE_GPU_FUSED=0: the torch ops)."""
    return USE_FUSED and _HAVE_TRITON and (X.is_cuda or _INTERP)


def _core(kind, K, s, need_beta, diag=True, fp=False):
    """(fn(Pin, Qin) -> flat [B, L], layout).  layout: list of (name, width) in the order of the flat columns; widths
    'V' (a law), 'R' ((K+1) V, the RRS chain) or an int (scalars).  The scalars of every plan layout are one contiguous
    block at the end of the row (read by decide() in the same transfer as the children's values).  diag=False: only what sampling needs -- no beta, kl columns, and the work that only
    fed them is skipped (RRS acceptance product, KL); the columns that remain are computed by the same operations, so
    p, q, M, R are bitwise those of diag=True.  fp: + the FP_W fingerprint columns of the emitted law (fp_rows),
    after the scalars (never part of the pending scalars)."""
    fpl = [("fp", FP_W)] if fp else []

    def cat(parts, M):
        return torch.cat(parts + ([fp_rows(M)] if fp else []), 1)
    if kind in ("specinfer", "wrong-deepest"):
        def fn(Pin, Qin):
            p, q, R, beta = _rrs2(Pin, Qin, K, beta=diag)
            return cat([q, R.reshape(R.shape[0], -1)] + ([beta[:, None]] if diag else []), p)
        return fn, [("q", "V"), ("R", "R")] + ([("beta", 1)] if diag else []) + fpl
    if kind in ("tilt-mcsd", "tilt-mcsd-ref"):
        import tilt_mcsd as TM
        def fn(Pin, Qin):
            if s == 0:
                p, q, R, beta = _rrs2(Pin, Qin, K, beta=diag)
                err = torch.zeros(Pin.shape[0], dtype=F64, device=Pin.device)
            else:
                M, err = TM.target(Pin, Qin, s, reference=kind.endswith("-ref"), K=K, raw=True)   # K = 2: K-aware law; raw: _rrs2 normalises M
                _, q, R, beta = _rrs2(M, Qin, K, beta=diag)
                p = _norm(Pin.to(F64))
            scalars = [err[:, None]]
            if diag:
                import tilt_law_gpu as TLG
                kl = TLG.kl_rows(R[:, 0], p) if s else torch.zeros_like(err)
                scalars += [beta[:, None], kl[:, None]]
            return cat([p, q, R.reshape(R.shape[0], -1)] + scalars, R[:, 0])
        return fn, [("p", "V"), ("q", "V"), ("R", "R"), ("tilt_error", 1)] + ([("beta", 1), ("kl", 1)] if diag else []) + fpl
    if kind == "fp":                     # fingerprint of rows M (Qin unused)
        def fn(Min, Qin):
            return fp_rows(Min)
        return fn, [("fp", FP_W)]
    raise ValueError(kind)


def _split(flat, layout, V, K):
    """views into flat [B, L] per layout entry."""
    out, c = {}, 0
    B = flat.shape[0]
    for name, w in layout:
        n = V if w == "V" else (K + 1) * V if w == "R" else w
        v = flat[:, c:c + n]
        out[name] = v.reshape(B, K + 1, V) if w == "R" else v
        c += n
    return out


# ================================================================================================ CUDA graphs
class _Graphs:
    """one CUDA graph per key, sharing one memory pool (replays are sequential on the caller's stream; the static
    inputs are allocated outside the pool and every static output is cloned right after its replay, so a block of the
    pool that another graph reuses is never read after that graph's replay).  On overflow (MAX_GRAPHS) the least
    recently used graph is evicted.
    n_capture / n_evict count captures and evictions.  A key whose capture raised is run eagerly from then on."""

    def __init__(self):
        self.g = collections.OrderedDict()
        self.bad = set()
        self.pool = None
        self.n_capture = 0
        self.n_evict = 0

    def clear(self):
        self.g.clear()
        self.pool = None

    def run(self, key, fn, ins):
        if (not USE_GRAPHS or not ins[0].is_cuda or key in self.bad
                or torch.cuda.is_current_stream_capturing()):
            return fn(*[x.to(F64).contiguous() for x in ins])
        ent = self.g.get(key)
        if ent is not None:
            self.g.move_to_end(key)
        else:
            while len(self.g) >= MAX_GRAPHS:
                self.g.popitem(last=False)
                self.n_evict += 1
            if not self.g:
                # no live graph references the shared pool any more (MAX_GRAPHS = 1, or the dict was
                # emptied, as tests/test_gpu_verifiers' LRU check does): its use count is 0 and capturing into it again
                # trips PyTorch's 'use_count > 0' assert (CUDACachingAllocator) unless the allocator happened to free
                # it first -- start a fresh pool instead
                self.pool = None
            try:
                with torch.cuda.device(ins[0].device):
                    ent = self._capture(fn, ins)
            except Exception as e:                                        # noqa: BLE001
                warnings.warn(f"verifiers_gpu: CUDA graph capture failed for {key}: {e!r}; running eagerly")
                self.bad.add(key)
                torch.cuda.synchronize()
                return fn(*[x.to(F64).contiguous() for x in ins])
            self.g[key] = ent
        static_in, graph, static_out = ent
        for d, x in zip(static_in, ins):
            d.copy_(x)
        with torch.cuda.device(ins[0].device):
            graph.replay()
        return static_out.clone()

    def _capture(self, fn, ins):
        static_in = [torch.empty(x.shape, dtype=F64, device=x.device) for x in ins]
        for d, x in zip(static_in, ins):
            d.copy_(x)
        st = torch.cuda.Stream(device=ins[0].device)
        st.wait_stream(torch.cuda.current_stream(ins[0].device))
        with torch.cuda.stream(st):
            for _ in range(2):
                fn(*static_in)
        torch.cuda.current_stream(ins[0].device).wait_stream(st)
        if self.pool is None:
            self.pool = torch.cuda.graph_pool_handle()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self.pool, capture_error_mode="thread_local"):
            static_out = fn(*static_in)
        self.n_capture += 1
        return static_in, g, static_out


GRAPHS = _Graphs()


_CORES = {}


def switches():
    """the module switches that change what a plan core computes (part of every cache / graph key; round_gpu uses
    this tuple in its segment-graph keys too)."""
    import tilt_mcsd as TM
    return (USE_FUSED, FUSED_NORM, USE_FP, _HAVE_TRITON, TM.switches())


def _core_ent(kind, K, s, need_beta, diag, fp, V):
    """(fn, layout, offsets, pending scalars, switches key) of a core, cached (building the closures and
    layouts per call cost ~5-10 us of host time per node).  Every module switch the fn reads is part of the key."""
    sw = switches()
    key = (kind, K, float(s), bool(need_beta), bool(diag), bool(fp), V, sw)
    ent = _CORES.get(key)
    if ent is None:
        fn, layout = _core(kind, K, s, need_beta, diag, fp)
        off = _offsets(layout, V, K)
        sc = [(n, w) for n, w in layout if w != "V" and w != "R" and n != "fp"]
        ent = _CORES[key] = (fn, layout, off, sc, sw)
    return ent


def _run_core(kind, K, s, need_beta, P, Q, flat_too=False, diag=True, fp=False):
    fn, layout, off, sc, sw = _core_ent(kind, K, s, need_beta, diag, fp, P.shape[1])
    key = (kind, K, float(s), tuple(P.shape), str(P.device), bool(diag), bool(fp)) + sw      # switches: own graphs
    flat = GRAPHS.run(key, fn, (P, Q))
    if flat_too:
        return flat, layout
    return _split(flat, layout, P.shape[1], K)


def _offsets(layout, V, K):
    """name -> (first column, width) of a flat row."""
    off, c = {}, 0
    for name, w in layout:
        n = V if w == "V" else (K + 1) * V if w == "R" else w
        off[name] = (c, n)
        c += n
    return off


# ================================================================================================ plans
_NODEPLAN_FIELDS = VF.NodePlan.__slots__


FP_IN_DECIDE = os.environ.get("SPECTREE_GPU_FP_DECIDE", "1") != "0"


class GPUNodePlan:
    """NodePlan with device tensors: p, q, M (and R = [K+1, V], the RRS residual chain, for specinfer) are views into
    the plan's flat row (_row, layout _off).  The scalar fields of the row (tilt_error, beta, kl) are read lazily: on
    first access, or by decide() in the same transfer as the children's values (_sc = [(name, width)] still pending, a
    contiguous block of the row).  Fields not computed are None, as in NodePlan.
    diag: False = built by plan_nodes(..., diag=False): beta is None, kl is None for the lossy kinds (0.0 for
    specinfer: exact, nothing computed).
    Fingerprint (USE_FP): FP_W columns 'fp' of the row (fp_rows of the emitted law: two moments and a 64-bit hash of M's
    bits), or _fpdev for row-less plans; on the device until read: decide() appends them to its one transfer
    (FP_IN_DECIDE), read_fingerprints(plans) reads many plans in one transfer, fingerprint() returns
    dict(m1, m2, h)."""
    on_gpu = True

    def __init__(self, row=None, off=None, sc=None, alias=None, **kw):
        d = self.__dict__
        lazy = {n for n, _ in sc} if sc else set()
        lazy |= set(alias or ())
        for k in _NODEPLAN_FIELDS:
            if k not in lazy:
                d[k] = kw.get(k)
        d["R"] = kw.get("R")
        d["_row"], d["_off"], d["_sc"], d["_alias"] = row, off, sc or None, alias or {}
        d["diag"] = kw.get("diag", True)
        d["fp_host"] = kw.get("fp_host")
        d["_fpdev"] = kw.get("_fpdev")

    def _sc_range(self):
        c0 = self._off[self._sc[0][0]][0]
        return c0, c0 + sum(w for _, w in self._sc)

    def _fp_range(self):
        """(first column, width) of the fingerprint in the row, or None (not in the row / already read)."""
        d = self.__dict__
        off = d["_off"]
        if d["_row"] is None or off is None or "fp" not in off or d["fp_host"] is not None:
            return None
        return off["fp"]

    def _fill(self, vals):
        d = self.__dict__
        c = 0
        for name, w in d["_sc"]:
            v = vals[c:c + w]
            c += w
            d[name] = v[0] if w == 1 else v
        for a, b in d["_alias"].items():
            d[a] = d[b]
        d["_sc"] = None

    def __getattr__(self, name):
        d = self.__dict__
        if d.get("_sc") is not None and (name in [n for n, _ in d["_sc"]] or name in d["_alias"]):
            c0, c1 = self._sc_range()
            fr = self._fp_range()
            if fr is not None and fr[0] == c1:                 # the fingerprint follows the scalars: same transfer
                vals = d["_row"][c0:c1 + fr[1]].tolist()
                d["fp_host"] = vals[c1 - c0:]
            else:
                vals = d["_row"][c0:c1].tolist()
            self._fill(vals)
            return d[name]
        raise AttributeError(name)

    def fp_dev(self):
        """the fingerprint [FP_W] on the device (a view into the row, or _fpdev), None if not computed."""
        d = self.__dict__
        off = d["_off"]
        if d["_row"] is not None and off is not None and "fp" in off:
            c, n = off["fp"]
            return d["_row"][c:c + n]
        return d["_fpdev"]

    def fingerprint(self):
        """dict(m1, m2, h) (h: the 64-bit hash of M's bits as a python int; None entries if no fingerprint was
        computed).  Reads what is still on the device in one transfer."""
        d = self.__dict__
        if d.get("_sc") is not None:
            getattr(self, d["_sc"][0][0])                      # pending scalars (+ the fingerprint) in one transfer
        if d["fp_host"] is None:
            t = self.fp_dev()
            if t is not None:
                d["fp_host"] = t.tolist()
        fpv = d["fp_host"]
        out = dict(m1=None, m2=None, h=None)
        if fpv is not None:
            out.update(m1=fpv[0], m2=fpv[1], h=int(fpv[2]) + (int(fpv[3]) << 32))
        return out

    def __repr__(self):
        return f"GPUNodePlan(kind={self.kind!r}, K={self.K}, s={self.s}, diag={self.diag})"


def read_fingerprints(plans):
    """the fingerprints of many plans in ONE device-to-host transfer (those not yet read; e.g. once per image):
    returns [plan.fingerprint() for plan in plans]."""
    need = [pl for pl in plans if pl.__dict__.get("fp_host") is None and pl.fp_dev() is not None]
    if need:
        vals = torch.cat([pl.fp_dev().reshape(-1) for pl in need]).tolist()
        for i, pl in enumerate(need):
            pl.__dict__["fp_host"] = vals[i * FP_W:(i + 1) * FP_W]
    return [pl.fingerprint() for pl in plans]


def _check_inputs(P, Q):
    if P.dim() == 1:
        P, Q = P[None], Q[None]
    if P.shape != Q.shape or P.dim() != 2:
        raise ValueError(f"p, q must be [V] or [B, V] of the same shape, got {tuple(P.shape)} {tuple(Q.shape)}")
    return P, Q


def plan_nodes(kind, s, P, Q, K, need_beta=True, diag=True):
    """GPU node plans for B nodes at once (rows of P, Q [B, V]; laws of any float dtype, renormalised in float64).
    Returns a list of B GPUNodePlan.  No host synchronisation.  diag=False computes only what sampling needs (no beta,
    kl); M, R and every decision are bitwise those of diag=True.  need_beta=False (specinfer only) leaves beta
    pending-free."""
    kind, s = VF.parse_verifier((kind, s)) if kind in ("tilt-mcsd", "tilt-mcsd-ref") else VF.parse_verifier(kind)
    P, Q = _check_inputs(P, Q)
    K = int(K)
    if K < 1:
        raise ValueError(f"K must be >= 1, got {K}")
    diag = bool(diag)
    fp = USE_FP
    nb = bool(need_beta) and diag
    B, V = P.shape
    _, layout, off, sc, _ = _core_ent(kind, K, s, nb, diag, fp, V)
    flat, _ = _run_core(kind, K, s, nb, P, Q, flat_too=True, diag=diag, fp=fp)

    def view(row, name):
        c, n = off[name]
        return row[c:c + n]
    plans = []
    for b in range(B):
        row = flat[b]
        if kind in ("specinfer", "wrong-deepest"):
            R = view(row, "R").view(K + 1, V)
            plans.append(GPUNodePlan(row, off, sc if nb else None, kind=kind, K=K, p=R[0], q=view(row, "q"),
                                     M=R[0], R=R, kl=0.0, s=0.0, beta=None, diag=diag))
        elif kind in ("tilt-mcsd", "tilt-mcsd-ref"):
            R = view(row, "R").view(K + 1, V)
            plans.append(GPUNodePlan(row, off, sc, kind=kind, K=K, p=view(row, "p"), q=view(row, "q"),
                                     M=R[0], R=R, s=s, s_eff=min(s, 700.0), diag=diag,
                                     method="tilt+mcsd"))
    for pl in plans:
        pl.__dict__["_blk"] = flat  # inference_mode views do not expose _base
    return plans


def plan_node(kind, s, p, q, K, need_beta=True, diag=True):
    """one node: p, q [V] on the device -> GPUNodePlan (verifiers.plan_node routes CUDA inputs here with its diag,
    default True)."""
    return plan_nodes(kind, s, p, q, K, need_beta, diag)[0]


def warmup(specs, V, device="cuda", seed=20261106, diag=(True,)):
    """pre-capture the plan graphs (and compile the Triton kernels) of every (kind, s, K) in specs at vocabulary V on
    one synthetic node (p = softmax 2.5 N(0,1), q a correlated drafter), for every diag value in diag, so that the
    first engine nodes do not pay a capture or the first Triton compile.  Call once at engine start with the
    configuration in use.  Returns dict(secs, captures, evictions) of this module's graph cache."""
    g = torch.Generator().manual_seed(int(seed))
    z = 2.5 * torch.randn(V, generator=g, dtype=F64)
    p = torch.softmax(z, 0)
    q = torch.softmax(0.9 * z + torch.randn(V, generator=g, dtype=F64), 0)
    pd, qd = p.to(device), q.to(device)
    c0, e0 = GRAPHS.n_capture, GRAPHS.n_evict
    t0 = time.perf_counter()
    for dg in diag:
        for kind, s, K in specs:
            pl = plan_node(kind, s, pd, qd, int(K), diag=dg)
            decide(pl, [0] * int(K), _WarmRNG())
    if pd.is_cuda:
        torch.cuda.synchronize(pd.device)
    return dict(secs=time.perf_counter() - t0, captures=GRAPHS.n_capture - c0, evictions=GRAPHS.n_evict - e0)


class _WarmRNG:
    """rejects every child and draws the first token (warm-up of decide's transfer and fallback paths)."""

    def bernoulli(self, a):
        return False

    def categorical(self, w):
        return 0


# ================================================================================================ decide
def _categorical(rng, w):
    """rng.categorical(w).  For tree.TorchRNG with a device w this is the same computation (cumsum of w in float64,
    one CPU uniform u, searchsorted(c, u c[-1], right=True), clamped) without the pageable host-to-device copy of u
    (which synchronises): u enters as a python scalar, so the fallback draw costs one sync instead of two."""
    g = getattr(rng, "g", None)
    if type(rng).__name__ == "TorchRNG" and isinstance(g, torch.Generator) and w.is_cuda:
        c = torch.cumsum(w.to(F64), 0)
        u = float(torch.rand((), dtype=F64, generator=g))
        return int(torch.searchsorted(c, c[-1:] * u, right=True).clamp(max=c.numel() - 1))
    return rng.categorical(w)


_IDX = {}


def _idx_dev(idx, dev):
    """idx (python ints) as a LongTensor on dev: one host-to-device copy from a persistent pinned buffer per device
    (was pin_memory() of a new tensor per call, ~10-20 us of host time).  Safe to reuse: every caller
    synchronises (tolist) before the next call, so the previous copy has completed."""
    n = len(idx)
    if dev.type != "cuda":
        return torch.tensor(idx, dtype=torch.long)
    buf = _IDX.get(dev.index)
    if buf is None or buf.numel() < n:
        buf = _IDX[dev.index] = torch.empty(max(256, 2 * n), dtype=torch.long, pin_memory=True)
    buf.numpy()[:n] = idx
    return buf[:n].to(dev, non_blocking=True)


def _children_dev(children, dev, V):
    for y in children:
        if not 0 <= y < V:
            raise IndexError(f"child {y} out of range for V = {V}")
    return _idx_dev(list(children), dev)


def _gather_row(row, idx):
    """row[idx] as python floats: ONE host-to-device copy of the indices, one index_select, one transfer."""
    return row.index_select(0, _idx_dev(idx, row.device)).tolist()


def decide(plan, children, rng):
    """verifiers.decide for a GPUNodePlan: same rng consumption, same acceptance formulas, evaluated on the host from
    ONE transfer of the children's values (R_j(y_j), q(y_j)) together with the plan's
    pending scalars (one index_select on the plan's flat row) and, if not yet read, its fingerprint (FP_IN_DECIDE).
    The fallback draw (rejection of every child) costs a second synchronisation: cumsum of the fallback law on the
    device, the CPU uniform, searchsorted (_categorical)."""
    d = plan.__dict__
    if d.get("_row") is None:
        raise ValueError("verifiers_gpu.decide: plan without a flat row")
    children = [int(y) for y in children]
    n = len(children)
    q = plan.q
    V = q.shape[0]
    for y in children:
        if not 0 <= y < V:
            raise IndexError(f"child {y} out of range for V = {V}")
    off = d["_off"]
    spec = plan.kind in ("specinfer", "wrong-deepest", "tilt-mcsd", "tilt-mcsd-ref")
    if spec and n > plan.K:
        raise ValueError(f"{n} children but the plan has K = {plan.K}")
    oq = off["q"][0]
    if spec:
        oR = off["R"][0]
        idx = [oR + j * V + y for j, y in enumerate(children)]
    else:
        oM = off["M"][0] if "M" in off else off["p"][0]
        idx = [oM + y for y in children]
    idx += [oq + y for y in children]
    pend = d["_sc"] is not None
    if pend:
        c0, c1 = plan._sc_range()
        idx += list(range(c0, c1))
    fr = plan._fp_range() if FP_IN_DECIDE else None
    if fr is not None:
        idx += list(range(fr[0], fr[0] + fr[1]))
    vals = _gather_row(d["_row"], idx) if idx else []
    if fr is not None:
        d["fp_host"] = vals[len(vals) - fr[1]:]
        vals = vals[:len(vals) - fr[1]]
    if pend:
        plan._fill(vals[2 * n:])
    if plan.kind == "tilt-mcsd" and not (plan.tilt_error <= 1e-12):
        # Scalars were read with the acceptance values; no uniforms consumed yet.
        reference = plan_node("tilt-mcsd-ref", plan.s, plan.p, plan.q, plan.K, diag=d["diag"])
        answer = decide(reference, children, rng)
        # Keep the caller's diagnostic record aligned with the plan actually used.
        plan.__dict__.update(reference.__dict__)
        plan.kind = "tilt-mcsd"
        plan.method = "tilt-reference-fallback+mcsd"
        return answer
    if spec:
        for j, y in enumerate(children):
            qy = vals[n + j]
            if qy <= 0:
                raise RuntimeError(f"child {y} has q = 0")
            if rng.bernoulli(min(1.0, vals[j] / qy)):
                return j, y
        return -1, _categorical(rng, plan.R[n])
    raise ValueError(plan.kind)
