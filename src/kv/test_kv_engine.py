"""Verification of the KV-cache engine against the cache-free reference engine.

cast_module re-places the CFG weights; part generate classifies every mismatch (classify_flip) and passes iff all are
rounding flips at a decision boundary; --kinds, --trees select the verifiers and trees.

Models: --model tiny (two random tiny LlamaGen c2i of lib/sjd/adapters/llamagen.tiny with different seeds, V = 64,
grid 6 x 8 = 48 tokens: no weights needed; built in fp32 and cast to --dtype fp64 | fp32 | bf16) or --model real
(LlamaGen --drafter / --target c2i 384 from $LLAMAGEN_WEIGHTS; --dtype fp32: the cache-free reference is
wrappers.LlamaGenC2I on the SAME module object, TF32 off; --dtype bf16: kv/llamagen_kv.load_module in bf16, the
cache-free reference is the same wrappers code (forward_full) bound to the SAME bf16 module).
Reference = the cache-free engine: wrappers.LlamaGenC2I.dists and tree.generate.
Tolerances (TV): fp64 1e-10, fp32 1e-4; bf16 / fp16: NO tolerance -- every law comparison is reported (rows, mean /
median / p99 / max TV, max |d log p| on p > 1e-12) and counts neither as pass nor as fail (ok = None); only the exact
checks (stale scratch, c bookkeeping, prewarm coverage) and crashes can fail a bf16 run.  Thresholds are to be set
after the first report.

Parts (--parts, default all):
  logits     (a) target and drafter chunks of the engine (KVRole.dists exactly as tree.run_round calls them) vs the
             cache-free dists on the same seqs: random prefixes (n in a spread incl. 0 and N - d - 1, committed by
             causal chunks of random sizes), random trees (children drawn uniformly), every entry of P [n_leaves,
             d + 1, V] and of the drafter's level laws; plus run_ar_kv laws vs dists on the AR prefix.  In bf16 this is
             check (i) of the review: KV chunk laws vs the cache-free forward_full of the same bf16 module.
  generate   (b) generate_kv vs tree.generate with the same TorchRNG seed, every kind (KINDS: specinfer, tilt-mcsd:1,
             tilt-mcsd:2, mix:0.3, lenient:0.5) x every tree ((1,1,1,1), (2,2,1,1), (4,2,1,1), (3,1,2), (1,2)) x seeds,
             --n-tokens (default N for tiny, 48 for real), round modes sequential (and batched on CUDA), node logs on:
             tokens, flags, acc_children identical per round; node beta / kl compared (|d| reported).
             A mismatch reports the first differing round and (fp64 / fp32) is classified by classify_flip: both
             engines are rerun sequentially with a logging rng and the first choice point whose outcome differs must
             be a flip within rounding of a decision boundary (CDF step of a children / categorical draw within the
             law tolerance on both engines, or a bernoulli uniform between the two thresholds); ok iff every
             mismatch is such a flip (bf16: report only).
  invariants (c) commit / rollback: after generate_kv the committed slots [0, c) of BOTH caches equal the K/V of a
             fresh adapter that processed the committed tokens in one causal chunk (max |d|; bf16: report); stale
             scratch: finite garbage written to slots >= c changes no law of the next chunk (exactly, eager, every
             dtype); truncate + re-append equals a fresh run; c bookkeeping per round (kv_c).
  chain      chain fast path (no mask / causal lower-right) vs explicit masks: same laws (chunk by chunk).
  split      attn='split' (log-sum-exp merge) vs masked SDPA, chunk by chunk.  The flash + LSE branch of split runs
             ONLY in bf16 / fp16 on CUDA (--dtype bf16 --device cuda); in fp32 / fp64 split is an explicit softmax.
  graphs     (CUDA) graphs=True (whole buffer, and width buckets) vs eager, chunk by chunk, plus tokens of a full
             generation.
  chunkshape (ii) the same engine and dtype: the target's law at the nodes of a tree chunk (29 tokens for (4,2,1,1))
             vs the law of the same position computed on the AR path (run_ar_kv's 1-token chunks, key ('pend', 1)) on
             the same tokens (a leaf's path).  fp64 / fp32: tolerance; bf16: the rounding-level dependence of a law on
             the chunk it is computed in (the 'exact w.r.t. the bf16 target, up to rounding' statement).
  precision  (iv) bf16 / fp16 runs only: per-position TV between the bf16 engine and an fp32 (real) / fp64 (tiny)
             copy of the same weights, both on the AR path, target and drafter, on an AR sample of the fp32 target
             (--precision-tokens, default N): TV per position (list) + summary.
  flashlse   (CUDA) attention level, bf16 tensors: the flash op's LSE is the natural-log LSE; split output error vs a
             float64 reference is at most 4x the masked-SDPA error (+1e-3).
  prewarm    every graph key a generation uses is planned by kv/engine.prewarm_plan (keys_seen <= plan; adapters
             built with graph_bucket --bucket so that widths vary; runs on CPU too); on CUDA additionally
             graphs=True: after prewarm_graphs, generate_kv / run_ar_kv capture nothing (adapter capture delta 0).
Exit code 1 if a checked part fails.  Usage:
  CPU tiny:   python src/kv/test_kv_engine.py --model tiny --device cpu --out kv_test_tiny.json
  GPU tiny:   python src/kv/test_kv_engine.py --model tiny --device cuda [--dtype bf16] --out X.json
  GPU real:   python src/kv/test_kv_engine.py --model real --device cuda --dtype fp32|bf16 --drafter B --target L --out X.json
  smoke:      python src/kv/test_kv_engine.py --smoke   (one tiny case per part: shows the script runs; NOT the verification)

--family flexar: the same parts on kv/flexar_kv.KVFlexAR.  --model tiny: two random tiny FlexAR built
from the OFFICIAL classes (kv/flexar_kv.build_tiny: the 113M config's ar_image_model with V = 64, N = 48, C = 32, 2
heads, 2 blocks; drafter = target + noise; stub text encoder, random text rows with 16 text tokens), fp32 masters cast
to --dtype (default fp64); --model real: FlexAR --drafter / --target (default 382M -> 3B) built by wrappers.FlexAR in
fp32 on the CPU (kv/flexar_kv.load_masters), copied / cast to --dtype fp32 | bf16 | amp on the device; prompts =
kv/flexar_kv.PROMPTS[:2] (T5 once on the CPU).  Reference = kv/flexar_kv.CacheFreeFX (wrappers.FlexAR's own logits /
process / dists on the SAME image model and text tensors; amp under torch.autocast(bf16)) and tree.generate.  Real
positions are within N = 256 (logits n in {0, 1, 37, 128, 200, 251, 255}, chunkshape {0, 37, 128, 251}); precision:
fp32 copies of the same weights (tiny: fp64).  amp is a CUDA mode (the reference relies on CUDA autocast; --device
cpu is refused).  Runs only in an env with hydra / flextok_ar.

(1) classify_flip v2: RecRNG keeps the inputs of every draw (law rows, weights, uniforms);
a mismatch is a rounding flip iff the inputs of the first differing draw agree to rounding (children: TV of the two
engines' law rows <= tol; categorical: half L1 of the raw weights <= 10 tol; bernoulli unchanged), not 'near a CDF
step' (which flat V = 64000 laws satisfy about half the time anyway).  (2) new part blocks (FlexAR): every block, the
embedding, the post-trunk norm and the head of the adapter vs the official modules on identical inputs with the math
SDPA kernel: the pass / fail check of amp (= autocast numerics) and bf16, op by op.  (3) part invariants (FlexAR):
KVFlexAR has every state attribute of KVLlamaGen (it does not call the base __init__).
  blocks     (FlexAR) op-level identity with the official modules (see part_blocks); fp32 / fp64 / bf16 / amp.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time

KV_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(KV_DIR)
for p in (ROOT, os.path.join(ROOT, "tests")):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch  # noqa: E402

import tree as TR  # noqa: E402
import wrappers as W  # noqa: E402
from kv import engine as E  # noqa: E402
from kv import flexar_kv as FX  # noqa: E402
from kv import llamagen_kv as LK  # noqa: E402

F64 = torch.float64
KINDS = ["specinfer", "tilt-mcsd:1", "tilt-mcsd:2", "mix:0.3", "lenient:0.5"]
TREES = [(1, 1, 1, 1), (2, 2, 1, 1), (4, 2, 1, 1), (3, 1, 2), (1, 2)]
SEED0 = 20261106
LOW = (torch.bfloat16, torch.float16)
# real-model positions per family (n of the round start: within N = 576 / 256)
REAL_NS = dict(llamagen=dict(logits=[0, 1, 37, 288, 500, 571, 575], chunkshape=[0, 37, 288, 571]),
               flexar=dict(logits=[0, 1, 37, 128, 200, 251, 255], chunkshape=[0, 37, 128, 251]))
FAMILY_DEFAULTS = dict(llamagen=("B", "L"), flexar=("382M", "3B"))


# ------------------------------------------------------------------------------------------------ models
def tiny_module(seed, V=64, grid=(6, 8), dtype=torch.float64, device="cpu", like=None, eps=0.08):
    """random tiny LlamaGen c2i (adapters.llamagen.tiny); like=m: a copy of m with every weight perturbed by
    eps * N(0, 1) (a drafter close to the target, so that rounds accept drafts)."""
    A = W._adapters()
    from adapters import llamagen as AL  # noqa: PLC0415
    m = AL.tiny(V=V, grid=grid, dim=32, n_layer=2, n_head=2, num_classes=4, seed=seed, sharp=2.0)
    if like is not None:
        g = torch.Generator().manual_seed(seed)
        src = dict(like.named_parameters())
        with torch.no_grad():
            for name, p in m.named_parameters():
                p.copy_(src[name].detach().float().cpu() + eps * torch.randn(p.shape, generator=g))
    m = m.to(dtype=dtype) if dtype != torch.float32 else m
    m = m.to(device)
    m.set_sampling(A.presets("llamagen")["fid384"])
    return m.eval()


def cast_module(m, dtype, device):
    """a copy of module m in dtype on device (the adapter's .to recomputes the RoPE table in fp32).
 fix (GPU smoke: 'indices should be either on cpu or on the same device as the indexed tensor (cpu)'):
    BaseAdapter.set_sampling keeps the CFG weights _cfg_w (and the module's own cache) as PLAIN attributes, which
    nn.Module.to does not move; the copy of a CPU-built module therefore indexed a CPU _cfg_w with CUDA positions in
    process().  set_sampling again after the move puts them on the new device / dtype (what adapters.build does)."""
    c = copy.deepcopy(m).to(dtype=dtype).to(device).eval()
    c.set_sampling(c.scfg)
    assert c._cfg_w.device == next(c.parameters()).device, (c._cfg_w.device, device)
    return c


def cache_free(m, device, name):
    """wrappers.LlamaGenC2I bound to module m (its dists code, unchanged)."""
    w = object.__new__(W.LlamaGenC2I)
    w.m, w.V, w.N, w.device, w.size, w.weights = m, int(m.V), int(m.N), torch.device(device), name, None
    w.sampling = m.scfg.describe()
    return w


def build_models_fx(a):
    """FlexAR (module docstring): FXModel copies on the device + CacheFreeFX references bound to them."""
    dev = torch.device(a.device)
    if a.model == "tiny":
        mT32 = FX.build_tiny(12, "fp32", "cpu")
        mD32 = FX.build_tiny(11, "fp32", "cpu", like=mT32)
        a._tiny32 = (mD32, mT32)                                   # fp32 masters (precision part: fp64 copies)
        mT, mD = mT32.copy(a.dtype, dev), mD32.copy(a.dtype, dev)
        labels = ["tiny prompt 0", "tiny prompt 1"]
    else:
        labels = FX.PROMPTS[:2]
        ms = FX.load_masters([a.drafter, a.target], labels, a.fx_root)
        a._fx_masters = ms                                         # fp32 CPU masters (precision part: fp32 copies)
        mT = ms[a.target].copy(a.dtype, dev)
        mD = mT if a.drafter == a.target else ms[a.drafter].copy(a.dtype, dev)
    refT = FX.CacheFreeFX(mT)
    refD = refT if mD is mT else FX.CacheFreeFX(mD)
    return mD, mT, refD, refT, labels


def build_models(a):
    if a.family == "flexar":
        return build_models_fx(a)
    dev = torch.device(a.device)
    dt = LK.DTYPES[a.dtype]
    if a.model == "tiny":
        mT32 = tiny_module(12, dtype=torch.float32, device="cpu")
        mD32 = tiny_module(11, dtype=torch.float32, device="cpu", like=mT32)
        a._tiny32 = (mD32, mT32)                                   # fp32 originals (precision part: fp64 copies)
        mT, mD = cast_module(mT32, dt, dev), cast_module(mD32, dt, dev)
        refD, refT = cache_free(mD, dev, "tinyD"), cache_free(mT, dev, "tinyT")
        labels = [1, 3]
    elif a.dtype == "fp32":
        wd = os.environ.get("LLAMAGEN_WEIGHTS", os.path.join(os.path.dirname(ROOT), "checkpoints", "llamagen"))
        refT = W.LlamaGenC2I(a.target, os.path.join(wd, f"c2i_{a.target}_384.pt"), device=dev)
        refD = refT if a.drafter == a.target else W.LlamaGenC2I(a.drafter, os.path.join(wd, f"c2i_{a.drafter}_384.pt"),
                                                                 device=dev)
        mD, mT = refD.m, refT.m
        labels = [207, 360]
    else:                                                          # real bf16 / fp16: the engine's own loader
        mT = LK.load_module(a.target, None, dev, dt)
        mD = mT if a.drafter == a.target else LK.load_module(a.drafter, None, dev, dt)
        refT = cache_free(mT, dev, a.target)
        refD = refT if mD is mT else cache_free(mD, dev, a.drafter)
        labels = [207, 360]
    return mD, mT, refD, refT, labels


def new_kv(m, **kw):
    """the family's adapter on model m (an FXModel -> KVFlexAR, an adapter module -> KVLlamaGen)."""
    return FX.KVFlexAR(m, **kw) if isinstance(m, FX.FXModel) else LK.KVLlamaGen(m, **kw)


def kv_pair(mD, mT, **kw):
    kvD = new_kv(mD, **kw)
    kvT = new_kv(mT, **kw)
    return E.KVRole(kvD, "drafter"), E.KVRole(kvT, "target")


def mdtype(m):
    """the dtype that sets the tolerances (FlexAR amp counts as bf16)."""
    return m.nominal_dtype if isinstance(m, FX.FXModel) else next(m.parameters()).dtype


def copy_state(dst, src):
    """the cache state of adapter src into dst (same model): self-attention K/V and the conditioning buffers."""
    dst.k.copy_(src.k)
    dst.v.copy_(src.v)
    for nm in ("cond_rows", "xk", "xv", "xmask"):
        if hasattr(src, nm):
            getattr(dst, nm).copy_(getattr(src, nm))


def tol_tv(dtype):
    return {torch.float64: 1e-10, torch.float32: 1e-4}.get(dtype)       # None: report only (bf16 / fp16)


class Acc:
    """law comparison accumulator: per-row TV (kept for quantiles), max |d|, max |d log p| on p > 1e-12."""

    def __init__(self):
        self.tv, self.max_abs, self.max_dlog = [], 0.0, 0.0

    def add(self, x, y):
        V = x.shape[-1]
        x, y = x.double().reshape(-1, V), y.double().reshape(-1, V)
        d = (x - y).abs()
        tv = 0.5 * d.sum(-1)
        self.tv.append(tv.cpu())
        self.max_abs = max(self.max_abs, d.max().item())
        msk = (x > 1e-12) & (y > 1e-12)
        if msk.any():
            self.max_dlog = max(self.max_dlog, (x[msk].log() - y[msk].log()).abs().max().item())
        return tv

    def summary(self):
        if not self.tv:
            return dict(rows=0)
        t = torch.cat(self.tv)
        q = torch.quantile(t, torch.tensor([0.5, 0.99], dtype=t.dtype)).tolist() if t.numel() > 1 else [t.item()] * 2
        return dict(rows=int(t.numel()), max_abs=self.max_abs, max_tv=t.max().item(), mean_tv=t.mean().item(),
                    median_tv=q[0], p99_tv=q[1], max_dlog=self.max_dlog)


def cmp_laws(x, y):
    A = Acc()
    A.add(x, y)
    return A.summary()


def worst(acc, new):
    for k, v in new.items():
        if k != "rows":
            acc[k] = max(acc.get(k, 0.0), v)
    acc["rows"] = acc.get("rows", 0) + new.get("rows", 0)
    return acc


def within(tv, tol):
    """True / False against the tolerance, None (report only) without one."""
    return None if tol is None else bool(tv <= tol)


def all_ok(*xs):
    """combine part results: False if any False, None if all None, else True."""
    if any(x is False for x in xs):
        return False
    if all(x is None for x in xs):
        return None
    return True


# ------------------------------------------------------------------------------------------------ helpers
def commit_prefix(role, h, g, max_chunk=7, upto=None):
    """commit slots 0..upto-1 (class, h[0], ..., h[upto-2]; default upto = n = len(h): the state of a role at round
    start, one pending token; upto = n - 1: two pending tokens, as the drafter after an all-accepted round) through
    causal chunks of random sizes 1..max_chunk."""
    kv = role.kv
    n = h.numel() if upto is None else int(upto)
    c = 0
    while c < n:
        t = min(int(torch.randint(1, max_chunk + 1, (1,), generator=g)), n - c)
        tok = torch.cat([h.new_zeros(1), h[:c + t - 1]])[c:c + t] if c == 0 else h[c - 1:c - 1 + t]
        sl = kv.ar[c:c + t]
        kv.append_chunk(tok, sl, sl, c, kv.causal_region(t), causal=True, out_from=t - 1, key=None)
        c += t
    kv.set_committed(n)


def ar_laws(kv, toks, c_from):
    """the AR path (run_ar_kv's chunk: one token per step at its own slot / position, key ('pend', 1)) from
    kv.c == c_from: feeds positions c_from .. len(toks) (position 0 = the class token, position j = toks[j - 1]) and
    returns their laws [len(toks) + 1 - c_from, V]."""
    if kv.c != c_from:
        raise RuntimeError(f"ar_laws: c = {kv.c} != {c_from}")
    one = kv.causal_region(1)
    out = []
    for j in range(c_from, int(toks.numel()) + 1):
        tok = toks.new_zeros(1) if j == 0 else toks[j - 1:j]
        sl = kv.ar[j:j + 1]
        out.append(kv.append_chunk(tok, sl, sl, j, one, causal=True, out_from=0, key=("pend", 1))[0])
        kv.set_committed(j + 1)
    return torch.stack(out)


def random_paths(Ks, V, g, dev):
    paths = torch.zeros((1, 0), dtype=torch.long)
    level = [paths]
    for K in Ks:
        ch = torch.randint(0, V, (paths.shape[0], K), generator=g)
        paths = torch.cat([paths.repeat_interleave(K, 0), ch.reshape(-1, 1)], 1)
        level.append(paths)
    return [p.to(dev) for p in level]


# ------------------------------------------------------------------------------------------------ parts
def part_logits(a, mD, mT, refD, refT, labels, out):
    dev = torch.device(a.device)
    D, T = kv_pair(mD, mT, **a.kvkw)
    N, V = T.N, T.V
    g = torch.Generator().manual_seed(SEED0)
    ns = sorted({0, 1, 2, 9, N // 2, N - 6, N - 4, N - 2, N - 1}) if not a.smoke else [0, 5]
    if a.model == "real" and not a.smoke:
        ns = REAL_NS[a.family]["logits"]
    trees = (a.trees or TREES) if not a.smoke else [(2, 2, 1, 1)]
    w_t, w_d, cases = Acc(), Acc(), 0
    for lab in labels[:1 if a.smoke else 2]:
        for n0 in ns:
            for tr in trees:
                d = min(len(tr), N - n0 - 1)
                if d < 0:
                    continue
                Ks = tuple(tr[:d])
                h = torch.randint(0, V, (n0,), generator=g).to(dev)
                T.start(lab)
                D.start(lab)
                commit_prefix(T, h, g)
                two = n0 >= 1 and cases % 2 == 1                   # drafter with two pending tokens every other case
                commit_prefix(D, h, g, upto=n0 - 1 if two else None)
                lp = random_paths(Ks, V, g, dev)
                st = E.structure(Ks, dev) if d >= 1 else None
                T._ctx = D._ctx = (n0, Ks, st)
                for l in range(d):                                 # drafter levels as tree._draft calls them
                    seqs = torch.cat([h[None].expand(lp[l].shape[0], n0), lp[l]], 1)
                    q_kv = D.dists(seqs, lab, from_pos=n0 + l)
                    q_ref = refD.dists(seqs, lab, from_pos=n0 + l)
                    w_d.add(q_kv, q_ref)
                seqs = torch.cat([h[None].expand(lp[d].shape[0], n0), lp[d]], 1)
                P_kv = T.dists(seqs, lab, from_pos=n0)
                P_ref = refT.dists(seqs, lab, from_pos=n0)
                w_t.add(P_kv, P_ref)
                T._ctx = D._ctx = None
                cases += 1
    # AR laws
    n_ar = min(N, 24 if a.smoke else (N if a.model == "tiny" else 64))
    toks, info = E.run_ar_kv(T.kv, labels[0], n_tokens=n_ar, seed=5, return_laws=True)
    ref = refT.dists(toks[None, :n_ar - 1], labels[0], from_pos=0)[0]
    w_ar = cmp_laws(info["laws"], ref)
    tol = tol_tv(mdtype(mT))
    st_t, st_d = w_t.summary(), w_d.summary()
    ok = all_ok(within(st_t.get("max_tv", 0.0), tol), within(st_d.get("max_tv", 0.0), tol),
                within(w_ar.get("max_tv", 0.0), tol))
    out["logits"] = dict(cases=cases, target=st_t, drafter=st_d, ar=w_ar, tol_tv=tol, ok=ok,
                         dtype=str(mdtype(mT)))
    return ok


def _cmp_rounds(ra, rb):
    """first round where tokens / flags / acc_children differ (None if identical) and node diffs."""
    nd = {}
    for r, (x, y) in enumerate(zip(ra, rb)):
        if x["tokens"] != y["tokens"] or x["flags"] != y["flags"] or x["acc_children"] != y["acc_children"]:
            return r, nd
        for u, v in zip(x["nodes"], y["nodes"]):
            for k in ("beta", "kl"):
                if u.get(k) is not None and v.get(k) is not None:
                    nd[k] = max(nd.get(k, 0.0), abs(float(u[k]) - float(v[k])))
    if len(ra) != len(rb):
        return min(len(ra), len(rb)), nd
    return None, nd


class RecRNG(TR.TorchRNG):
    """tree.TorchRNG (same uniform stream, same computations, same draws) that logs every choice point with what is
    needed to classify a token mismatch: bernoulli
    (threshold a, uniform u), categorical (u, drawn index, the weights w as CPU float64), children (uniforms u [n, K],
    drawn indices, the law rows Q as CPU float64).  Its class name is not 'TorchRNG', so round_gpu would NOT predraw:
    use it with round_mode='sequential' only.  Memory: one CPU float64 copy of every drafter law row of a generation
    (FlexAR 382M -> 3B, N = 48, (4,2,1,1): ~0.2 GB per run)."""

    def __init__(self, seed):
        super().__init__(seed)
        self.log = []
        self.round = 0

    def bernoulli(self, a_):
        u = float(torch.rand((), dtype=F64, generator=self.g))
        out = u < a_
        self.log.append(dict(r=self.round, t="bern", a=float(a_), u=u, out=bool(out)))
        return out

    def categorical(self, w):
        c = torch.cumsum(w.to(F64), 0)
        u = float(torch.rand((), dtype=F64, generator=self.g))
        idx = int(torch.searchsorted(c, c[-1:] * u, right=True).clamp(max=c.numel() - 1))
        self.log.append(dict(r=self.round, t="cat", u=u, out=idx, w=w.detach().to("cpu", F64)))
        return idx

    def children(self, Q, K):
        c = torch.cumsum(Q.to(F64), -1)
        u = torch.rand(Q.shape[0], K, dtype=F64, generator=self.g)
        ud = u.pin_memory().to(c.device, non_blocking=True) if c.is_cuda else u.to(c.device)
        idx = torch.searchsorted(c.contiguous(), (ud * c[:, -1:]).contiguous(), right=True).clamp(max=Q.shape[-1] - 1)
        self.log.append(dict(r=self.round, t="ch", u=u.clone(), out=idx.cpu().tolist(), w=Q.detach().to("cpu", F64)))
        return idx


def _flip_at_step(wa, wb, u, ia, ib):
    """one draw with the same uniform u from the weight rows wa (ref) and wb (kv) gave indices ia != ib (identical
    histories).  The flip is explained by the CDF step s = min(ia, ib) lying on different sides of the drawn point in
    the two engines (the same float64 arithmetic as the draw: x = u * c[-1], index = #(c <= x)); returns the step,
    whether it crossed, the normalised CDF gap at s, the distance of the point to the step, the row TV (normalised
    laws) and half the L1 distance of the raw weights."""
    ca, cb = torch.cumsum(wa, 0), torch.cumsum(wb, 0)
    xa, xb = u * float(ca[-1]), u * float(cb[-1])
    s = min(ia, ib)
    crossed = (float(ca[s]) <= xa) != (float(cb[s]) <= xb)
    Fa, Fb = float(ca[s]) / float(ca[-1]), float(cb[s]) / float(cb[-1])
    tv = 0.5 * float((wa / ca[-1] - wb / cb[-1]).abs().sum())
    return dict(step=s, ref_index=ia, kv_index=ib, crossed=bool(crossed), cdf_gap=abs(Fa - Fb),
                dist_to_step=min(abs(u - Fa), abs(u - Fb)), row_tv=tv,
                row_half_l1_raw=0.5 * float((wa - wb).abs().sum()), mass_ref=float(ca[-1]), mass_kv=float(cb[-1]))


def classify_flip(refD, refT, D, T, lab, tr, kind, seed, N, tol):
    """rerun a mismatching configuration in sequential mode with RecRNG on both engines and classify the first choice
    point whose outcome differs (the old rule 'the point is within tol of a CDF step on both
    engines' hardly discriminates on flat V = 64000 laws, where a random point is within 1e-4 of a step about half the
    time).  The histories up to that point are identical by construction, so the decision is explained by rounding iff
    the INPUTS of the draw agree to rounding: rounding=True iff
      children:    the step s = min(i_ref, i_kv) crossed the drawn point (sanity) and the TV between the two engines'
                   law rows of that node is <= tol (the law tolerance; a bug in the KV law shows up as a larger TV);
      categorical: crossed and half the L1 distance of the raw weight rows (target law or residual, probability
                   scale) is <= 10 tol (residuals are computed from p and q and the plan);
      bernoulli:   u lies between a_ref and a_kv and |a_ref - a_kv| <= 10 tol (unchanged).
    Anything else (different choice point types, no flip in the rerun, larger input differences) is unexplained, i.e.
    a candidate bug."""
    logs = []
    for run in ("ref", "kv"):
        rng = RecRNG(SEED0 + seed)

        def prog(h, rounds, r=rng):
            r.round = len(rounds)
        if run == "ref":
            TR.generate(refD, refT, lab, tr, kind, rng, n_tokens=N, node_logs=False, round_mode="sequential",
                        progress=prog)
        else:
            E.generate_kv(D, T, lab, tr, kind, rng, n_tokens=N, node_logs=False, round_mode="sequential",
                          progress=prog)
        logs.append(rng.log)
    la, lb = logs
    del logs
    i = next((j for j, (x, y) in enumerate(zip(la, lb)) if x["t"] != y["t"] or x["out"] != y["out"]), None)
    if i is None:
        return dict(kind="no differing choice point in the sequential rerun" if len(la) == len(lb) else
                    "different number of choice points", rounding=False)
    x, y = la[i], lb[i]
    res = dict(point=i, round=x["r"], type=x["t"], rule="v2 (inputs of the draw agree to rounding)")
    if x["t"] != y["t"]:
        res.update(kind="different choice point types", ref_type=x["t"], kv_type=y["t"], rounding=False)
    elif x["t"] == "bern":
        diff_a = abs(x["a"] - y["a"])
        between = min(x["a"], y["a"]) <= x["u"] < max(x["a"], y["a"])
        res.update(kind="bernoulli threshold", a_ref=x["a"], a_kv=y["a"], u=x["u"], d_a=diff_a,
                   rounding=bool(between and x["u"] == y["u"] and diff_a <= 10 * tol))
    elif x["t"] == "cat":
        st = _flip_at_step(x["w"], y["w"], x["u"], x["out"], y["out"])
        res.update(kind="CDF step (categorical)", u=x["u"], **st,
                   rounding=bool(st["crossed"] and x["u"] == y["u"] and st["row_half_l1_raw"] <= 10 * tol))
    else:                                      # every differing draw of this children call must be explained
        flips = []
        for j, (ra, rb) in enumerate(zip(x["out"], y["out"])):
            for k, (p, q) in enumerate(zip(ra, rb)):
                if p != q:
                    st = _flip_at_step(x["w"][j], y["w"][j], float(x["u"][j, k]), p, q)
                    flips.append(dict(st, node_row=j, draw=k, u=float(x["u"][j, k])))
        good = [f["crossed"] and f["row_tv"] <= tol for f in flips]
        worst = max(flips, key=lambda f: f["row_tv"])
        res.update(kind="CDF step (children draw)", n_differing_draws=len(flips), **worst,
                   rounding=bool(all(good) and torch.equal(x["u"], y["u"])))
    return res


def part_generate(a, mD, mT, refD, refT, labels, out):
    dev = torch.device(a.device)
    D, T = kv_pair(mD, mT, **a.kvkw)
    N = a.n_tokens or (T.N if a.model == "tiny" else 48)
    kinds = (a.kinds or KINDS) if not a.smoke else ["specinfer", "tilt-mcsd:1"]
    trees = (a.trees or TREES) if not a.smoke else [(1, 1, 1, 1), (4, 2, 1, 1)]
    seeds = range(a.seeds) if not a.smoke else range(1)
    modes = ["sequential"] + (["batched"] if dev.type == "cuda" else [])
    report_only = tol_tv(mdtype(mT)) is None
    rows, ok = [], True
    for kind in kinds:
        for tr in trees:
            for sd in seeds:
                for mode in modes:
                    lab = labels[sd % len(labels)]
                    t0 = time.perf_counter()
                    ha, ra = TR.generate(refD, refT, lab, tr, kind, TR.TorchRNG(SEED0 + sd), n_tokens=N,
                                         node_logs=True, round_mode=mode)
                    t1 = time.perf_counter()
                    hb, rb = E.generate_kv(D, T, lab, tr, kind, TR.TorchRNG(SEED0 + sd), n_tokens=N, node_logs=True,
                                           round_mode=mode)
                    t2 = time.perf_counter()
                    same = ha.tolist() == hb.tolist()
                    first, nd = _cmp_rounds(ra, rb)
                    row = dict(kind=kind, tree=list(tr), seed=sd, mode=mode, N=N, identical=same and first is None,
                               rounds=len(ra), first_diff_round=first, node_dmax=nd, ref_s=t1 - t0, kv_s=t2 - t1,
                               tau=N / max(len(ra), 1))
                    if first is not None:
                        row["ref_round"] = {k: ra[first][k] for k in ("n0", "tokens", "flags", "acc_children")}
                        row["kv_round"] = {k: rb[first][k] for k in ("n0", "tokens", "flags", "acc_children")}
                        if not report_only:                        # classify: rounding flip or bug?
                            fl = classify_flip(refD, refT, D, T, lab, tr, kind, sd, N, tol_tv(mdtype(mT)))
                            fl["round_le_first_diff"] = fl.get("round") is not None and fl["round"] <= first
                            fl["rounding"] = bool(fl["rounding"] and fl["round_le_first_diff"])
                            row["flip"] = fl
                            ok = ok and fl["rounding"]
                    rows.append(row)
                    fl = row.get("flip")
                    print(f"  generate {kind:16s} {tr} seed {sd} {mode:10s}: identical={row['identical']} "
                          f"rounds {len(ra)} first_diff {first} node_dmax {nd}"
                          + (f" flip {json.dumps(fl, default=str)}" if fl else ""), flush=True)
    ok = None if report_only else ok
    n_flip = sum(1 for r in rows if r.get("flip", {}).get("rounding"))
    out["generate"] = dict(rows=rows, ok=ok, n_identical=sum(r["identical"] for r in rows), n=len(rows),
                           n_rounding_flips=n_flip,
                           n_unexplained=sum(1 for r in rows if not r["identical"] and not report_only
                                             and not r.get("flip", {}).get("rounding")),
                           report_only=report_only,
                           rule="ok iff every mismatch is a rounding flip at a decision boundary (classify_flip)")
    return ok


def part_invariants(a, mD, mT, refD, refT, labels, out):
    dev = torch.device(a.device)
    D, T = kv_pair(mD, mT, **a.kvkw)
    N = a.n_tokens or (T.N if a.model == "tiny" else 48)
    res, ok = {}, True
    tol = tol_tv(mdtype(mT))
    kv_tol = {torch.float64: 1e-9, torch.float32: 1e-3}.get(mdtype(mT))           # relative K/V difference; None: report
    tr = (4, 2, 1, 1) if not a.smoke else (2, 2, 1, 1)
    for kind in (["specinfer", "tilt-mcsd:1"] if not a.smoke else ["specinfer"]):
        h, rounds = E.generate_kv(D, T, labels[0], tr, kind, TR.TorchRNG(SEED0 + 7), n_tokens=N)
        # c bookkeeping: after each round the target holds all committed tokens but the last
        cum, bad = 0, 0
        for r in rounds:
            cum += len(r["tokens"])
            cT = r["kv_c"][1]
            if cT != cum:
                bad += 1
        # committed slots vs a fresh adapter fed the committed tokens in one causal chunk
        for role, m in (("target", mT), ("drafter", mD)):
            kv = (T if role == "target" else D).kv
            c = kv.c
            fresh = new_kv(m, **a.kvkw)
            fresh.reset(labels[0])
            tok = torch.cat([h.new_zeros(1), h[:c - 1]])
            sl = fresh.ar[:c]
            fresh.append_chunk(tok, sl, sl, 0, fresh.causal_region(c), causal=True, out_from=c - 1, key=None)
            dk = (kv.k[:, :, :, :c] - fresh.k[:, :, :, :c]).abs().max().item()
            dv = (kv.v[:, :, :, :c] - fresh.v[:, :, :, :c]).abs().max().item()
            scale = max(fresh.k[:, :, :, :c].abs().max().item(), fresh.v[:, :, :, :c].abs().max().item(), 1e-30)
            res[f"{kind}/{role}"] = dict(c=c, max_dk=dk, max_dv=dv, rel=max(dk, dv) / scale)
            if kv_tol is not None:
                ok = ok and max(dk, dv) / scale <= kv_tol
        res[f"{kind}/c_bookkeeping_bad_rounds"] = bad
        ok = ok and bad == 0
    # stale scratch: garbage after c must not change the next chunk's laws (exact in every dtype: masked keys get
    # weight exactly 0)
    T.start(labels[0])
    g = torch.Generator().manual_seed(SEED0 + 3)
    n0 = min(20, N - 6)
    h = torch.randint(0, T.V, (n0,), generator=g).to(dev)
    commit_prefix(T, h, g)
    Ks = (2, 2, 1)
    st = E.structure(Ks, dev)
    lp = random_paths(Ks, T.V, g, dev)
    seqs = torch.cat([h[None].expand(lp[-1].shape[0], n0), lp[-1]], 1)
    T._ctx = (n0, Ks, st)
    P1 = T.dists(seqs, labels[0], from_pos=n0)
    T.kv.truncate(n0)
    gk = torch.randn(T.kv.k[:, :, :, n0:].shape, generator=g, dtype=torch.float32).to(dev, T.kv.dtype) * 50
    T.kv.k[:, :, :, n0:] = gk
    T.kv.v[:, :, :, n0:] = gk.flip(0)
    P2 = T.dists(seqs, labels[0], from_pos=n0)
    T._ctx = None
    res["stale_scratch_max_abs"] = (P1 - P2).abs().max().item()
    ok = ok and res["stale_scratch_max_abs"] == 0.0
    # truncate + re-append a different tree == a fresh adapter that never saw the first one
    T.kv.truncate(n0)
    lp2 = random_paths(Ks, T.V, g, dev)
    seqs2 = torch.cat([h[None].expand(lp2[-1].shape[0], n0), lp2[-1]], 1)
    T._ctx = (n0, Ks, st)
    P3 = T.dists(seqs2, labels[0], from_pos=n0)
    T._ctx = None
    T2 = E.KVRole(new_kv(mT, **a.kvkw), "target")
    T2.start(labels[0])
    commit_prefix(T2, h, torch.Generator().manual_seed(1))
    T2._ctx = (n0, Ks, st)
    P4 = T2.dists(seqs2, labels[0], from_pos=n0)
    T2._ctx = None
    res["truncate_reappend"] = cmp_laws(P3, P4)
    tr_ok = within(res["truncate_reappend"]["max_tv"], tol)
    ok = ok and tr_ok is not False
    if a.family == "flexar":       # KVFlexAR copies the base state attributes instead of super()
        base = LK.KVLlamaGen(tiny_module(12, dtype=torch.float32, device="cpu"), **a.kvkw)
        missing = sorted(set(vars(base)) - set(vars(T.kv)) - FX.KVFlexAR.NOT_INHERITED)
        res["attrs_missing_vs_KVLlamaGen"] = missing
        ok = ok and not missing
    res["report_only"] = ["committed K/V", "truncate_reappend"] if tol is None else []
    res["ok"] = ok
    out["invariants"] = res
    return ok


def part_chain(a, mD, mT, refD, refT, labels, out):
    """chain fast path vs explicit masks on the chain: generate_kv tokens and laws (laws compared chunk by chunk with
    the b adapter's caches copied from the a adapter before each chunk)."""
    res = _paired_settings(a, mD, mT, labels, dict(a.kvkw, chain_fast=True), dict(a.kvkw, chain_fast=False),
                           (1, 1, 1, 1))
    out["chain"] = res
    return res["ok"]


def part_split(a, mD, mT, refD, refT, labels, out):
    res = _paired_settings(a, mD, mT, labels, dict(a.kvkw, attn="sdpa"), dict(a.kvkw, attn="split"), (4, 2, 1, 1))
    res["flash_lse_branch"] = bool(a.device != "cpu" and mdtype(mT) in LOW)
    out["split"] = res
    return res["ok"]


def part_graphs(a, mD, mT, refD, refT, labels, out):
    if a.device == "cpu":
        out["graphs"] = dict(skipped="CPU")
        return None
    res = {}
    for nm, b in (("whole_buffer", 0), (f"bucket{a.bucket}", a.bucket)):
        res[nm] = _paired_settings(a, mD, mT, labels, dict(a.kvkw, graphs=False),
                                   dict(a.kvkw, graphs=True, graph_bucket=b, strict_graphs=True), (4, 2, 1, 1),
                                   also_chain=True)
    res["ok"] = all_ok(*(r["ok"] for r in res.values()))
    out["graphs"] = res
    return res["ok"]


def _paired_settings(a, mD, mT, labels, kw_a, kw_b, tr, also_chain=False):
    """generate_kv under settings a and b with the same seed: tokens identical?  Plus chunk-wise laws: every chunk of
    the a run is replayed on b adapters whose caches are first copied from the a adapters (so each chunk is compared
    on identical inputs)."""
    N = a.n_tokens or (mT.N if a.model == "tiny" else 48)
    trees = [tr] + ([(1, 1, 1, 1)] if also_chain and tr != (1, 1, 1, 1) else [])
    rows, w = [], Acc()
    tol = tol_tv(mdtype(mT))
    for t in trees:
        Da, Ta = kv_pair(mD, mT, **kw_a)
        Db, Tb = kv_pair(mD, mT, **kw_b)
        n_chunks = [0]
        orig = LK.KVLlamaGen.append_chunk

        def spy(self, *args, **kw):
            if self in (Da.kv, Ta.kv):
                other = Tb.kv if self is Ta.kv else Db.kv
                copy_state(other, self)                     # k, v and cond_rows (LlamaGen) / text K/V + mask (FlexAR)
                r = orig(self, *args, **kw)
                r2 = orig(other, *args, **kw)
                w.add(r, r2)
                n_chunks[0] += 1
                return r
            return orig(self, *args, **kw)
        LK.KVLlamaGen.append_chunk = spy
        try:
            ha, _ = E.generate_kv(Da, Ta, labels[0], t, "specinfer", TR.TorchRNG(SEED0 + 9), n_tokens=N)
        finally:
            LK.KVLlamaGen.append_chunk = orig
        hb, _ = E.generate_kv(Db, Tb, labels[0], t, "specinfer", TR.TorchRNG(SEED0 + 9), n_tokens=N)
        rows.append(dict(tree=list(t), identical=ha.tolist() == hb.tolist(), chunks=n_chunks[0]))
    laws = w.summary()
    ok = within(laws.get("max_tv", 0.0), tol)
    return dict(rows=rows, laws=laws, tol_tv=tol, ok=ok, tokens_identical=all(r["identical"] for r in rows))


def part_chunkshape(a, mD, mT, refD, refT, labels, out):
    """(ii): tree-chunk laws of the target vs the AR path on the same tokens, same engine and dtype."""
    dev = torch.device(a.device)
    D, T = kv_pair(mD, mT, **a.kvkw)
    A = new_kv(mT, **a.kvkw)
    N, V = T.N, T.V
    g = torch.Generator().manual_seed(SEED0 + 11)
    if a.smoke:
        ns, trees = [0, 7], [(4, 2, 1, 1)]
    elif a.model == "real":
        ns, trees = REAL_NS[a.family]["chunkshape"], [(4, 2, 1, 1), (1, 1, 1, 1)]
    else:
        ns, trees = [0, 1, 9, N // 2, N - 5, N - 2], [(4, 2, 1, 1), (1, 1, 1, 1), (3, 1, 2)]
    lab = labels[0]
    acc, by_level, cases = Acc(), {}, 0
    for n0 in ns:
        h = torch.randint(0, V, (n0,), generator=g).to(dev)
        A.reset(lab)
        base = ar_laws(A, h, 0)                                     # positions 0..n0 (AR path)
        for tr in trees:
            d = min(len(tr), N - n0 - 1)
            if d < 1:
                continue
            Ks = tuple(tr[:d])
            T.start(lab)
            commit_prefix(T, h, g)
            lp = random_paths(Ks, V, g, dev)
            st = E.structure(Ks, dev)
            seqs = torch.cat([h[None].expand(lp[d].shape[0], n0), lp[d]], 1)
            T._ctx = (n0, Ks, st)
            P = T.dists(seqs, lab, from_pos=n0)                     # [n_leaves, d + 1, V]
            T._ctx = None
            j = st.nl[d] - 1                                        # the last leaf (non-trivial slots)
            A.set_committed(n0 + 1)
            rest = ar_laws(A, torch.cat([h, lp[d][j]]), n0 + 1)     # positions n0 + 1 .. n0 + d
            ar = torch.cat([base[-1:], rest])                       # [d + 1, V]
            tv = acc.add(P[j], ar)
            for l in range(d + 1):
                by_level[l] = max(by_level.get(l, 0.0), float(tv[l]))
            cases += 1
    tol = tol_tv(mdtype(mT))
    s = acc.summary()
    ok = within(s.get("max_tv", 0.0), tol)
    out["chunkshape"] = dict(cases=cases, laws=s, max_tv_by_level=by_level, tol_tv=tol, ok=ok, dtype=str(mdtype(mT)))
    return ok


def part_precision(a, mD, mT, refD, refT, labels, out):
    """(iv): bf16 / fp16 engine vs a higher-precision copy of the same weights, AR path, per position."""
    if mdtype(mT) not in LOW:
        out["precision"] = dict(skipped=f"dtype {mdtype(mT)} (runs only for bf16 / fp16)")
        return None
    dev = torch.device(a.device)
    if a.family == "flexar":
        if a.model == "tiny":
            mD32, mT32 = a._tiny32
            hT, hD = mT32.copy("fp64", dev), mD32.copy("fp64", dev)
        else:
            W.strict_fp32()
            ms = a._fx_masters
            hT = ms[a.target].copy("fp32", dev)
            hD = hT if a.drafter == a.target else ms[a.drafter].copy("fp32", dev)
    elif a.model == "tiny":
        mD32, mT32 = a._tiny32
        hT = cast_module(mT32, F64, dev)
        hD = cast_module(mD32, F64, dev)
    else:
        W.strict_fp32()
        hT = LK.load_module(a.target, None, dev, torch.float32)
        hD = hT if a.drafter == a.target else LK.load_module(a.drafter, None, dev, torch.float32)
    kvT_hi = new_kv(hT, **a.kvkw)
    n_tok = min(a.precision_tokens or kvT_hi.N, kvT_hi.N) if not a.smoke else 16
    res = dict(hi_dtype=str(mdtype(hT)), lo_dtype=str(mdtype(mT)), tokens=n_tok)
    for lab in labels[:1]:
        toks, _ = E.run_ar_kv(kvT_hi, lab, n_tokens=n_tok, seed=SEED0 + 13)
        toks = toks[:n_tok - 1]                                    # laws of positions 0 .. n_tok - 1
        for role, mlo, mhi in (("target", mT, hT), ("drafter", mD, hD)):
            lo, hi = new_kv(mlo, **a.kvkw), new_kv(mhi, **a.kvkw)
            lo.reset(lab)
            hi.reset(lab)
            Llo, Lhi = ar_laws(lo, toks, 0), ar_laws(hi, toks, 0)
            acc = Acc()
            tv = acc.add(Llo, Lhi)
            res[role] = dict(acc.summary(), tv_per_position=[round(float(x), 8) for x in tv])
            del Llo, Lhi
    out["precision"] = res
    return None


def part_prewarm(a, mD, mT, refD, refT, labels, out):
    """every graph key used is planned (keys_seen <= prewarm_plan); CUDA: no capture after prewarm_graphs."""
    dev = torch.device(a.device)
    N = a.n_tokens or (mT.N if a.model == "tiny" else 48)
    trees = (a.trees or TREES) if not a.smoke else [(4, 2, 1, 1), (1, 1, 1, 1)]
    kinds = ["specinfer", "tilt-mcsd:1"] if not a.smoke else ["specinfer"]
    seeds = range(a.seeds) if not a.smoke else range(1)
    res = {}
    D, T = kv_pair(mD, mT, **dict(a.kvkw, graph_bucket=a.bucket))
    for kind in kinds:
        for tr in trees:
            for sd in seeds:
                E.generate_kv(D, T, labels[sd % len(labels)], tr, kind, TR.TorchRNG(SEED0 + 20 + sd), n_tokens=N)
    E.run_ar_kv(T.kv, labels[0], n_tokens=N, seed=3)
    plan = E.prewarm_plan(D, T, trees, N, ar=True)
    seen = {("D", k) for k in D.kv.keys_seen} | {("T", k) for k in T.kv.keys_seen}
    missing = sorted(map(str, seen - set(plan)))
    res["plan"] = dict(keys=len(plan), seen=len(seen), unused_planned=len(set(plan) - seen), missing=missing[:20],
                       n_missing=len(missing), bucket=a.bucket, N=N)
    ok = not missing
    if dev.type == "cuda":
        Dg, Tg = kv_pair(mD, mT, **dict(a.kvkw, graph_bucket=a.bucket, graphs=True, strict_graphs=True))
        pw = E.prewarm_graphs(Dg, Tg, trees, N=N, ar=True,
                              **(dict(label=labels[0]) if a.family == "flexar" else {}))
        c0 = Dg.kv.stats["captures"] + Tg.kv.stats["captures"]
        for kind in kinds:
            for tr in trees:
                E.generate_kv(Dg, Tg, labels[0], tr, kind, TR.TorchRNG(SEED0 + 30), n_tokens=N)
        E.run_ar_kv(Tg.kv, labels[0], n_tokens=N, seed=4)
        extra = Dg.kv.stats["captures"] + Tg.kv.stats["captures"] - c0
        res["graphs"] = dict(prewarm=pw, captures_after_prewarm=extra)
        ok = ok and extra == 0 and pw["capture_failures"] == 0
    res["ok"] = ok
    out["prewarm"] = res
    return ok


BLOCK_FRAC = 0.02                                  # part blocks: max fraction of elements that may differ at all
BLOCK_REL = {torch.float64: 1e-6, torch.float32: 1e-5}   # ... or max |d| / max |ref| (fp64: the norms run in fp32)


def _cmp_stage(stages, name, x, y):
    """worst-case comparison of the adapter's x with the official y (same shape): max |d|, relative, fraction !=."""
    if tuple(x.shape) != tuple(y.shape):
        raise RuntimeError(f"stage {name}: shapes {tuple(x.shape)} vs {tuple(y.shape)}")
    d = (x.double() - y.double()).abs()
    e = dict(max_abs=d.max().item(), rel=(d.max() / y.double().abs().max().clamp_min(1e-30)).item(),
             frac_neq=(x != y).double().mean().item(), dtype=str(x.dtype).replace("torch.", ""),
             ref_dtype=str(y.dtype).replace("torch.", ""))
    w = stages.get(name)
    if w is None or e["frac_neq"] > w["frac_neq"] or e["rel"] > w["rel"]:
        stages[name] = dict(e, n=(w or {}).get("n", 0) + 1)
    else:
        w["n"] += 1


def part_blocks(a, mD, mT, refD, refT, labels, out):
    """ FlexAR only, op-level identity of the adapter's
    per-token forward with the official modules, every stage on IDENTICAL inputs (no error propagation): one
    cache-free official forward of the reference (CacheFreeFX.logits at its precision; amp: under autocast) on a random
    prefix of n tokens with SDPA forced to the math kernel; forward hooks capture the input and output of every
    DecoderBlock and of the head linear.  The adapter (sdpa_backend='math', fresh cache, reset(prompt)) recomputes the
    embedding of positions 0..n (vs the input of block 0), every block li from block li's captured input (one chunk of
    the n + 1 positions at slots 0..n, causal: the engine's chain chunk at P = 0), the post-trunk norm and the head
    from the captured last hidden state.  Per stage: max |d|, max |d| / max |ref|, fraction of elements not bitwise
    equal.  ok iff every stage has frac_neq <= BLOCK_FRAC or (fp32 / fp64) rel <= BLOCK_REL.  A missing / extra cast
    (e.g. a linear in fp32 where autocast runs bf16) changes nearly every element (frac_neq ~ 1); identical ops give
    0 up to rare GEMM-order ulps.  Both models (target, drafter)."""
    if a.family != "flexar":
        out["blocks"] = dict(skipped="FlexAR only")
        return None
    if LK._sdpa_kernel is None:
        out["blocks"] = dict(skipped="no torch.nn.attention.sdpa_kernel")
        return None
    dev = torch.device(a.device)
    g = torch.Generator().manual_seed(SEED0 + 23)
    N = mT.N
    ns = [0, 5] if a.smoke else ([0, 1, 37, N - 1] if a.model == "real" else [0, 1, 9, N - 1])
    res, ok = {}, True
    rel_tol = BLOCK_REL.get(mdtype(mT))
    for role, m, ref in (("target", mT, refT), ("drafter", mD, refD)):
        if role == "drafter" and m is mT:
            continue
        kv = new_kv(m, sdpa_backend="math")
        img = m.img
        stages = {}
        for ci, n in enumerate(ns):
            lab = labels[ci % len(labels)]
            h = torch.randint(0, kv.V, (n,), generator=g).to(dev)
            cap, hooks = {}, []
            for li, blk in enumerate(img.trunk.blocks):
                hooks.append(blk.register_forward_hook(
                    lambda mod, args, kw, o, li=li: cap.__setitem__(
                        li, ((args[0] if args else kw["tokens"]).detach().clone(), o.detach().clone())),
                    with_kwargs=True))
            hooks.append(img.head.linear.register_forward_hook(
                lambda mod, args, o: cap.__setitem__("head", (args[0].detach().clone(), o.detach().clone()))))
            try:
                with LK._sdpa_kernel([LK._SDPB.MATH]):
                    ref.logits(h[None], lab)
            finally:
                for hk in hooks:
                    hk.remove()
            T_ = n + 1
            kv.reset(lab)
            tok = torch.cat([h.new_zeros(1), h])                    # position 0 = SOS (token unused), j = h[j - 1]
            pos = kv.ar[:T_]
            att = ("none", 1) if T_ == 1 else ("clr", T_, T_)
            with kv._backend():
                _cmp_stage(stages, "embed", kv._embed(tok, pos), cap[0][0])
                for li, blk in enumerate(kv.blocks):
                    _cmp_stage(stages, "blocks", kv._block(li, blk, cap[li][0], pos, att), cap[li][1])
                xl = cap[len(kv.blocks) - 1][1]
                hn = kv.post_norm(xl)
                _cmp_stage(stages, "post_norm", hn, cap["head"][0])
                _cmp_stage(stages, "head", kv.head_linear(hn.to(kv.mm_dtype)), cap["head"][1])
            del cap
        good = {k: bool(v["frac_neq"] <= BLOCK_FRAC or (rel_tol is not None and v["rel"] <= rel_tol))
                for k, v in stages.items()}
        res[role] = dict(stages=stages, ok=good, size=m.size, prec=m.prec)
        ok = ok and all(good.values())
    res.update(ns=ns, frac_limit=BLOCK_FRAC, rel_limit=rel_tol, ok=ok, sdpa="math (both sides)")
    out["blocks"] = res
    return ok


def part_flashlse(a, mD, mT, refD, refT, labels, out):
    """ the bf16 flash + LSE branch of attn='split' at the attention level, CUDA only, any model dtype
    (the tensors are bf16 here): (1) the log-sum-exp returned by aten._scaled_dot_product_flash_attention is the
    NATURAL-log LSE of the scaled scores (vs a float64 logsumexp of the same bf16 inputs; a log2 LSE would be off by
    ~0.44 |lse|, i.e. units); (2) the split output (flash prefix + dense masked region, merged by LSE) and the masked
    SDPA output, both bf16, vs a float64 masked softmax reference on the same inputs, for tree regions of (4,2,1,1)
    and chains at several prefix lengths P.  ok iff max |dLSE| <= 1e-2 and err(split) <= 4 err(sdpa) + 1e-3.
    The float64 references are computed on the CPU: torch 2.5.1's CUDA float64 softmax is WRONG for an odd last dim
    in 513..1023 with several rows (it crashed with an illegal memory access for [2, 16, 29, S] on an RTX 4090;
    fp32 / bf16 unaffected), which a first version of this part hit at P = 600."""
    if a.device == "cpu" or not hasattr(torch.ops.aten, "_scaled_dot_product_flash_attention"):
        out["flashlse"] = dict(skipped="CPU or no flash op")
        return None
    dev = torch.device(a.device)
    kv = new_kv(mT, **a.kvkw)
    H, Dh, R = kv.H, kv.Dh, kv.R
    bf = torch.bfloat16
    scale = 1.0 / (Dh ** 0.5)
    g = torch.Generator().manual_seed(SEED0 + 17)
    rows, lse_max, ok = [], 0.0, True
    for Ks in ((4, 2, 1, 1), (1, 1, 1, 1)):
        Rg, _chain, _rel = E.structure(Ks, dev).treg(1)
        T = int(Rg.shape[0])
        for P in (1, 17, 288, 560, 600):
            S = P + T
            q = (torch.randn(R, H, T, Dh, generator=g) * 1.5).to(dev, bf)
            k = (torch.randn(R, H, S, Dh, generator=g) * 1.5).to(dev, bf)
            v = torch.randn(R, H, S, Dh, generator=g).to(dev, bf)
            r = torch.ops.aten._scaled_dot_product_flash_attention(q.contiguous(), k[:, :, :P], v[:, :, :P], 0.0,
                                                                   False, False, scale=scale)
            lse_f = r[1][..., :T].double()
            qc, kc, vc = q.double().cpu(), k.double().cpu(), v.double().cpu()
            lse_ref = torch.logsumexp((qc @ kc[:, :, :P].transpose(-1, -2)) * scale, -1)
            dl = (lse_f.cpu() - lse_ref).abs().max().item()
            radd = torch.zeros(Rg.shape, dtype=bf, device=dev).masked_fill_(~Rg, float("-inf"))
            o_split = LK.KVLlamaGen._split(kv, q, k, v, P, S, radd)
            full = torch.cat([torch.ones(T, P, dtype=torch.bool, device=dev), Rg], 1)
            add = torch.zeros(full.shape, dtype=bf, device=dev).masked_fill_(~full, float("-inf"))
            o_sdpa = F_sdpa(q, k, v, attn_mask=add)
            s64 = (qc @ kc.transpose(-1, -2)) * scale + torch.where(full.cpu(), 0.0, float("-inf")).to(F64)
            o_ref = torch.softmax(s64, -1) @ vc                                  # CPU float64 (see the docstring)
            e_split = (o_split.double().cpu() - o_ref).abs().max().item()
            e_sdpa = (o_sdpa.double().cpu() - o_ref).abs().max().item()
            good = dl <= 1e-2 and e_split <= 4 * e_sdpa + 1e-3
            ok = ok and good
            lse_max = max(lse_max, dl)
            rows.append(dict(Ks=list(Ks), P=P, T=T, lse_max_abs=dl, lse_mean=lse_ref.abs().mean().item(),
                             err_split=e_split, err_sdpa=e_sdpa, ok=good))
    out["flashlse"] = dict(rows=rows, lse_max_abs=lse_max, ok=ok, heads=H, head_dim=Dh)
    return ok


def F_sdpa(q, k, v, attn_mask):
    return torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)


PARTS = dict(logits=part_logits, generate=part_generate, invariants=part_invariants, chain=part_chain,
             split=part_split, graphs=part_graphs, chunkshape=part_chunkshape, precision=part_precision,
             prewarm=part_prewarm, flashlse=part_flashlse, blocks=part_blocks)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--family", choices=sorted(FAMILY_DEFAULTS), default="llamagen")
    ap.add_argument("--model", choices=["tiny", "real"], default="tiny")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default=None, choices=["fp64", "fp32", "bf16", "fp16", "amp"],
                    help="tiny: fp64 (default) | fp32 | bf16 | fp16; real: fp32 (default) | bf16 | fp16; "
                         "flexar also amp (CUDA)")
    ap.add_argument("--drafter", default=None, help="default B (llamagen) / 382M (flexar)")
    ap.add_argument("--target", default=None, help="default L (llamagen) / 3B (flexar)")
    ap.add_argument("--fx-root", default=None, help="flexar: weights root (default kv/flexar_kv.fx_root())")
    ap.add_argument("--parts", default=",".join(PARTS))
    ap.add_argument("--n-tokens", type=int, default=None)
    ap.add_argument("--precision-tokens", type=int, default=None, help="precision part: AR tokens (default N)")
    ap.add_argument("--bucket", type=int, default=None, help="graph width bucket of parts prewarm / graphs "
                                                             "(default 8 tiny, 64 real)")
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--kinds", default=None, help="part generate: comma list of verifier kinds (default KINDS)")
    ap.add_argument("--trees", default=None, help="parts logits / generate / prewarm: trees 'a,b,c;d,e' (default TREES)")
    ap.add_argument("--sdpa-backend", default="auto")
    ap.add_argument("--smoke", action="store_true", help="one tiny case per part (script smoke, NOT verification)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_grad_enabled(False)
    a.drafter = a.drafter or FAMILY_DEFAULTS[a.family][0]
    a.target = a.target or FAMILY_DEFAULTS[a.family][1]
    if a.smoke:
        a.model, a.n_tokens = "tiny", a.n_tokens or 16
    if a.dtype is None:
        a.dtype = "fp64" if a.model == "tiny" else "fp32"
    if a.model == "real" and a.dtype == "fp64":
        raise SystemExit("--model real: --dtype fp32 | bf16 | fp16")
    if a.dtype == "amp" and a.family != "flexar":
        raise SystemExit("--dtype amp exists for --family flexar only")
    if a.dtype == "amp" and a.device == "cpu":
        raise SystemExit("--dtype amp needs --device cuda (its reference runs under CUDA autocast; CPU autocast has "
                         "another op list)")
    a.kinds = [k for k in a.kinds.split(",") if k] if a.kinds else None
    a.trees = [tuple(int(x) for x in t.split(",")) for t in a.trees.split(";") if t] if a.trees else None
    if a.bucket is None:
        a.bucket = 8 if a.model == "tiny" else 64
    a.kvkw = dict(sdpa_backend=a.sdpa_backend)
    t0 = time.time()
    mD, mT, refD, refT, labels = build_models(a)
    out = dict(meta=dict(args={k: v for k, v in vars(a).items() if k not in ("kvkw", "_tiny32", "_fx_masters")},
                         family=a.family,
                         flexar=(FX.source_info([a.drafter, a.target] if a.model == "real" else (), a.fx_root)
                                 if a.family == "flexar" else None),
                         time=time.strftime("%F %T"), torch=torch.__version__, smoke=a.smoke, dtype=str(mdtype(mT)),
                         report_only=tol_tv(mdtype(mT)) is None,
                         note="smoke: one tiny case per part, shows that the script runs; NOT the verification"
                         if a.smoke else ""))
    status = {}
    for p in a.parts.split(","):
        t1 = time.time()
        try:
            status[p] = PARTS[p](a, mD, mT, refD, refT, labels, out)
        except Exception as ex:                                    # noqa: BLE001
            import traceback  # noqa: PLC0415
            status[p] = False
            out[p] = dict(error=repr(ex), traceback=traceback.format_exc())
        out.setdefault(p, {})["secs"] = time.time() - t1
        print(f"part {p}: ok={status[p]} ({time.time() - t1:.1f}s) {json.dumps(_brief(out.get(p)), default=str)}",
              flush=True)
    out["status"] = status
    out["meta"]["secs"] = time.time() - t0
    if a.out:
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1, default=str)
    bad = [p for p, s in status.items() if s is False]
    print("FAILED parts:" if bad else "all checked parts passed (ok=None: reported, not checked)", bad, flush=True)
    sys.exit(1 if bad else 0)


def _brief(x):
    if not isinstance(x, dict):
        return x
    return {k: (_brief(v) if isinstance(v, dict) else v) for k, v in x.items()
            if k not in ("rows", "traceback", "tv_per_position")}


if __name__ == "__main__":
    main()
