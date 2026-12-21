"""KV-cache adapter of ONE LlamaGen c2i model for the static-tree engine (kv/engine.py) and the AR baseline.

Sources.  Weights and every per-token operation are those of our cache-free adapter
lib/sjd/adapters/llamagen.py (a pure-torch copy of the official FoundationVision/LlamaGen @ ce98ec4
autoregressive/models/gpt.py: strict loading of the official state dict, RMSNorm in fp32 then cast, 2D RoPE table in
fp32 with the all-ZERO class row, apply_rotary_emb in fp32 then cast, SwiGLU, logits .float()), built exactly as
wrappers.LlamaGenC2I builds it (adapters.build(..., preset='fid384')), and the official logit processing of that
module (process: z = lu + (lc - lu) * 1.5 in fp32, T = 1, no top-k / top-p), laws = softmax(z.double()).  The KV /
CFG-batch / CUDA-graph design follows the usual static-cache LlamaGen inference code: fixed KV buffers, ONE forward for the two CFG rows [cond; null class], bf16 generator with fp32 probabilities
(here float64 laws, as wrappers.py), static-input CUDA graphs per chunk shape.  New here: arbitrary cache slots and
RoPE positions per chunk token and a per-chunk attention mask (tree attention), commit (move slots) and truncate.

Cache.  k, v: [n_layer, 2 rows, H, S, Dh] in the model dtype, S = ceil16(1 + N + scratch).  Slot j holds sequence
position j: slot 0 = the class token, slot 1 + i = image token i.  The committed prefix is slots [0, c) (attribute c);
slots >= c are scratch (tree tokens of the current round, stale values otherwise; never NaN, so a masked stale key
contributes exactly 0).  The output at position j is the law of image token j (j = 0: after the class token).

append_chunk(tokens [T], slots [T], pos [T], prefix_len P, region [T, W] bool, causal, out_from, key) writes the K/V of
the T chunk tokens at `slots` (contract: slots = the LAST T slots of [P, P + W), i.e. P + W - T .. P + W - 1) and lets
chunk row j attend to every slot < P and to the region slots P + w with region[j, w] True (each row must see itself).
RoPE: freqs_cis[pos] (2D grid position of image token pos - 1; siblings share pos).  Returns float64 laws
[T - out_from, V] of rows out_from..T-1.  Rows at pos == 0 use the class embedding (cond row: class label, uncond row:
null class), all other rows the token embedding.  causal=True declares region = 'each row sees the region up to its
own slot' (a chain); with chain_fast (default) it is run without an explicit mask (T = 1: plain SDPA over [0, P + W),
flash in bf16; T > 1: torch's causal_lower_right bias).

Attention kernels (eager): masked chunks use SDPA with an additive mask over keys [0, ceil16(P + W)) (the padding keys
are masked; bf16 -> memory-efficient kernel).  attn='split' (opt-in, NOT verified on GPU): tree x prefix without a
mask + tree x region dense (>= fp32) with the mask, merged by log-sum-exp.  The prefix part uses flash-attention
(aten._scaled_dot_product_flash_attention, which returns the log-sum-exp, assumed natural log) ONLY for bf16 / fp16
tensors on CUDA; in fp32 / fp64 (and on CPU) it is an explicit softmax in fp32 / fp64, so the flash branch is exercised
only by bf16 / fp16 runs on CUDA (kv/test_kv_engine.py --dtype bf16 --device cuda).
CUDA graphs (graphs=True, opt-in, NOT verified on GPU): one graph per graph key (key, T, W, out_from, width) with
static inputs (tokens, pos, slots, mask [T, width]) attending over the slots [0, width) with an additive mask (no
data-dependent shape).  width = graph_width(P + W): S (graph_bucket = 0, default: the whole buffer, as the official
LlamaGen KV cache does) or min(S, ceil(P + W, graph_bucket)) (graph_bucket = b > 0: one graph
per b-slot bucket of the used length; fewer keys read per step, more graphs).  Captured on first use (2 eager warm-up
runs with the real inputs, which write the same K/V the replay writes again; kv/engine.prewarm_graphs captures every
key a generation can reach before timing); one memory pool per adapter; the output buffer is reused by the next
replay of the same graph, so append_chunk returns a clone unless copy_out=False.  A failed capture raises with
strict_graphs=True; otherwise it warns once, counts stats['capture_failures'] and runs that key eagerly with the
same masked attention.  keys_seen counts every graph key used (also in eager mode and on CPU: kv/test_kv_engine.py
part prewarm checks that prewarm_graphs plans every key a generation uses).

commit(src_slots, start): copy K/V of src slots (device LongTensor [a]) to start .. start + a - 1 in every layer and
row (gather first, so overlapping ranges are safe) and set c = start + a.  set_committed(c) / truncate(c) set c
without moving data (stale slots >= c are harmless, see Cache).  reset(label): class rows for a new image, c = 0;
prefill(label): reset + the class token chunk, returns the law of image token 0, c = 1 (the engine instead feeds
the class token inside its first chunks, as a pending token at position 0).
"""
from __future__ import annotations

import collections
import contextlib
import math
import os
import sys
import warnings

import torch
import torch.nn.functional as F

KV_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(KV_DIR)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import wrappers as W  # noqa: E402  (strict_fp32 and the adapters package, exactly as wrappers.LlamaGenC2I)

F64 = torch.float64
DTYPES = {"bf16": torch.bfloat16, "fp32": torch.float32, "fp16": torch.float16, "fp64": torch.float64}

try:                                                    # torch >= 2.3
    from torch.nn.attention.bias import causal_lower_right as _causal_lower_right
except Exception:                                       # noqa: BLE001
    _causal_lower_right = None
try:
    from torch.nn.attention import SDPBackend as _SDPB
    from torch.nn.attention import sdpa_kernel as _sdpa_kernel
except Exception:                                       # noqa: BLE001
    _SDPB = _sdpa_kernel = None


def _ceil(x, k):
    return (int(x) + k - 1) // k * k


def _apply_rotary_emb():
    A = W._adapters()
    from adapters.common import apply_rotary_emb  # noqa: PLC0415  (same function as the cache-free adapter)
    return A, apply_rotary_emb


_A, apply_rotary_emb = _apply_rotary_emb()


def weights_path(size, wdir=None):
    wd = wdir or os.environ.get("LLAMAGEN_WEIGHTS", os.path.join(os.path.dirname(ROOT), "checkpoints", "llamagen"))
    return os.path.join(wd, f"c2i_{size}_384.pt")


def load_module(size, weights=None, device="cpu", dtype=torch.bfloat16):
    """the adapter module (lib/sjd/adapters/llamagen.LlamaGenC2I) built exactly as wrappers.LlamaGenC2I builds it
    (preset fid384, grid 24, strict loading), in `dtype`; the module's own block-causal cache is freed (not used)."""
    W.strict_fp32()
    m = _A.build("llamagen", weights or weights_path(size), preset="fid384", device=torch.device(device), dtype=dtype,
                 size=size, grid=24)
    m.eval()
    assert (m.V, m.N, m.Tc, m.rows) == (16384, 576, 1, 2), (m.V, m.N, m.Tc, m.rows)
    m.cache_k = m.cache_v = None
    if torch.device(device).type == "cuda":
        torch.cuda.empty_cache()
    return m


class KVLlamaGen:
    """KV cache + chunk forward of one adapter module m (module docstring).  Several KVLlamaGen may share one m (e.g.
    drafter and target of the same size): each has its own cache."""

    def __init__(self, m, scratch=64, attn="sdpa", graphs=False, chain_fast=True, sdpa_backend="auto", size=None,
                 graph_bucket=0, strict_graphs=False):
        if attn not in ("sdpa", "split"):
            raise ValueError(f"attn must be 'sdpa' or 'split', got {attn!r}")
        if sdpa_backend not in ("auto", "math", "efficient", "flash"):
            raise ValueError(f"sdpa_backend must be auto|math|efficient|flash, got {sdpa_backend!r}")
        self.m = m
        self.size = size if size is not None else getattr(m, "size", None)
        self.V, self.N, self.Tc, self.R = int(m.V), int(m.N), int(m.Tc), int(m.rows)
        if self.Tc != 1:
            raise ValueError("LlamaGen c2i has one class position")
        self.L, self.H, self.Dh, self.C = int(m.n_layer), int(m.n_head), int(m.head_dim), int(m.dim)
        p0 = next(m.parameters())
        self.device, self.dtype = p0.device, p0.dtype
        self.scratch = int(scratch)
        self.S = _ceil(self.Tc + self.N + self.scratch, 16)
        if m.freqs_cis.shape[0] < self.Tc + self.N:
            raise ValueError(f"RoPE table has {m.freqs_cis.shape[0]} rows < {self.Tc + self.N}")
        shape = (self.L, self.R, self.H, self.S, self.Dh)
        self.k = torch.zeros(shape, dtype=self.dtype, device=self.device)
        self.v = torch.zeros(shape, dtype=self.dtype, device=self.device)
        self.cond_rows = torch.zeros(self.R, self.C, dtype=self.dtype, device=self.device)
        self.ar = torch.arange(self.S + 1, device=self.device)          # views of it give pos / slots without kernels
        rows = self.scratch + 4
        self.ZERO = torch.zeros(rows, self.S, dtype=self.dtype, device=self.device)
        self.NEG = torch.full((rows, self.S), float("-inf"), dtype=self.dtype, device=self.device)
        self.c = 0
        self.label = None
        self.attn = attn
        self.chain_fast = bool(chain_fast)
        self.sdpa_backend = sdpa_backend
        self.use_graphs = bool(graphs) and self.device.type == "cuda"
        self.graph_bucket = int(graph_bucket)
        if self.graph_bucket < 0:
            raise ValueError(f"graph_bucket must be >= 0, got {graph_bucket}")
        self.strict_graphs = bool(strict_graphs)
        self.keys_seen = collections.Counter()
        self._graphs = {}
        self._pool = None
        self._radd = {}
        self._causal = {}
        self._warned = set()
        self.stats = collections.Counter()

    # ---------------------------------------------------------------- state
    @torch.no_grad()
    def reset(self, label):
        """class rows [label; null class] for a new image and an empty committed prefix (no zeroing needed)."""
        ids = torch.tensor([int(label), int(self.m.null_id)][: self.R], device=self.device)
        self.cond_rows.copy_(self.m.cls_embedding.embedding_table.weight[ids])
        self.label = int(label)
        self.c = 0

    @torch.no_grad()
    def prefill(self, label):
        """reset(label) + the class token at position 0 (slot 0); returns the float64 law of image token 0 [V], c = 1."""
        self.reset(label)
        sl = self.ar[0:1]
        law = self.append_chunk(sl.new_zeros(1), sl, sl, 0, self.causal_region(1), causal=True, out_from=0,
                                key=("pend", 1))[0]
        self.set_committed(1)
        return law

    def set_committed(self, c):
        c = int(c)
        if not 0 <= c <= self.S:
            raise ValueError(c)
        self.c = c

    truncate = set_committed

    @torch.no_grad()
    def move(self, src, dst):
        """K/V of slots src -> slots dst (device LongTensors [a]), every layer and row; gather first (overlap-safe)."""
        self.k.index_copy_(3, dst, self.k.index_select(3, src))
        self.v.index_copy_(3, dst, self.v.index_select(3, src))
        self.stats["moves"] += 1

    def commit(self, src, start):
        """keep the slots src (in this order) as the contiguous committed slots start .. start + a - 1; c = start + a."""
        a = int(src.numel())
        if a:
            self.move(src, self.ar[start:start + a])
        self.set_committed(start + a)

    def graph_width(self, kv_len):
        """key slots [0, width) a graph of a chunk with P + W = kv_len attends over (module docstring)."""
        if self.graph_bucket == 0:
            return self.S
        return min(self.S, _ceil(kv_len, self.graph_bucket))

    # ---------------------------------------------------------------- masks
    def causal_region(self, T):
        """region [T, T] of a chain (row j sees region slots 0..j), bool on the device (cached)."""
        r = self._causal.get(T)
        if r is None:
            r = self._causal[T] = torch.ones(T, T, dtype=torch.bool).tril().to(self.device)
        return r

    def _region_add(self, region, key):
        ra = self._radd.get(key) if key is not None else None
        if ra is None:
            ra = torch.zeros(region.shape, dtype=self.dtype, device=self.device).masked_fill_(
                ~region.to(device=self.device, dtype=torch.bool), float("-inf"))
            if key is not None:
                self._radd[key] = ra
        return ra

    def _mask(self, T, P, radd, total, out=None):
        """additive mask [T, total]: 0 on slots < P, radd on the region, -inf after it."""
        Wd = radd.shape[1]
        pad = total - P - Wd
        if T <= self.ZERO.shape[0]:
            z, ng = self.ZERO[:T, :P], self.NEG[:T, :pad]
        else:
            z = torch.zeros(T, P, dtype=self.dtype, device=self.device)
            ng = torch.full((T, pad), float("-inf"), dtype=self.dtype, device=self.device)
        if out is not None:
            return torch.cat([z, radd, ng], 1, out=out)
        return torch.cat([z, radd, ng], 1)

    def _backend(self):
        if self.sdpa_backend == "auto" or _sdpa_kernel is None:
            return contextlib.nullcontext()
        b = {"math": [_SDPB.MATH], "efficient": [_SDPB.EFFICIENT_ATTENTION],
             "flash": [_SDPB.FLASH_ATTENTION, _SDPB.EFFICIENT_ATTENTION]}[self.sdpa_backend]
        return _sdpa_kernel(b)

    # ---------------------------------------------------------------- public chunk forward
    @torch.no_grad()
    def append_chunk(self, tokens, slots, pos, prefix_len, region, causal=False, out_from=0, key=None,
                     copy_out=True):
        """see the module docstring.  key: hashable id of (region pattern, out_from) for the mask / graph caches (None:
        no caching, always eager)."""
        T, Wd, P = int(tokens.shape[0]), int(region.shape[1]), int(prefix_len)
        kv_len = P + Wd
        if not (1 <= T <= Wd and int(region.shape[0]) == T and kv_len <= self.S and 0 <= out_from < T and P >= 0):
            raise ValueError(f"bad chunk: T={T} W={Wd} P={P} S={self.S} out_from={out_from}")
        radd = self._region_add(region, key)
        self.stats["chunks"] += 1
        self.stats["chunk_tokens"] += T
        if key is not None:
            gk = (key, T, Wd, int(out_from), self.graph_width(kv_len))
            self.keys_seen[gk] += 1
            if self.use_graphs:
                return self._graph_call(gk, tokens, slots, pos, P, radd, copy_out)
        if causal and self.chain_fast:
            att = ("none", kv_len) if T == 1 else ("clr", T, kv_len)
        elif self.attn == "split":
            att = ("split", P, kv_len, radd)
        else:
            kp = min(self.S, _ceil(kv_len, 16))
            att = ("mask", kp, self._mask(T, P, radd, kp))
        with self._backend():
            return self._forward(tokens, pos, slots, att, int(out_from))

    @torch.no_grad()
    def forward_mask(self, tokens, slots, pos, mask, out_from=0):
        """tests: eager chunk with an explicit bool mask [T, kv_len] over slots [0, kv_len) (any slots / placement)."""
        kv_len = int(mask.shape[1])
        add = torch.zeros(mask.shape, dtype=self.dtype, device=self.device).masked_fill_(
            ~mask.to(device=self.device, dtype=torch.bool), float("-inf"))
        with self._backend():
            return self._forward(tokens, pos, slots, ("mask", kv_len, add), int(out_from))

    # ---------------------------------------------------------------- core
    def _embed(self, tokens, pos):
        m = self.m
        tok = m.tok_embeddings.weight[tokens.clamp(0, self.V - 1)]                # [T, C]
        x = tok.unsqueeze(0).expand(self.R, -1, -1)
        is_cls = (pos < self.Tc)[None, :, None]
        return torch.where(is_cls, self.cond_rows[:, None, :], x)                 # [R, T, C]

    def _attend(self, li, q, att):
        ck, cv = self.k[li], self.v[li]                                           # [R, H, S, Dh]
        kind = att[0]
        if kind == "none":
            n = att[1]
            return F.scaled_dot_product_attention(q, ck[:, :, :n], cv[:, :, :n])
        if kind == "clr":
            T, n = att[1], att[2]
            if _causal_lower_right is not None:
                bias = _causal_lower_right(T, n)
            else:
                bias = self.ar[:n][None, :] <= (self.ar[:T] + (n - T))[:, None]
            return F.scaled_dot_product_attention(q, ck[:, :, :n], cv[:, :, :n], attn_mask=bias)
        if kind == "mask":
            n, add = att[1], att[2]
            return F.scaled_dot_product_attention(q, ck[:, :, :n], cv[:, :, :n], attn_mask=add)
        if kind == "full":                                                     # graphs: keys [0, width)
            n = att[1].shape[-1]
            return F.scaled_dot_product_attention(q, ck[:, :, :n], cv[:, :, :n], attn_mask=att[1])
        if kind == "split":
            return self._split(q, ck, cv, att[1], att[2], att[3])
        raise ValueError(kind)

    def _split(self, q, ck, cv, P, kv_len, radd):
        """softmax over [prefix | region] as two blocks merged by log-sum-exp (opt-in; see the module docstring)."""
        scale = 1.0 / math.sqrt(self.Dh)
        ct = torch.float64 if q.dtype == torch.float64 else torch.float32          # dense parts: >= fp32
        qf = q.to(ct)
        kr, vr = ck[:, :, P:kv_len], cv[:, :, P:kv_len]
        s2 = torch.matmul(qf, kr.to(ct).transpose(-1, -2)) * scale + radd.to(ct)
        l2 = torch.logsumexp(s2, -1)
        o2 = torch.matmul(torch.softmax(s2, -1), vr.to(ct))
        if P == 0:
            return o2.to(q.dtype)
        kp, vp = ck[:, :, :P], cv[:, :, :P]
        if q.is_cuda and q.dtype in (torch.bfloat16, torch.float16) and \
                hasattr(torch.ops.aten, "_scaled_dot_product_flash_attention"):
            r = torch.ops.aten._scaled_dot_product_flash_attention(q.contiguous(), kp, vp, 0.0, False, False,
                                                                   scale=scale)
            o1, l1 = r[0].to(ct), r[1][..., : q.shape[2]].to(ct)
        else:
            s1 = torch.matmul(qf, kp.to(ct).transpose(-1, -2)) * scale
            l1 = torch.logsumexp(s1, -1)
            o1 = torch.matmul(torch.softmax(s1, -1), vp.to(ct))
        lt = torch.logaddexp(l1, l2)
        o = o1 * torch.exp(l1 - lt)[..., None] + o2 * torch.exp(l2 - lt)[..., None]
        return o.to(q.dtype)

    def _layer(self, li, blk, x, fc, slots, att):
        R, T, C = x.shape
        H, Dh = self.H, self.Dh
        h = blk.attention_norm(x)
        q, k, v = blk.attention.wqkv(h).split([C, C, C], dim=-1)
        q = apply_rotary_emb(q.view(R, T, H, Dh), fc).type_as(x)
        k = apply_rotary_emb(k.view(R, T, H, Dh), fc).type_as(x)
        v = v.view(R, T, H, Dh)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))                           # [R, H, T, Dh]
        self.k[li].index_copy_(2, slots, k)
        self.v[li].index_copy_(2, slots, v)
        o = self._attend(li, q, att)
        o = o.transpose(1, 2).contiguous().view(R, T, C)
        h = x + blk.attention.wo(o)
        a = blk.ffn_norm(h)
        ff = blk.feed_forward
        return h + ff.w2(F.silu(ff.w1(a)) * ff.w3(a))

    def _forward(self, tokens, pos, slots, att, out_from):
        m = self.m
        x = self._embed(tokens, pos)
        fc = m.freqs_cis[pos]
        for li, blk in enumerate(m.layers):
            x = self._layer(li, blk, x, fc, slots, att)
        if out_from:
            x = x[:, out_from:]
        logits = m.output(m.norm(x)).float()                                       # official: logits .float()
        lc, lu = (logits[0], logits[1]) if self.R == 2 else (logits[0], None)
        z = m.process(lc, lu, pos[out_from:].clamp(max=self.N - 1))                # fp32 CFG (wrappers.py)
        return torch.softmax(z.double(), -1)

    # ---------------------------------------------------------------- CUDA graphs (opt-in)
    def _fill(self, e, tokens, slots, pos, P, radd):
        e["tok"].copy_(tokens)
        e["pos"].copy_(pos)
        e["slot"].copy_(slots)
        self._mask(e["T"], P, radd, e["width"], out=e["mask"])

    def _graph_call(self, gk, tokens, slots, pos, P, radd, copy_out):
        e = self._graphs.get(gk)
        if e is None:
            T, out_from, width = gk[1], gk[3], gk[4]
            dev = self.device
            e = dict(T=T, out_from=out_from, width=width, tok=torch.zeros(T, dtype=torch.long, device=dev),
                     pos=torch.zeros(T, dtype=torch.long, device=dev),
                     slot=torch.zeros(T, dtype=torch.long, device=dev),
                     mask=torch.zeros(T, width, dtype=self.dtype, device=dev), g=None, out=None, eager=False)
            self._fill(e, tokens, slots, pos, P, radd)
            try:
                self._capture(e)
            except Exception as ex:                                                # noqa: BLE001
                if self.strict_graphs:
                    raise RuntimeError(f"KVLlamaGen: CUDA graph capture failed for key {gk} (strict_graphs)") from ex
                e["eager"] = True
                if "capture" not in self._warned:
                    self._warned.add("capture")
                    warnings.warn(f"KVLlamaGen: CUDA graph capture failed ({ex!r}); running key {gk} eagerly")
                self.stats["capture_failures"] += 1
            self._graphs[gk] = e
        else:
            self._fill(e, tokens, slots, pos, P, radd)
        if e["eager"]:
            with self._backend():
                return self._forward(e["tok"], e["pos"], e["slot"], ("full", e["mask"]), e["out_from"])
        e["g"].replay()
        self.stats["replays"] += 1
        return e["out"].clone() if copy_out else e["out"]

    def _capture(self, e):
        def fn():
            with self._backend():
                return self._forward(e["tok"], e["pos"], e["slot"], ("full", e["mask"]), e["out_from"])
        cur = torch.cuda.current_stream(self.device)
        s = torch.cuda.Stream(self.device)
        s.wait_stream(cur)
        with torch.cuda.stream(s):
            for _ in range(2):
                fn()
        cur.wait_stream(s)
        torch.cuda.synchronize(self.device)
        if self._pool is None:
            self._pool = torch.cuda.graph_pool_handle()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self._pool):
            out = fn()
        e["g"], e["out"] = g, out
        self.stats["captures"] += 1

    def describe(self):
        return dict(size=self.size, dtype=str(self.dtype).replace("torch.", ""), device=str(self.device), S=self.S,
                    scratch=self.scratch, attn=self.attn, graphs=self.use_graphs, graph_bucket=self.graph_bucket,
                    strict_graphs=self.strict_graphs, chain_fast=self.chain_fast,
                    sdpa_backend=self.sdpa_backend, rows=self.R, layers=self.L, heads=self.H, head_dim=self.Dh,
                    causal_lower_right=_causal_lower_right is not None)


def build(size, device="cuda", dtype="bf16", weights=None, module=None, **kw):
    """KVLlamaGen of LlamaGen-<size> c2i 384 (weights: $LLAMAGEN_WEIGHTS/c2i_<size>_384.pt); module: reuse an
    already built adapter module (shared weights, own cache)."""
    dt = DTYPES[dtype] if isinstance(dtype, str) else dtype
    m = module if module is not None else load_module(size, weights, device, dt)
    return KVLlamaGen(m, size=size, **kw)
