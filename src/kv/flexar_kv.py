"""KV-cache adapter of ONE FlexAR T2I model for the static-tree engine (kv/engine.py) and the AR baseline.

Same chunk API, cache layout, masks, attention kernels, commit / truncate and CUDA-graph machinery as the LlamaGen
adapter: KVFlexAR SUBCLASSES kv/llamagen_kv.KVLlamaGen (file unchanged) and replaces only the model-specific parts
(__init__, reset, the per-token forward, describe).  kv/engine.py drives both families with the same round logic.

Sources.  The released FlexAR sampler (flextok_ar.model.generation.ImageGenerationWrapper.generate_ids,
search-over-tokens @ e7564c55, ml-l3m @ 2510ed45) has NO KV cache: every step re-runs the whole sequence.  Weights and modules are those of our cache-free adapter
wrappers.FlexAR, built by wrappers.FlexAR itself (hydra instantiate of the official config.yaml without the image
tokenizer, local flan-t5-xl, strict key check, generation mode, ImageGenerationWrapper) in fp32 on the CPU; only the
image model is then cast and moved to the device.  The per-token operations below call the official submodules
(LayerNormFP32 norms incl. the qk norms, the qkv / Wq / Wk / Wv / proj linears, SwiGLUFFN, post-trunk norm, head) in
the official order; only the sequence mixing (self-attention over the cache, cross-attention over cached text K/V) is
re-implemented, with the official SDPA calls.
Official forward (generation mode), positions j = 0 .. n for a prefix of n image tokens:
  preprocessor  input j = (j == 0 ? sos_token_embed : embedding(token j-1)) + positional_embedding[j]  (learned
                absolute 1D table [256, C]; no RoPE, no class embedding); the output at position j is the law of
                image token j (j = 0: after the SOS = BOS).
  block         x += self_attn(norm_1 x)   EfficientAttention: qkv -> [3, B, H, T, Dh], LayerNormFP32 qk norms over
                                           Dh, SDPA is_causal=True, scale Dh^-0.5, proj;
                x += cross_attn(norm_2 x)  GeneralizedAttentionWithMask: Wq(x), Wk / Wv(text emb), qk norms, SDPA with
                                           the additive text mask (0 valid / -inf pad, the same row for every query;
                                           generate_ids slices it to n + 1 rows), proj;
                x += mlp(norm_3 x)         SwiGLU: fc2(silu(fc1 x) * fc3 x).
                (The trunk passes the text mask to self_attn too; EfficientAttention ignores it: plain causal.)
  output        head.linear(post_trunk_norm x) -> logits.float(); CFG rows [prompt; ""]: z = l_u + 3.0 (l_c - l_u),
                / T (1.0), no top-k / top-p (config.yaml 'generation', identical for all sizes); laws softmax(z.double())
                (float64, as wrappers.FlexAR).
Text.  T5 (rows [prompt, ""], padded to 128 tokens) + this size's TextToEmbedMLP run ONCE per prompt by
wrappers.FlexAR.text on the CPU in fp32 and are cached (FXText; NOT in the timed per-image
work, encoding seconds recorded).  reset(prompt) computes the cross-attention K = k_norm(Wk emb), V = Wv emb of both
rows for every layer into fixed buffers (once per image and model: part of the timed work) and the text mask row.

Cache.  self-attention k, v: [L, 2 rows, H, S, Dh] in the attention dtype, S = ceil16(1 + N + scratch); slot j holds
position j (slot 0 = SOS, slot 1 + i = image token i), exactly as the LlamaGen layout (SOS in the role of the class
token: Tc = 1); siblings share their position (positional_embedding[n + m]).  The deepest position ever fed is N - 1 =
255, the last row of the official table.  Cross K/V: [L, 2, H, M = 128, Dh] + mask [2, 1, 1, M] (fixed buffers,
graph-safe).

Precisions (prec):
  fp32   everything fp32 (TF32 off): the official precision of generate() (fp32 autocast).
  bf16   the wrappers.FlexAR cast rule (net.to(bf16), LayerNormFP32 modules back to fp32 weights): bf16 residual
         stream, linears, cache, attention (flash for unmasked chunks); norms computed in fp32 and cast back.
  amp    torch.autocast(bf16) numerics on the fp32 checkpoint without per-call weight casts: nn.Linear weights bf16,
         everything else fp32 (embeddings, positional table, norms, residual stream); linear inputs cast to bf16,
         outputs bf16 added into the fp32 residual; qk norms / cache / attention bf16; logits bf16 -> float.  It
         corresponds numerically to bf16 autocast of the IMAGE model (the setting of the earlier bf16-vs-fp32 TV
         numbers); the text conditioning stays the CPU fp32 T5 + MLP (an autocast run would likely also run T5 / MLP
         in bf16): comparable, not identical.  Costs about the same as bf16 (a few extra casts).
         kv/test_kv_engine.py part blocks checks every block op by op against the official modules under autocast.
  fp16 / fp64  as bf16 / numerical diagnostic (fp64: whole net fp64, the official LayerNormFP32 still computes in
         fp32, logits kept fp64 as wrappers.FlexAR does for fp64).
The cache-free reference CacheFreeFX is wrappers.FlexAR's own logits / process / dists bound to the SAME image model
and the same text tensors (cast to the compute dtype); amp: under torch.autocast(bf16).  Note (NOT a fix, outside
kv/): wrappers.FlexAR(dtype=bf16) itself would keep the logits in bf16 (`lg.float() if dtype == fp32 else lg`) and
apply CFG in bf16, unlike generate_ids (logits.float()); CacheFreeFX sets its dtype attribute to float32 for every
precision but fp64, which restores the official .float().

Fixed per-image costs (the timing scope).  The timed runs cover token generation only (the
cross-attention K/V of reset included); fixed_costs() measures, on the device and outside the timed runs, what an
image costs besides: the text conditioning (tokenisation + the shared T5 encoder for [prompt, ""] + each size's MLP,
fp32 and bf16 autocast, per prompt) and the FlexTok decode of the 256 tokens exactly as
ImageGenerationWrapper.generate does it (bf16 autocast, timesteps / guidance / norm guidance from config.yaml).
kv/run_wallclock.py adds them to every run for the end-to-end summary (AR: T5 + MLP_T + decode; tree methods: T5 +
MLP_T + MLP_D + decode) next to the token-only one.

Environment: FlexAR needs hydra / omegaconf / timm / flextok_ar / l3m (tested with torch 2.7.1+cu126, triton 3.3.1,
python 3.11).  Weights: wrappers.FlexAR's layout (root/weights/flexar/<size>/{config.yaml, model.safetensors},
root/weights/text/flan-t5-xl), root = --fx-root or $SPECTREE_FX_ROOT (fx_root()).  FlexTok decoder: $SPECTREE_FLEXTOK
(default <repo>/checkpoints/flextok_d18_d28_dfn).
"""
from __future__ import annotations

import collections
import contextlib
import copy
import hashlib
import math
import os
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

KV_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(KV_DIR)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import wrappers as W  # noqa: E402  (wrappers.FlexAR: builder + cache-free reference)
from kv import llamagen_kv as LK  # noqa: E402  (base class KVLlamaGen: chunk API, masks, kernels, graphs)

F32, F64, BF16 = torch.float32, torch.float64, torch.bfloat16
PRECISIONS = ("fp32", "bf16", "amp", "fp16", "fp64")
SIZES = ("113M", "382M", "1B", "3B")
V_FX, N_FX = 64000, 256
# default prompts of kv/run_wallclock.py --family flexar (8 COCO captions: 7 timed images + 1 warm-up prompt);
# kv/fx16/run_wallclock_prompts.py replaces them by the prompts of a file
PROMPTS = ["A cat stares at a television from close up.",
           "An overhead view of a city street has an empty lot below.",
           "A train traveling down tracks near a rural area.",
           "a dog is sitting inside of a black suitcase",
           "A large brown clock tower mounted in the face of a building.",
           "A row of wall mounted urinals under aquariums.",
           "A baseball player in the batter's box during a game.",
           "A hazard sign on top of a crossing gate in front of a building."]
TRIAL_IMAGES = 7
FLEXTOK_DIR = os.path.expanduser(os.environ.get("SPECTREE_FLEXTOK",
                                                os.path.join(os.path.dirname(ROOT), "checkpoints",
                                                             "flextok_d18_d28_dfn")))


def _ceil(x, k):
    return (int(x) + k - 1) // k * k


def _md5(path, limit=None):
    h = hashlib.md5()
    with open(path, "rb") as f:
        h.update(f.read() if limit is None else f.read(limit))
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------ weights / root
def fx_root(root=None):
    """root of the layout wrappers.FlexAR reads (weights/flexar/<size>/{config.yaml, model.safetensors},
    weights/text/flan-t5-xl): `root`, else $SPECTREE_FX_ROOT / wrappers.FX_ROOT."""
    if root is not None:
        return root
    if os.path.isdir(os.path.join(W.FX_ROOT, "weights", "flexar")):
        return W.FX_ROOT
    raise FileNotFoundError(f"no FlexAR weights under {W.FX_ROOT} (expected weights/flexar/<size>/config.yaml and "
                            f"model.safetensors); pass --fx-root or set SPECTREE_FX_ROOT")


def source_info(sizes=(), root=None):
    """md5 of the official code files the adapter re-implements and of the configs; weight file sizes (the full weight
    md5 is too slow to compute per run)."""
    out = dict(torch=torch.__version__, cuda=torch.version.cuda)
    try:
        import triton  # noqa: PLC0415
        out["triton"] = triton.__version__
    except Exception:                                                     # noqa: BLE001
        out["triton"] = None
    try:
        import flextok_ar  # noqa: PLC0415
        import l3m  # noqa: PLC0415
        fa, lm = os.path.dirname(flextok_ar.__file__), os.path.dirname(l3m.__file__)
        files = {f"flextok_ar/{f}": os.path.join(fa, f) for f in
                 ("model/generation.py", "model/preprocessors.py", "model/attention.py", "model/text_encoder.py",
                  "utils/helpers.py")}
        files.update({f"l3m/{f}": os.path.join(lm, f) for f in
                      ("model/layers/attention.py", "model/layers/normalization.py", "model/layers/ffn.py",
                       "model/trunks/transformer_decoder.py", "model/meta_models.py", "model/heads/classifier.py")})
        out["code_md5"] = {k: _md5(p) for k, p in files.items() if os.path.exists(p)}
    except Exception as ex:                                               # noqa: BLE001
        out["code_md5"] = repr(ex)
    if sizes:
        r = fx_root(root)
        out["root"] = r
        out["weights"] = {}
        for s in sizes:
            b = os.path.join(r, "weights", "flexar", s)
            out["weights"][s] = dict(config_md5=_md5(os.path.join(b, "config.yaml")),
                                     safetensors_bytes=os.path.getsize(os.path.join(b, "model.safetensors")),
                                     safetensors_real=os.path.realpath(os.path.join(b, "model.safetensors")))
    return out


# ------------------------------------------------------------------------------------------------ precision
def precision_spec(prec):
    """dtypes of the linear weights / inputs ('linear'), the residual stream ('res'), the cache / attention ('attn')."""
    if prec == "amp":
        return dict(linear=BF16, res=F32, attn=BF16)
    if prec not in LK.DTYPES:
        raise ValueError(f"precision must be one of {PRECISIONS}, got {prec!r}")
    dt = LK.DTYPES[prec]
    return dict(linear=dt, res=dt, attn=dt)


def nominal_dtype(prec):
    """the dtype that sets the test tolerances (amp counts as bf16)."""
    return BF16 if prec == "amp" else LK.DTYPES[prec]


@torch.no_grad()
def cast_image_model(img, prec):
    """cast the image model in place: wrappers.FlexAR's rule (net.to(dtype); LayerNormFP32 modules back to fp32 when
    dtype != fp32) for fp32 / bf16 / fp16 / fp64; amp: nn.Linear modules to bf16, everything else fp32."""
    if prec == "amp":
        img.float()
        for mod in img.modules():
            if isinstance(mod, nn.Linear):
                mod.to(BF16)
        return img
    dt = LK.DTYPES[prec]
    img.to(dt)
    if dt != F32:
        for mod in img.modules():
            if type(mod).__name__ == "LayerNormFP32":
                mod.float()
    return img


# ------------------------------------------------------------------------------------------------ text
class FXText:
    """prompt -> (emb [2, M, C] float32, bias [2, M] float32: 0 = valid, -inf = padding) of ONE model.  encode(prompt)
    returns what wrappers.FlexAR.text returns (emb [2, M, C], mask [2, decoder_seqlen, M]: the same row for every
    query); computed once per prompt on the host (fp32), cached (host and per device)."""

    def __init__(self, encode, name=""):
        self._encode = encode
        self.name = name
        self._host, self._dev = {}, {}
        self.seconds = {}

    def host(self, prompt):
        e = self._host.get(prompt)
        if e is None:
            t0 = time.perf_counter()
            emb, mask = self._encode(prompt)
            self.seconds[prompt] = time.perf_counter() - t0
            emb = emb.detach().float().cpu().clone()
            mask = mask.detach().float().cpu()
            if mask.ndim == 3:
                if not bool((mask == mask[:, :1]).all()):
                    raise RuntimeError("text mask rows differ between query positions")
                mask = mask[:, 0]
            if emb.ndim != 3 or emb.shape[0] != 2 or mask.shape != emb.shape[:2]:
                raise RuntimeError(f"text shapes {tuple(emb.shape)} {tuple(mask.shape)}")
            e = self._host[prompt] = (emb, mask.clone())
        return e

    def get(self, prompt, device):
        key = (prompt, str(device))
        e = self._dev.get(key)
        if e is None:
            emb, bias = self.host(prompt)
            e = self._dev[key] = (emb.to(device), bias.to(device))
        return e


class _StubText(nn.Module):
    """text-encoder stand-in of the tiny test model (keys only; the conditioning comes from FXText)."""

    def __init__(self):
        super().__init__()
        self.read_key = "text"
        self.text_embeddings_write_key = "text_embeddings"
        self.text_embeddings_mask_write_key = "cross_attn_mask"
        self.singleton_value = ""

    def forward(self, data_dict, **_):                                   # never called
        raise RuntimeError("tiny FlexAR: text comes from FXText")


# ------------------------------------------------------------------------------------------------ model bundle
class FXModel:
    """one FlexAR image model ready for KVFlexAR: wrapper (ImageGenerationWrapper; its text encoder is used for the keys
    only), img (its ar_image_model, generation mode, cast to prec on device), text (FXText), gen (cfg_factor,
    temperature, top_k, top_p)."""

    def __init__(self, size, wrapper, text, prec, device, gen, tiny=False):
        self.size, self.wrapper, self.text, self.prec = size, wrapper, text, prec
        self.img = wrapper.get_image_model()
        self.device = torch.device(device)
        self.gen = dict(gen)
        self.spec = precision_spec(prec)
        self.nominal_dtype = nominal_dtype(prec)
        self.tiny = bool(tiny)
        pre = self.img.preprocessor
        self.V, self.N = int(pre.embedding.num_embeddings), int(pre.num_tokens)
        self.text_len = None

    def copy(self, prec, device):
        """a deep copy of the image model cast to prec on device (same text provider, same text-encoder module)."""
        from flextok_ar.model.generation import ImageGenerationWrapper  # noqa: PLC0415
        from l3m.model.meta_models import InSeriesMetaModels  # noqa: PLC0415
        img = cast_image_model(copy.deepcopy(self.img), prec).to(device).eval()
        net = InSeriesMetaModels(models={self.wrapper.text_encoder_name: self.wrapper.get_text_encoder(),
                                         self.wrapper.image_model_name: img})
        wr = ImageGenerationWrapper(net, model_type=self.wrapper.model_type).eval()
        out = FXModel(self.size, wr, self.text, prec, device, self.gen, self.tiny)
        out.text_len = self.text_len
        return out

    def cast_(self, prec, device):
        """cast / move the image model IN PLACE (timing runs: no second copy of the weights)."""
        cast_image_model(self.img, prec).to(device).eval()
        self.prec, self.device = prec, torch.device(device)
        self.spec, self.nominal_dtype = precision_spec(prec), nominal_dtype(prec)
        return self

    def describe(self):
        return dict(size=self.size, prec=self.prec, device=str(self.device), V=self.V, N=self.N, gen=self.gen,
                    text_len=self.text_len, tiny=self.tiny)


def load_masters(sizes, prompts=(), root=None):
    """{size: FXModel fp32 on the CPU}: each size built by wrappers.FlexAR(size, 'cpu', root) (the cache-free
    adapter's own builder, fp32, TF32 off), the frozen T5 encoder shared between the sizes
    (wrappers.FlexAR.share_text_encoder: weights compared first), every prompt encoded once (CPU fp32)."""
    root = fx_root(root)
    out, first = {}, None
    for s in dict.fromkeys(sizes):
        w = W.FlexAR(s, device="cpu", root=root)
        if first is not None:
            w.share_text_encoder(first)
        first = first or w
        text = FXText(lambda p, w=w: W.FlexAR.text(w, p), s)
        fm = FXModel(s, w.model, text, "fp32", "cpu", w.gen)
        fm.text_len = int(w.model.get_text_encoder().t5_embedder.max_length)       # encoder_seqlen_max (128)
        for p in prompts:
            emb, _ = text.host(p)
            if int(emb.shape[1]) != fm.text_len:
                raise RuntimeError(f"{s}: text length {emb.shape[1]} != encoder_seqlen_max {fm.text_len}")
        out[s] = fm
    return out


def load_models(sizes, device="cuda", prec="bf16", prompts=(), root=None):
    """load_masters + cast_ in place (timing runs: one copy of the weights per size)."""
    ms = load_masters(sizes, prompts, root)
    for fm in ms.values():
        fm.cast_(prec, device)
    if torch.device(device).type == "cuda":
        torch.cuda.empty_cache()
    return ms


def prewarm_text(fms, prompts, device):
    """put the cached text conditioning of every prompt on the device for every model (otherwise
    the first timed run of each prompt pays the host-to-device copy of its text tensors)."""
    n = 0
    for fm in fms.values():
        for p in prompts:
            fm.text.get(p, device)
            n += 1
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
    return n


# ------------------------------------------------------------------------------------------------ fixed per-image costs
def _wall(fn, reps, warm, dev):
    """median / min / max wall seconds of fn() bracketed by device synchronisations, after `warm` untimed calls."""
    cuda = torch.device(dev).type == "cuda"
    for _ in range(warm):
        fn()
    xs = []
    for _ in range(reps):
        if cuda:
            torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        fn()
        if cuda:
            torch.cuda.synchronize(dev)
        xs.append(time.perf_counter() - t0)
    xs.sort()
    return dict(median=xs[len(xs) // 2], min=xs[0], max=xs[-1], reps=reps)


@torch.inference_mode()
def time_text(fms, prompts, device, reps=5, warm=2, precisions=("fp32", "bf16")):
    """device seconds of the text conditioning (module docstring): per prompt, tokenisation (host) + the shared T5
    encoder on the rows [prompt, ""]; per size, its MLP projection of those [2, 128, 2048] embeddings; each in fp32
    (TF32 off) and under bf16 autocast ('bf16').  Only times: the modules are moved to the device and back, the
    engine keeps using the cached CPU fp32 embeddings (gpu_vs_cached: max |d| / max |x| of the fp32 device embedding
    vs the cached one, a sanity check).  Every T5Embedder of fms must share one T5 module (load_masters does)."""
    dev = torch.device(device)
    W.strict_fp32()
    tes = {s: fm.wrapper.get_text_encoder() for s, fm in fms.items()}
    t5 = next(iter(tes.values())).t5_embedder
    if any(te.t5_embedder.model is not t5.model for te in tes.values()):
        raise RuntimeError("time_text: the sizes do not share one T5 module (use load_masters)")
    out = dict(device=str(dev), reps=reps, warm=warm, t5={}, mlp={}, gpu_vs_cached={},
               note="t5: tokenisation + T5 encoder for [prompt, ''] (shared by all sizes); mlp: per size")
    t5.model.to(dev)
    for te in tes.values():
        te.mlp.to(dev)
    try:
        def enc(p):
            dd = t5({t5.read_key: [p, t5.singleton_value]})
            return dd[t5.text_embeddings_write_key]
        for prec in precisions:
            ctx = (lambda: torch.autocast(device_type=dev.type, dtype=BF16)) if prec == "bf16" else \
                (lambda: contextlib.nullcontext())
            out["t5"][prec], out["mlp"][prec] = {}, {}
            for p in prompts:
                def f_t5(p=p):
                    with ctx():
                        return enc(p)
                out["t5"][prec][p] = _wall(f_t5, reps, warm, dev)
            with ctx():
                e = enc(prompts[0])
            for s, te in tes.items():
                def f_mlp(te=te, e=e):
                    with ctx():
                        return te.mlp(e)
                out["mlp"][prec][s] = _wall(f_mlp, reps, warm, dev)
                if prec == "fp32":
                    got = te.mlp(e).float().cpu()
                    ref = fms[s].text.host(prompts[0])[0]
                    out["gpu_vs_cached"][s] = float((got - ref).abs().max() / ref.abs().max().clamp_min(1e-30))
    finally:
        t5.model.to("cpu")
        for te in tes.values():
            te.mlp.to("cpu")
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    return out


@torch.inference_mode()
def time_decode(size, device, reps=3, warm=2, flextok_dir=None, root=None, seed=0):
    """device seconds of the FlexTok decode of one image (256 tokens) exactly as ImageGenerationWrapper.generate:
    the config.yaml image_tokenizer (ImageResamplerTokenizer, model_id = the local flextok_d18_d28_dfn copy), decode
    under bf16 autocast with timesteps / tokenizer_cfg_factor / tokenizer_perform_norm_guidance / num_keep_tokens from
    config.yaml 'generation' (the same for every size), generator None (as generate_t2i).  The first call (it
    compiles FlexTok's flex_attention) is reported separately (first_call_s) and never counts.  Random token ids
    (the cost does not depend on them).  Inductor cache: $TORCHINDUCTOR_CACHE_DIR (torch's default if unset)."""
    dev = torch.device(device)
    if dev.type != "cuda":
        raise ValueError("time_decode needs CUDA (bf16 autocast + compiled flex_attention, as the official decode)")
    from hydra.utils import instantiate  # noqa: PLC0415
    flextok_dir = flextok_dir or FLEXTOK_DIR
    cfg = W.flexar_config(size, fx_root(root))
    tc = copy.deepcopy(cfg.model.meta_model.models.image_tokenizer)
    tc.model_id = flextok_dir
    t0 = time.perf_counter()
    tok = instantiate(tc).to(dev).eval()
    build_s = time.perf_counter() - t0
    g = cfg.generation
    kw = dict(timesteps=int(g.get("timesteps", 25)), guidance_scale=float(g.get("tokenizer_cfg_factor", 7.5)),
              perform_norm_guidance=bool(g.get("tokenizer_perform_norm_guidance", True)),
              num_keep_tokens=int(g.get("num_keep_tokens", 256)))
    if cfg.get("decode") is not None and cfg.decode.get("vae_image_sizes") is not None:
        kw["vae_image_sizes"] = cfg.decode.vae_image_sizes
    ids = torch.randint(0, V_FX, (1, N_FX), generator=torch.Generator().manual_seed(int(seed))).to(dev)

    def fn():
        with torch.autocast(device_type="cuda", dtype=BF16):
            return tok.decode(data_dict={tok.write_key: ids}, generator=None, **kw)["decoded_images"]
    try:
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        img = fn()
        torch.cuda.synchronize(dev)
        first = time.perf_counter() - t0
        shape, finite = list(img.shape), bool(torch.isfinite(img).all())
        st = _wall(fn, reps, max(0, warm - 1), dev)
    finally:
        del tok
        torch.cuda.empty_cache()
    return dict(st, first_call_s=first, build_s=build_s, image_shape=shape, finite=finite, kwargs=kw,
                flextok_dir=flextok_dir, autocast="bfloat16", size_config=size)


def fixed_costs(fms, prompts, device, target=None, reps=5, decode_reps=3, flextok_dir=None, root=None, decode=True):
    """fixed per-image device costs outside the timed token generation (module docstring): dict(text=time_text(...),
    decode=time_decode(...)); a failing measurement is recorded as {'error': ...} (the timing run goes on, the
    end-to-end summary is then omitted)."""
    out = {}
    try:
        out["text"] = time_text(fms, list(prompts), device, reps=reps)
    except Exception as ex:                                               # noqa: BLE001
        out["text"] = dict(error=repr(ex))
    if decode:
        try:
            out["decode"] = time_decode(target or next(iter(fms)), device, reps=decode_reps, flextok_dir=flextok_dir,
                                        root=root)
        except Exception as ex:                                           # noqa: BLE001
            out["decode"] = dict(error=repr(ex))
    return out


def fixed_seconds(fixed, prompt, target, drafter=None, prec="fp32"):
    """(text_s, decode_s) of one image from fixed_costs(): text = T5(prompt) + MLP_target (+ MLP_drafter when a
    drafter of another size runs too), at fp32 for fp32 / fp64 runs and bf16 autocast otherwise; None if missing."""
    try:
        key = "fp32" if prec in ("fp32", "fp64") else "bf16"
        tx = fixed["text"]
        t = tx["t5"][key][prompt]["median"] + tx["mlp"][key][target]["median"]
        if drafter is not None and drafter != target:
            t += tx["mlp"][key][drafter]["median"]
        return t, fixed["decode"]["median"]
    except (KeyError, TypeError):
        return None


def build_tiny(seed, prec="fp64", device="cpu", like=None, eps=0.08, V=64, N=48, C=32, H=2, L=2, M=16, sharp=3.0,
               root=None):
    """random tiny FlexAR built from the OFFICIAL classes: the ar_image_model section of the 113M config.yaml with
    small dims (codebook V, N tokens, embed C, H heads, L blocks), hydra instantiate, random weights from `seed`
    (like=fm: fm's fp32 weights + eps N(0, 1), a drafter close to the target; it shares fm's text provider), head
    weights x sharp; a stub text encoder and random text conditioning per prompt (rows [prompt, '']: valid lengths
    3..M - 1 and 1).  Built in fp32 on the CPU, then cast to prec on device."""
    from hydra.utils import instantiate  # noqa: PLC0415
    from flextok_ar.model.generation import ImageGenerationWrapper  # noqa: PLC0415
    from flextok_ar.utils.helpers import set_generation_mode  # noqa: PLC0415
    from l3m.model.meta_models import InSeriesMetaModels  # noqa: PLC0415
    cfg = W.flexar_config("113M", fx_root(root))
    ar = copy.deepcopy(cfg.model.meta_model.models.ar_image_model)
    ar.preprocessor.token_grid_size = [N, 1]
    ar.preprocessor.codebook_size = V
    ar.preprocessor.embed_dim = C
    t = ar.trunk
    t.embed_dim, t.num_blocks = C, L
    t.self_attn_target.dim, t.self_attn_target.num_heads = C, H
    t.cross_attn_target.dim, t.cross_attn_target.encoder_dim, t.cross_attn_target.num_heads = C, C, H
    ar.head.in_features, ar.head.out_features = C, V
    img = instantiate(ar)
    g = torch.Generator().manual_seed(int(seed))
    src = dict(like.img.named_parameters()) if like is not None else None
    with torch.no_grad():
        for name, p in img.named_parameters():
            if src is not None:
                p.copy_(src[name].detach().float().cpu() + eps * torch.randn(p.shape, generator=g))
            elif p.ndim >= 2:
                p.copy_(torch.randn(p.shape, generator=g) / math.sqrt(p.shape[-1]))
            elif name.endswith("bias"):
                p.copy_(0.2 * torch.randn(p.shape, generator=g))
            else:
                p.copy_(1.0 + 0.2 * torch.randn(p.shape, generator=g))
        if src is None:
            img.head.linear.weight.mul_(sharp)
    net = InSeriesMetaModels(models={"text_encoder": _StubText(), "ar_image_model": img})
    set_generation_mode(net, mode=True)
    wr = ImageGenerationWrapper(net, model_type="ar_text_to_image_model").eval()
    if like is not None:
        text = like.text
    else:
        def enc(prompt, C=C, M=M, N=N, seed=seed):
            hh = int(hashlib.md5(f"{seed}|{prompt}".encode()).hexdigest()[:8], 16)
            gg = torch.Generator().manual_seed(hh)
            emb = torch.randn(2, M, C, generator=gg)
            valid = torch.zeros(2, M, dtype=torch.bool)
            valid[0, :3 + hh % (M - 4)] = True
            valid[1, :1] = True
            bias = torch.zeros(2, M).masked_fill_(~valid, float("-inf"))
            return emb, bias[:, None, :].expand(2, N, M)
        text = FXText(enc, f"tiny{seed}")
    fm = FXModel(f"tiny{seed}", wr, text, "fp32", "cpu", dict(cfg_factor=3.0, temperature=1.0, top_k=0, top_p=0.0),
                 tiny=True)
    fm.text_len = M
    return fm if (prec == "fp32" and torch.device(device).type == "cpu") else fm.copy(prec, device)


# ------------------------------------------------------------------------------------------------ structure check
def check_structure(img):
    """the official module structure the re-implementation assumes (raises otherwise)."""
    pre, trunk, head = img.preprocessor, img.trunk, img.head
    bad = []

    def need(cond, what):
        if not cond:
            bad.append(what)
    need(type(pre).__name__ == "ARImageEmbedPreprocessor", "preprocessor type")
    need(getattr(pre, "generation_mode", False), "generation mode")
    need(pre.pos_embed_type == "absolute" and pre.positional_embedding is not None, "absolute positional table")
    need(pre.cls_embedding is None, "no class embedding")
    need(int(pre.positional_embedding.shape[0]) == int(pre.num_tokens), "positional table rows = num_tokens")
    need(type(trunk).__name__ == "TransformerDecoder" and trunk.post_trunk_norm is not None, "trunk / post norm")
    need(type(img.postprocessor).__name__ == "Identity", "postprocessor Identity")
    need(type(head).__name__ == "LinearClassifier" and type(head.norm).__name__ == "Identity"
         and type(head.bn).__name__ == "Identity", "head = linear only")
    C = int(pre.embed_dim)
    H = int(trunk.blocks[0].self_attn.num_heads)
    Dh = C // H
    for i, blk in enumerate(trunk.blocks):
        sa, ca = blk.self_attn, blk.cross_attn
        need(type(blk).__name__ == "DecoderBlock" and type(blk.drop_path).__name__ == "Identity", f"block {i}")
        need(type(sa).__name__ == "EfficientAttention" and sa.is_causal and sa.rope_pos_embed is None
             and int(sa.num_heads) == H and float(sa.scale) == 1.0 / math.sqrt(Dh), f"self_attn {i}")
        need(type(ca).__name__ == "GeneralizedAttentionWithMask" and not ca.is_causal
             and ca.relative_pos_embed is None and int(ca.num_heads) == H, f"cross_attn {i}")
        need(all(type(n).__name__ == "LayerNormFP32" for n in (blk.norm_1, blk.norm_2, blk.norm_3, sa.q_norm,
                                                                 sa.k_norm, ca.q_norm, ca.k_norm)), f"norms {i}")
        need(type(blk.mlp).__name__ == "SwiGLUFFN", f"mlp {i}")
    if bad:
        raise RuntimeError(f"FlexAR module structure differs from the re-implemented one: {bad}")
    return C, H, Dh


# ------------------------------------------------------------------------------------------------ the adapter
class KVFlexAR(LK.KVLlamaGen):
    """KV cache + chunk forward of one FlexAR image model (module docstring).  Several KVFlexAR may share one FXModel
    (e.g. drafter and target of the same size): each has its own caches.  Inherits from KVLlamaGen: set_committed /
    truncate, move, commit, graph_width, causal_region, masks, append_chunk (chain fast path, masked SDPA, split),
    forward_mask, CUDA graphs (_graph_call / _capture: the cross-attention buffers are static inputs)."""

    # attributes KVLlamaGen.__init__ sets that KVFlexAR deliberately does not have (it does not call the base __init__:
    # different model access); kv/test_kv_engine.py part invariants checks attrs(KVFlexAR) >= attrs(KVLlamaGen) - this
    NOT_INHERITED = frozenset({"cond_rows"})

    def __init__(self, fm, scratch=64, attn="sdpa", graphs=False, chain_fast=True, sdpa_backend="auto", size=None,
                 graph_bucket=0, strict_graphs=False):
        if attn not in ("sdpa", "split"):
            raise ValueError(f"attn must be 'sdpa' or 'split', got {attn!r}")
        if sdpa_backend not in ("auto", "math", "efficient", "flash"):
            raise ValueError(f"sdpa_backend must be auto|math|efficient|flash, got {sdpa_backend!r}")
        img = fm.img
        self.C, self.H, self.Dh = check_structure(img)
        self.fm, self.m = fm, img
        self.size = size if size is not None else fm.size
        self.pre, self.blocks = img.preprocessor, list(img.trunk.blocks)
        self.post_norm, self.head_linear = img.trunk.post_trunk_norm, img.head.linear
        self.V, self.N, self.Tc, self.R, self.L = int(fm.V), int(fm.N), 1, 2, len(self.blocks)
        self.M = int(fm.text_len)
        self.prec = fm.prec
        self.res_dtype, self.mm_dtype, self.dtype = fm.spec["res"], fm.spec["linear"], fm.spec["attn"]
        self.cfg, self.temperature = float(fm.gen["cfg_factor"]), float(fm.gen["temperature"])
        if int(fm.gen.get("top_k", 0)) != 0 or float(fm.gen.get("top_p", 0.0)) != 0.0:
            raise ValueError(f"top-k / top-p filtering is not implemented (official setting: none), got {fm.gen}")
        p0 = self.pre.embedding.weight
        self.device = p0.device
        if self.device != fm.device and not (self.device.type == fm.device.type == "cuda"):
            raise ValueError(f"image model on {self.device}, FXModel says {fm.device}")
        self.scratch = int(scratch)
        self.S = LK._ceil(self.Tc + self.N + self.scratch, 16)
        shape = (self.L, self.R, self.H, self.S, self.Dh)
        self.k = torch.zeros(shape, dtype=self.dtype, device=self.device)
        self.v = torch.zeros(shape, dtype=self.dtype, device=self.device)
        xs = (self.L, self.R, self.H, self.M, self.Dh)
        self.xk = torch.zeros(xs, dtype=self.dtype, device=self.device)
        self.xv = torch.zeros(xs, dtype=self.dtype, device=self.device)
        self.xmask = torch.zeros(self.R, 1, 1, self.M, dtype=self.dtype, device=self.device)
        self.ar = torch.arange(self.S + 1, device=self.device)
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
        """text rows [prompt; ""] for a new image: cross-attention K / V of every layer and the text mask into the
        fixed buffers (official: k_norm(Wk emb), Wv emb, recomputed by every cache-free forward), c = 0."""
        if not isinstance(label, str):
            raise TypeError(f"FlexAR conditions on a prompt string, got {type(label).__name__}")
        emb, bias = self.fm.text.get(label, self.device)                 # [2, M, C] fp32, [2, M] fp32
        R, M, H, Dh = self.R, self.M, self.H, self.Dh
        if tuple(emb.shape) != (R, M, self.C) or tuple(bias.shape) != (R, M):
            raise ValueError(f"text {tuple(emb.shape)} / {tuple(bias.shape)} != ({R}, {M}, {self.C})")
        e = emb.to(self.mm_dtype)
        for li, blk in enumerate(self.blocks):
            ca = blk.cross_attn
            k = ca.Wk(e).reshape(R, M, H, Dh).permute(0, 2, 1, 3)
            v = ca.Wv(e).reshape(R, M, H, Dh).permute(0, 2, 1, 3)
            self.xk[li].copy_(ca.k_norm(k))
            self.xv[li].copy_(v)
        self.xmask.copy_(bias.view(R, 1, 1, M))                           # 0 / -inf: exact in every dtype
        self.label = label
        self.c = 0

    # ---------------------------------------------------------------- core
    def _embed(self, tokens, pos):
        pre = self.pre
        tok = pre.embedding.weight[tokens.clamp(0, self.V - 1)]          # [T, C]  (nn.Embedding lookup)
        sos = pre.sos_token_embed.reshape(1, -1)
        x = torch.where((pos < self.Tc)[:, None], sos, tok) + pre.positional_embedding[pos]
        return x.unsqueeze(0).expand(self.R, -1, -1)                     # [R, T, C] (both CFG rows)

    def _block(self, li, blk, x, slots, att):
        R, T, C = x.shape
        H, Dh, md = self.H, self.Dh, self.mm_dtype
        sa = blk.self_attn
        qkv = sa.qkv(blk.norm_1(x).to(md)).reshape(R, T, 3, H, Dh).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)                                           # [R, H, T, Dh]
        q, k = sa.q_norm(q), sa.k_norm(k)
        self.k[li].index_copy_(2, slots, k)
        self.v[li].index_copy_(2, slots, v)
        o = self._attend(li, q, att)                                      # causal / tree attention over the cache
        x = x + blk.drop_path(sa.proj_drop(sa.proj(o.transpose(1, 2).reshape(R, T, C))))
        ca = blk.cross_attn
        q = ca.q_norm(ca.Wq(blk.norm_2(x).to(md)).reshape(R, T, H, Dh).permute(0, 2, 1, 3))
        o = F.scaled_dot_product_attention(q, self.xk[li], self.xv[li], attn_mask=self.xmask)
        x = x + blk.drop_path(ca.proj_drop(ca.proj(o.transpose(1, 2).reshape(R, T, C))))
        return x + blk.drop_path(blk.mlp(blk.norm_3(x).to(md)))

    def _forward(self, tokens, pos, slots, att, out_from):
        x = self._embed(tokens, pos)
        for li, blk in enumerate(self.blocks):
            x = self._block(li, blk, x, slots, att)
        if out_from:
            x = x[:, out_from:]
        lg = self.head_linear(self.post_norm(x).to(self.mm_dtype))
        lg = lg if self.prec == "fp64" else lg.float()                    # generate_ids: logits.float()
        lc, lu = lg[0], lg[1]
        z = lu + self.cfg * (lc - lu)                                     # generate_ids: l_u + cfg (l_c - l_u)
        z = z / self.temperature                                          # sample_with_top_k_top_p: / T
        return torch.softmax(z.double(), -1)

    def describe(self):
        d = dict(family="flexar", size=self.size, prec=self.prec, dtype=str(self.dtype).replace("torch.", ""),
                 res_dtype=str(self.res_dtype).replace("torch.", ""), mm_dtype=str(self.mm_dtype).replace("torch.", ""),
                 device=str(self.device), S=self.S, scratch=self.scratch, attn=self.attn, graphs=self.use_graphs,
                 graph_bucket=self.graph_bucket, strict_graphs=self.strict_graphs, chain_fast=self.chain_fast,
                 sdpa_backend=self.sdpa_backend, rows=self.R, layers=self.L, heads=self.H, head_dim=self.Dh,
                 dim=self.C, text_len=self.M, cfg=self.cfg, temperature=self.temperature,
                 causal_lower_right=LK._causal_lower_right is not None)
        return d


def build(size, device="cuda", prec="bf16", prompts=(), root=None, fm=None, **kw):
    """KVFlexAR of FlexAR-<size>-T2I (fm: reuse an already built FXModel: shared weights, own caches)."""
    fm = fm if fm is not None else load_models([size], device, prec, prompts, root)[size]
    return KVFlexAR(fm, size=size, **kw)


# ------------------------------------------------------------------------------------------------ cache-free reference
class CacheFreeFX(W.FlexAR):
    """wrappers.FlexAR's cache-free official forward (logits / process / dists: inherited, unchanged) bound to an
    FXModel: the SAME image model object, the same text tensors as the adapter (cast to the compute dtype); amp: under
    torch.autocast(bf16) (the numerics the adapter's amp mode reproduces).  dtype attribute: float64 for fp64, else
    float32 (so logits() applies the official .float(); see the module docstring)."""

    def __init__(self, fm):                                              # binds, does not build
        self.fm = fm
        self.size, self.device, self.model = fm.size, fm.device, fm.wrapper
        self.V, self.N = fm.V, fm.N
        self.dtype = F64 if fm.prec == "fp64" else F32
        self.gen = dict(fm.gen)
        self.sampling = dict(self.gen)
        self._text = {}

    def text(self, prompt):
        e = self._text.get(prompt)
        if e is None:
            emb, bias = self.fm.text.get(prompt, self.device)
            sp = self.fm.spec
            et = F32 if self.fm.prec == "amp" else sp["linear"]          # encoder outputs feed Wk / Wv
            mt = F32 if self.fm.prec == "amp" else sp["attn"]            # SDPA mask in the query dtype
            e = self._text[prompt] = (emb.to(et), bias[:, None, :].expand(2, self.N, bias.shape[1]).to(mt))
        return e

    def logits(self, seqs, prompt):
        if self.fm.prec == "amp":
            with torch.autocast(device_type=self.device.type, dtype=BF16):
                return super().logits(seqs, prompt)
        return super().logits(seqs, prompt)
