"""Shared pieces of the pure-torch model adapters (no timm / einops / omegaconf / PIL).

Unified indexing used by every adapter and by engine.py
--------------------------------------------------------
* Image tokens i = 0..N-1 (raster order).  The condition prefix occupies sequence positions 0..Tc-1
  (LlamaGen / IBQ: Tc = 1 = [class];  RAR: Tc = 2 = [cls, class]).  Token i sits at position Tc + i.
* The model output at position Tc + i - 1 is the conditional of token i.  The largest position ever fed is
  Tc + N - 2 (token N-2), so the KV cache has LMAX = Tc + N - 1 real slots plus one TRASH slot (index LMAX) used by
  padded rows of fixed-shape (CUDA-graph) forwards.
* forward(tokens[S], pos[S], slots[S], kv_len) runs one causal block for the CFG rows [cond; uncond] (or [cond] when
  CFG is off).  Rows at prefix positions ignore `tokens` (the class / cls embedding is used).  K/V of every row are
  written to cache slot `slots` (default = pos) before attention, and query position `pos` attends to slots <= pos.
  So any contiguous block [P0, P0+S) can be (re)computed as long as slots < P0 hold the committed prefix: stale
  entries at slots >= P0 are either overwritten in this forward or masked (slot > query position).
* process(lc, lu, tok_idx) applies the official sampler's logit processing (CFG combine in fp32 with the weight of the
  PREDICTED token index, temperature, HF top-k / top-p) and returns processed fp32 logits (-inf where filtered).
  engine.py turns them into fp64 probabilities with softmax(z.double()).
"""
from __future__ import annotations

import hashlib
import math
import os
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F


def find_multiple(n: int, k: int) -> int:
    return n if n % k == 0 else n + k - (n % k)


# ----------------------------------------------------------------------------------------------- sampling config
@dataclass
class SamplingConfig:
    cfg: float = 1.0                 # CFG scale (constant); for RAR the schedule maximum g
    cfg_pow: float | None = None     # RAR cosine schedule power (None = constant cfg)
    temperature: float = 1.0
    temp_floor: float | None = None  # LlamaGen divides by max(T, 1e-5)
    top_k: int = 0
    top_p: float = 1.0
    greedy: bool = False             # tests only: p = one-hot(argmax)

    def describe(self):
        return dict(cfg=self.cfg, cfg_pow=self.cfg_pow, temperature=self.temperature, top_k=self.top_k,
                    top_p=self.top_p, greedy=self.greedy)


def top_k_top_p_filtering(logits, top_k=0, top_p=1.0, filter_value=-float("inf"), min_tokens_to_keep=1):
    """Verbatim semantics of the HF/LlamaGen/IBQ helper (ties with the k-th value are kept). Works on [..., V]."""
    logits = logits.clone()
    if top_k > 0:
        top_k = min(max(top_k, min_tokens_to_keep), logits.size(-1))
        indices_to_remove = logits < torch.topk(logits, top_k)[0][..., -1, None]
        logits[indices_to_remove] = filter_value
    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        sorted_indices_to_remove = cumulative_probs > top_p
        if min_tokens_to_keep > 1:
            sorted_indices_to_remove[..., :min_tokens_to_keep] = 0
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = 0
        indices_to_remove = sorted_indices_to_remove.scatter(-1, sorted_indices, sorted_indices_to_remove)
        logits[indices_to_remove] = filter_value
    return logits


def rar_cfg_table(N: int, g: float, pw: float) -> torch.Tensor:
    """w_i for i = 0..N-1 computed with exactly the float32 torch ops of RAR.generate (CPU)."""
    out = torch.empty(N, dtype=torch.float32)
    for step in range(N):
        scale_pow = torch.ones((1)) * pw
        scale_step = (1 - torch.cos(((step / N) ** scale_pow) * torch.pi)) * 1 / 2
        out[step] = ((g - 1) * scale_step + 1)[0]
    return out


# ----------------------------------------------------------------------------------------------- base adapter
class BaseAdapter(nn.Module):
    """Common cache / mask / processing logic.  Subclasses define _embed, _layers, _head and the state-dict names."""

    name = "base"
    V: int
    N: int
    Tc: int

    def __init__(self):
        super().__init__()
        self.scfg = SamplingConfig()
        self.rows = 2
        self._cfg_w = None           # [N] float32 CFG weight per predicted token index (device)
        self.cache_k = None
        self.cache_v = None

    # ---------------------------------------------------------------- setup
    @property
    def LMAX(self):
        return self.Tc + self.N - 1

    @property
    def TRASH(self):
        return self.LMAX

    @property
    def device(self):
        return next(self.parameters()).device

    @property
    def dtype(self):
        return next(self.parameters()).dtype

    def set_sampling(self, scfg: SamplingConfig):
        self.scfg = scfg
        self.rows = 2 if self._uses_cfg() else 1
        if scfg.cfg_pow is not None:
            w = rar_cfg_table(self.N, scfg.cfg, scfg.cfg_pow)
        else:
            w = torch.full((self.N,), float(scfg.cfg), dtype=torch.float32)
        self._cfg_w = w.to(self.device)
        self._alloc_cache()

    def _uses_cfg(self):
        return self.scfg.cfg > 1.0 or self.scfg.cfg_pow is not None

    def _alloc_cache(self):
        L = self.n_layer
        shape = (L, self.rows, self.n_head, self.LMAX + 1, self.head_dim)
        if self.cache_k is None or tuple(self.cache_k.shape) != shape or self.cache_k.device != self.device \
                or self.cache_k.dtype != self.dtype:
            self.cache_k = torch.zeros(shape, dtype=self.dtype, device=self.device)
            self.cache_v = torch.zeros(shape, dtype=self.dtype, device=self.device)

    def reset_cache(self):
        self.cache_k.zero_()
        self.cache_v.zero_()

    # ---------------------------------------------------------------- attention on the static cache
    def _attend(self, layer, q, k, v, slots, pos, kv_len):
        """q,k,v: [R, H, S, Dh] (compute dtype). Writes k,v at `slots`, attends to cache[:kv_len] with key <= pos."""
        ck = self.cache_k[layer]
        cv = self.cache_v[layer]
        ck.index_copy_(2, slots, k)
        cv.index_copy_(2, slots, v)
        keys = ck[:, :, :kv_len]
        vals = cv[:, :, :kv_len]
        mask = torch.arange(kv_len, device=q.device)[None, :] <= pos[:, None]      # [S, kv_len] bool
        return F.scaled_dot_product_attention(q, keys, vals, attn_mask=mask)

    # ---------------------------------------------------------------- public forward
    @torch.no_grad()
    def forward(self, tokens, pos, slots=None, kv_len=None):
        """tokens, pos, slots: LongTensor[S] on device; kv_len: python int (default max(pos)+1 needs the caller to
        know it; engine passes it).  Returns (lc, lu) fp32 [S, V] (lu None without CFG)."""
        if slots is None:
            slots = pos
        if kv_len is None:
            kv_len = int(pos.max().item()) + 1
        logits = self._forward_rows(tokens, pos, slots, kv_len)        # [R, S, V] fp32
        if self.rows == 2:
            return logits[0], logits[1]
        return logits[0], None

    def process(self, lc, lu, tok_idx):
        """Official logit processing for rows predicting image-token indices tok_idx [S] (LongTensor on device)."""
        s = self.scfg
        if lu is not None:
            w = self._cfg_w[tok_idx][:, None]
            z = lu + (lc - lu) * w
        else:
            z = lc
        t = s.temperature
        if s.temp_floor is not None:
            t = max(t, s.temp_floor)
        if t != 1.0:
            z = z / t
        if s.top_k > 0 or s.top_p < 1.0:
            z = top_k_top_p_filtering(z, top_k=s.top_k, top_p=s.top_p)
        return z

    # ---------------------------------------------------------------- full (cache-free) forward, tests / enumeration
    @torch.no_grad()
    def forward_full(self, tokens, labels):
        """tokens [B, n] (image tokens 0..n-1), labels [B].  Cache-free causal forward over [prefix, t_0..t_{n-1}].
        Returns (lc, lu): [B, n+1, V] fp32 = conditionals of tokens 0..n (lu None without CFG)."""
        raise NotImplementedError


# ----------------------------------------------------------------------------------------------- small helpers
class RMSNorm(nn.Module):
    """LlamaGen / IBQ RMSNorm: normalise in fp32, cast back, multiply weight."""

    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        xf = x.float()
        out = (xf * torch.rsqrt(torch.mean(xf * xf, dim=-1, keepdim=True) + self.eps)).type_as(x)
        return out * self.weight


def precompute_freqs_cis_2d(grid_h: int, grid_w: int, n_elem: int, base: float = 10000, cls_token_num: int = 1):
    """LlamaGen/IBQ precompute_freqs_cis_2d generalised to a grid_h x grid_w grid (identical for square grids).
    Returns [cls_token_num + grid_h*grid_w, n_elem//2, 2] (cos, sin); the class rows are ZERO (official quirk)."""
    half_dim = n_elem // 2
    freqs = 1.0 / (base ** (torch.arange(0, half_dim, 2)[: (half_dim // 2)].float() / half_dim))
    fr = torch.outer(torch.arange(grid_h, device=freqs.device), freqs)
    fc = torch.outer(torch.arange(grid_w, device=freqs.device), freqs)
    freqs_grid = torch.concat([
        fr[:, None, :].expand(-1, grid_w, -1),
        fc[None, :, :].expand(grid_h, -1, -1),
    ], dim=-1)
    cache_grid = torch.stack([torch.cos(freqs_grid), torch.sin(freqs_grid)], dim=-1)
    cache = cache_grid.flatten(0, 1)
    return torch.cat([torch.zeros(cls_token_num, n_elem // 2, 2), cache])


def apply_rotary_emb(x, freqs_cis):
    """x: [R, S, H, Dh]; freqs_cis [S, Dh//2, 2].  Interleaved pairs, computed in fp32 (official); returns fp32."""
    xshaped = x.float().reshape(*x.shape[:-1], -1, 2)
    fc = freqs_cis.view(1, xshaped.size(1), 1, xshaped.size(3), 2).to(xshaped.dtype)
    x_out2 = torch.stack([
        xshaped[..., 0] * fc[..., 0] - xshaped[..., 1] * fc[..., 1],
        xshaped[..., 1] * fc[..., 0] + xshaped[..., 0] * fc[..., 1],
    ], dim=-1)
    return x_out2.flatten(3)


# ----------------------------------------------------------------------------------------------- checkpoint io
def sha256_file(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def load_state_dict_any(path, mmap=True):
    """Official .pt/.bin/.ckpt (torch zip, weights_only) or our converted .safetensors.  Returns a flat dict."""
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file
        return load_file(path)
    try:
        sd = torch.load(path, map_location="cpu", weights_only=True, mmap=mmap)
    except TypeError:                       # very old torch without mmap
        sd = torch.load(path, map_location="cpu", weights_only=True)
    for k in ("model", "state_dict"):
        if isinstance(sd, dict) and k in sd and isinstance(sd[k], dict):
            sd = sd[k]
    return sd


def strip_prefix(sd, prefix):
    if not prefix:
        return dict(sd)
    return {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}
