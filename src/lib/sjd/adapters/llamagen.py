"""LlamaGen c2i (FoundationVision/LlamaGen @ ce98ec4, autoregressive/models/gpt.py), pure torch, static KV cache.

Architecture (GPT-L: 24 layers, dim 1024, 16 heads x 64, SwiGLU 2816, RMSNorm eps 1e-5, untied head):
  position 0 = class embedding (null class = num_classes = 1000), position 1+n = image token n;
  2D RoPE table with an all-ZERO row for the class position (q, k of the class token are zeroed in every layer; v is
  not) -- copied from the official code, NOT an identity rotation;  CFG in logit space, rows [cond; null].
State-dict keys are the official ones (checkpoint {'model': sd}); strict loading.
Official FID config of c2i_L_256 (README FID 3.80 / paper Tab. 8): cfg 1.75, top-k 0, top-p 1.0, T 1.0.
Demo config (sample_c2i.py): cfg 4.0, top-k 2000.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import (BaseAdapter, RMSNorm, SamplingConfig, apply_rotary_emb, find_multiple, load_state_dict_any,
                     precompute_freqs_cis_2d, strip_prefix)

PRESETS = {
    # official FID setting of c2i_L_256 (README / paper Table 8, FID 3.80)
    "fid": SamplingConfig(cfg=1.75, temperature=1.0, temp_floor=1e-5, top_k=0, top_p=1.0),
    # official demo (sample_c2i.py / app.py)
    "demo": SamplingConfig(cfg=4.0, temperature=1.0, temp_floor=1e-5, top_k=2000, top_p=1.0),
    # the setting of the 384 endpoint runs (default of the official batch sampler, every size, AR and SJD alike)
    "fid384": SamplingConfig(cfg=1.5, temperature=1.0, temp_floor=1e-5, top_k=0, top_p=1.0),
}

CONFIGS = {
    "L": dict(dim=1024, n_layer=24, n_head=16),
    "B": dict(dim=768, n_layer=12, n_head=12),
    "XL": dict(dim=1280, n_layer=36, n_head=20),
    "XXL": dict(dim=1536, n_layer=48, n_head=24),
    "3B": dict(dim=3200, n_layer=24, n_head=32),
}


class _Attention(nn.Module):
    def __init__(self, dim, n_head):
        super().__init__()
        self.wqkv = nn.Linear(dim, 3 * dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)


class _FFN(nn.Module):
    def __init__(self, dim, multiple_of=256):
        super().__init__()
        hidden = find_multiple(int(2 * (4 * dim) / 3), multiple_of)
        self.w1 = nn.Linear(dim, hidden, bias=False)
        self.w3 = nn.Linear(dim, hidden, bias=False)
        self.w2 = nn.Linear(hidden, dim, bias=False)


class _Block(nn.Module):
    def __init__(self, dim, n_head, eps, multiple_of):
        super().__init__()
        self.attention = _Attention(dim, n_head)
        self.feed_forward = _FFN(dim, multiple_of)
        self.attention_norm = RMSNorm(dim, eps)
        self.ffn_norm = RMSNorm(dim, eps)


class _ClsEmb(nn.Module):
    def __init__(self, n, dim):
        super().__init__()
        self.embedding_table = nn.Embedding(n, dim)


class LlamaGenC2I(BaseAdapter):
    name = "llamagen"

    def __init__(self, dim=1024, n_layer=24, n_head=16, vocab_size=16384, num_classes=1000, grid=(16, 16),
                 norm_eps=1e-5, rope_base=10000, multiple_of=256):
        super().__init__()
        self.dim, self.n_layer, self.n_head = dim, n_layer, n_head
        self.head_dim = dim // n_head
        self.V = vocab_size
        self.num_classes = num_classes
        self.null_id = num_classes
        self.grid = grid
        self.rope_base = rope_base
        self.N = grid[0] * grid[1]
        self.Tc = 1
        self.cls_embedding = _ClsEmb(num_classes + 1, dim)
        self.tok_embeddings = nn.Embedding(vocab_size, dim)
        self.layers = nn.ModuleList([_Block(dim, n_head, norm_eps, multiple_of) for _ in range(n_layer)])
        self.norm = RMSNorm(dim, norm_eps)
        self.output = nn.Linear(dim, vocab_size, bias=False)
        self.register_buffer("freqs_cis", precompute_freqs_cis_2d(grid[0], grid[1], self.head_dim, rope_base, 1),
                             persistent=False)
        self.register_buffer("cond_rows", torch.zeros(2, dim), persistent=False)

    # ---------------------------------------------------------------- loading
    @classmethod
    def from_checkpoint(cls, path, size="L", device="cpu", dtype=torch.bfloat16, mmap=True, grid=16):
        sd = dict(load_state_dict_any(path, mmap=mmap))
        sd = strip_prefix(sd, "model.") if any(k.startswith("model.") for k in sd) else sd
        stored_rope = sd.pop("freqs_cis", None)         # the 384 checkpoints carry the official table
        with torch.device("meta"):
            m = cls(**CONFIGS[size], grid=(grid, grid))
        m.load_state_dict(sd, strict=True, assign=True)
        m.freqs_cis = precompute_freqs_cis_2d(m.grid[0], m.grid[1], m.head_dim, m.rope_base, 1)
        if stored_rope is not None and not (stored_rope.shape == m.freqs_cis.shape and
                                            torch.allclose(stored_rope.float(), m.freqs_cis, atol=1e-6, rtol=0.0)):
            raise ValueError(f"RoPE table of {path} differs from grid {grid}: {tuple(stored_rope.shape)}")
        m.cond_rows = torch.zeros(2, m.dim)
        return m.to(device=device, dtype=dtype)

    def to(self, *args, **kwargs):
        m = super().to(*args, **kwargs)
        # The RoPE table must stay EXACT fp32 (official: a plain attribute computed in fp32 in setup_caches).
        # super().to(dtype=bf16) has just rounded the buffer, so recompute it instead of casting back.
        m.freqs_cis = precompute_freqs_cis_2d(m.grid[0], m.grid[1], m.head_dim, m.rope_base, 1).to(m.freqs_cis.device)
        return m

    # ---------------------------------------------------------------- condition
    @torch.no_grad()
    def set_condition(self, label: int):
        ids = torch.tensor([label, self.null_id][: self.rows], device=self.device)
        self.cond_rows[: self.rows].copy_(self.cls_embedding.embedding_table.weight[ids])
        self.reset_cache()

    # ---------------------------------------------------------------- core
    def _embed(self, tokens, pos):
        tok = self.tok_embeddings.weight[tokens.clamp(0, self.V - 1)]               # [S, C]
        R = self.rows
        x = tok.unsqueeze(0).expand(R, -1, -1)
        is_cls = (pos < self.Tc)[None, :, None]
        return torch.where(is_cls, self.cond_rows[:R, None, :], x)

    def _layer(self, li, blk, x, fc, pos, slots, kv_len):
        R, S, C = x.shape
        H, Dh = self.n_head, self.head_dim
        h = blk.attention_norm(x)
        q, k, v = blk.attention.wqkv(h).split([C, C, C], dim=-1)
        q = apply_rotary_emb(q.view(R, S, H, Dh), fc).type_as(x)
        k = apply_rotary_emb(k.view(R, S, H, Dh), fc).type_as(x)
        v = v.view(R, S, H, Dh)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
        o = self._attend(li, q, k, v, slots, pos, kv_len)
        o = o.transpose(1, 2).contiguous().view(R, S, C)
        h = x + blk.attention.wo(o)
        a = blk.ffn_norm(h)
        ff = blk.feed_forward
        return h + ff.w2(F.silu(ff.w1(a)) * ff.w3(a))

    def _forward_rows(self, tokens, pos, slots, kv_len):
        x = self._embed(tokens, pos)
        fc = self.freqs_cis[pos]
        for li, blk in enumerate(self.layers):
            x = self._layer(li, blk, x, fc, pos, slots, kv_len)
        return self.output(self.norm(x)).float()

    # ---------------------------------------------------------------- cache-free reference forward
    @torch.no_grad()
    def forward_full(self, tokens, labels):
        B, n = tokens.shape
        R = self.rows
        lab = [labels] + ([torch.full_like(labels, self.null_id)] if R == 2 else [])
        outs = []
        for lb in lab:
            cls = self.cls_embedding.embedding_table.weight[lb][:, None, :]
            x = torch.cat([cls, self.tok_embeddings.weight[tokens]], dim=1)
            S = n + 1
            fc = self.freqs_cis[:S]
            for blk in self.layers:
                C, H, Dh = self.dim, self.n_head, self.head_dim
                h = blk.attention_norm(x)
                q, k, v = blk.attention.wqkv(h).split([C, C, C], dim=-1)
                q = apply_rotary_emb(q.view(B, S, H, Dh), fc).type_as(x).transpose(1, 2)
                k = apply_rotary_emb(k.view(B, S, H, Dh), fc).type_as(x).transpose(1, 2)
                v = v.view(B, S, H, Dh).transpose(1, 2)
                o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                x = x + blk.attention.wo(o.transpose(1, 2).reshape(B, S, C))
                a = blk.ffn_norm(x)
                ff = blk.feed_forward
                x = x + ff.w2(F.silu(ff.w1(a)) * ff.w3(a))
            outs.append(self.output(self.norm(x)).float())
        return outs[0], (outs[1] if R == 2 else None)


def build(weights, preset="fid", device="cpu", dtype=torch.bfloat16, size="L", grid=16, **overrides):
    m = LlamaGenC2I.from_checkpoint(weights, size=size, device=device, dtype=dtype, grid=grid)
    m.eval()
    scfg = SamplingConfig(**{**PRESETS[preset].__dict__, **overrides})
    m.set_sampling(scfg)
    return m


def tiny(V=8, grid=(2, 3), dim=32, n_layer=2, n_head=2, num_classes=4, seed=0, sharp=3.0):
    """Random tiny LlamaGen for CPU tests (multiple_of=8 keeps the FFN small)."""
    g = torch.Generator().manual_seed(seed)
    m = LlamaGenC2I(dim=dim, n_layer=n_layer, n_head=n_head, vocab_size=V, num_classes=num_classes, grid=grid,
                    multiple_of=8)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if p.dim() >= 2:
                p.copy_(torch.randn(p.shape, generator=g) * 0.3)
            else:
                p.copy_(1.0 + 0.1 * torch.randn(p.shape, generator=g))
        m.output.weight.mul_(sharp)
    return m.float().eval()
