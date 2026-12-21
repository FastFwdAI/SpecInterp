"""Model adapters: pure-torch c2i AR models with a static, block-causal KV cache (see common.py for the contract)."""
from __future__ import annotations

from . import llamagen
from .common import SamplingConfig

MODELS = {"llamagen": llamagen}


def build(model: str, weights: str, preset: str = "fid", device="cpu", dtype=None, **overrides):
    import torch
    mod = MODELS[model]
    return mod.build(weights, preset=preset, device=device, dtype=dtype or torch.bfloat16, **overrides)


def presets(model: str):
    return MODELS[model].PRESETS
