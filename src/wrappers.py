"""Model wrappers for tree.py: dists(seqs, cond, from_pos=0) -> float64 [B, n + 1 - from_pos, V].

Every row of seqs is one root-to-node path (committed prefix + path tokens).  Each wrapper runs ONE cache-free causal
forward of the whole batch with the model's own conditioning and CFG rows, applies the model's official logit
processing in fp32, and returns softmax(z.double()) at the requested positions (output index i = law of token
from_pos + i given seqs[:, :from_pos + i]).  fp32 weights, TF32 off.

LlamaGenC2I  LlamaGen c2i 384 (vocab 16384, 576 tokens, 24 x 24 grid) through our adapter
             (lib/sjd/adapters/llamagen.py: forward_full = cache-free forward over [class, tokens] for the rows
             [cond; null class], process = official CFG z = lu + (lc - lu) * 1.5, T = 1, no top-k / top-p; preset
             fid384).  cond = class label (int).
FlexAR       FlexAR T2I (vocab 64000, 256 tokens) built exactly as the official sampler flex_tokens.py builds it
             (hydra instantiate of config.yaml, image tokenizer dropped, local flan-t5-xl, strict key check,
             generation mode, ImageGenerationWrapper) and fed exactly as generate_ids feeds it: text rows
             [prompt, ""] encoded once, image-model rows [cond x B; uncond x B], cross-attention mask sliced to
             n + 1, tokens under 'pred_image_token_ids'; z = l_u + cfg (l_c - l_u), cfg / temperature / top-k /
             top-p from config.yaml 'generation' (the official files: 3.0 / 1.0 / 0 / 0.0, identical for all sizes; the
             CFG scale actually used is whatever the config.yaml under the weights root says).  cond = prompt.

Paths: SPECTREE_ADAPTERS_DIR (default lib/sjd, the directory holding the 'adapters' package) and SPECTREE_FX_ROOT
(FlexAR weights root with weights/flexar/<size>/{config.yaml, model.safetensors} and weights/text/flan-t5-xl;
default <repo>/checkpoints/flexar).
"""
from __future__ import annotations

import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))


def strict_fp32():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


# ------------------------------------------------------------------------------------------------ LlamaGen
def _adapters():
    for d in (os.environ.get("SPECTREE_ADAPTERS_DIR"), os.path.join(HERE, "lib", "sjd")):
        if d and os.path.isdir(os.path.join(d, "adapters")):
            if d not in sys.path:
                sys.path.insert(0, d)
            import adapters
            return adapters
    raise ImportError("adapters package not found")


class LlamaGenC2I:
    V = 16384
    N = 576

    def __init__(self, size, weights, device="cpu"):
        strict_fp32()
        A = _adapters()
        self.size = size
        self.weights = weights
        self.device = torch.device(device)
        self.m = A.build("llamagen", weights, preset="fid384", device=self.device, dtype=torch.float32, size=size,
                         grid=24)
        self.m.eval()
        assert (self.m.V, self.m.N, self.m.Tc, self.m.rows) == (self.V, self.N, 1, 2)
        self.sampling = self.m.scfg.describe()

    @torch.no_grad()
    def dists(self, seqs, cond, from_pos=0):
        B, n = seqs.shape
        assert n + 1 <= self.N + 1 and 0 <= from_pos <= n
        labels = torch.full((B,), int(cond), dtype=torch.long, device=self.device)
        lc, lu = self.m.forward_full(seqs.to(self.device), labels)               # [B, n+1, V] fp32 each
        S = n + 1 - from_pos
        lc = lc[:, from_pos:].reshape(B * S, self.V)
        lu = lu[:, from_pos:].reshape(B * S, self.V)
        idx = torch.arange(from_pos, n + 1, device=self.device).repeat(B).clamp(max=self.N - 1)
        z = self.m.process(lc, lu, idx)
        return torch.softmax(z.double(), -1).reshape(B, S, self.V)


# ------------------------------------------------------------------------------------------------ FlexAR
FX_ROOT = os.environ.get("SPECTREE_FX_ROOT", os.path.join(os.path.dirname(HERE), "checkpoints", "flexar"))


def flexar_config(size, root=FX_ROOT):
    from omegaconf import OmegaConf
    return OmegaConf.load(os.path.join(root, "weights/flexar", size, "config.yaml"))


class FlexAR:
    V = 64000
    N = 256

    def __init__(self, size, device="cpu", root=FX_ROOT, dtype=torch.float32):
        """dtype=torch.float64 is a numerical diagnostic only (the whole net in float64, logits kept in float64)."""
        strict_fp32()
        from hydra.utils import instantiate
        from safetensors.torch import load_file
        from flextok_ar.model.generation import ImageGenerationWrapper
        from flextok_ar.utils.helpers import set_generation_mode
        self.size = size
        self.device = torch.device(device)
        base = os.path.join(root, "weights/flexar", size)
        cfg = flexar_config(size, root)
        mc = cfg.model.meta_model
        del mc.models["image_tokenizer"]                      # generation never calls it (flex_tokens.py)
        mc.models.text_encoder.t5_embedder.hf_hub_path = os.path.join(root, "weights/text/flan-t5-xl")
        net = instantiate(mc)
        sd = load_file(os.path.join(base, "model.safetensors"))
        missing, extra = net.load_state_dict(sd, strict=False)
        del sd
        bad = [k for k in missing + extra if not ("t5_embedder" in k or "image_tokenizer" in k)]
        assert not bad, bad[:8]
        self.dtype = dtype
        net = net.to(dtype).eval()
        if dtype != torch.float32:            # l3m LayerNormFP32 normalises in fp32 by design and needs fp32 weights
            for mod in net.modules():
                if type(mod).__name__ == "LayerNormFP32":
                    mod.float()
        set_generation_mode(net, mode=True)
        self.model = ImageGenerationWrapper(net, model_type=cfg.generation.model_type).to(self.device).eval()
        g = cfg.generation
        self.gen = dict(cfg_factor=float(g.cfg_factor), temperature=float(g.temperature), top_k=int(g.top_k),
                        top_p=float(g.top_p))
        assert self.gen["top_k"] == 0 and self.gen["top_p"] == 0.0, self.gen     # no filtering in the official setting
        pre = self.model.get_image_model().preprocessor
        assert pre.embedding.num_embeddings == self.V and self.model.get_image_model().head.write_key
        assert int(pre.num_tokens) == self.N
        self.sampling = dict(self.gen)
        self._text = {}

    def share_text_encoder(self, other):
        """use other's T5 encoder module (same frozen flan-t5-xl; weights compared first).  The size-specific MLP
        projection stays this model's own."""
        a = self.model.get_text_encoder().t5_embedder
        b = other.model.get_text_encoder().t5_embedder
        sa, sb = a.model.state_dict(), b.model.state_dict()
        assert sa.keys() == sb.keys() and all(torch.equal(sa[k].cpu(), sb[k].cpu()) for k in sa)
        assert (a.max_length, a.decoder_seqlen) == (b.max_length, b.decoder_seqlen)
        a.model = b.model
        self._text = {}

    @torch.inference_mode()
    def text(self, prompt):
        if prompt not in self._text:
            te = self.model.get_text_encoder()
            dd = {te.read_key: [prompt, te.singleton_value]}               # [cond, uncond] exactly as generate_ids
            dd = self.model.model(dd, model_name=self.model.text_encoder_name)
            self._text[prompt] = (dd[te.text_embeddings_write_key], dd[te.text_embeddings_mask_write_key])
        return self._text[prompt]

    @torch.inference_mode()
    def logits(self, seqs, prompt):
        """official generation-mode forward for B paths: returns (l_cond, l_uncond) [B, n+1, V] (fp32)."""
        B, n = seqs.shape
        assert n + 1 <= self.N
        te = self.model.get_text_encoder()
        emb, mask = self.text(prompt)
        dd = {te.text_embeddings_write_key: torch.cat([emb[0:1].repeat(B, 1, 1), emb[1:2].repeat(B, 1, 1)]),
              te.text_embeddings_mask_write_key: torch.cat([mask[0:1, : n + 1].repeat(B, 1, 1),
                                                            mask[1:2, : n + 1].repeat(B, 1, 1)]),
              self.model.read_key: seqs.to(self.device).long().repeat(2, 1)}
        dd = self.model.model(dd, model_name=self.model.image_model_name)
        lg = dd[self.model.get_image_model().head.write_key]
        lg = lg.float() if self.dtype == torch.float32 else lg            # generate_ids: logits.float()
        assert lg.shape == (2 * B, n + 1, self.V), lg.shape
        return lg[:B], lg[B:]

    def process(self, lc, lu):
        z = lu + self.gen["cfg_factor"] * (lc - lu)                        # generate_ids: l_u + cfg (l_c - l_u)
        return z / self.gen["temperature"]                                  # sample_with_top_k_top_p: / T

    @torch.inference_mode()
    def dists(self, seqs, cond, from_pos=0):
        lc, lu = self.logits(seqs, cond)
        z = self.process(lc[:, from_pos:], lu[:, from_pos:])
        return torch.softmax(z.double(), -1)
