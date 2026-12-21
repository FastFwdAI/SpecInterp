"""Image generation backend of the quality experiments: one process, one CUDA GPU, one pair of speculative KV caches.

This is the generation code of the paper's quality runs (LlamaGen class-conditional and FlexAR text-conditional), with
the run-management parts (durable queue, locks, leases, checksums) removed.  Per sample:
    torch.manual_seed(seed)
    tokens = kv.engine.generate_kv(D, T, cond, branching, method, tree.TorchRNG(seed), n_tokens=N, node_logs=False,
                                   round_mode="batched")
    torch.manual_seed(decode_seed); image = decode(tokens, decode_seed)
LlamaGen: VQ-16 decode, bicubic resize to 256 x 256, uint8 = clamp(127.5 x + 128).  FlexAR: FlexTok decode under bf16
autocast with a device generator seeded with decode_seed, uint8 = clamp(round((x + 1) 127.5)).
Method 'ar' (the target model alone): kv.engine.run_ar_kv(T, cond, sampler='torchrng', rng=tree.TorchRNG(seed)) on
the same adapter, after torch.manual_seed(seed) (the protocol of the FlexAR AR endpoints of the paper).
"""
import copy
import os
from pathlib import Path
import sys

import numpy as np

SRC = Path(__file__).resolve().parents[1] / "src"


class Backend:
    def __init__(self, family, drafter, target, assets, precision="bf16", branching=(2, 2, 1, 1), threads=4,
                 formal_check=True):
        """family: 'llamagen' | 'flexar'; drafter: model size of the draft model (None: only method 'ar');
        assets: llamagen dict(weights, llamagen_repo, vq) | flexar dict(fx_root, flextok)."""
        if str(SRC) not in sys.path:
            sys.path.insert(0, str(SRC))
        os.environ.setdefault("SPECTREE_ADAPTERS_DIR", str(SRC / "lib" / "sjd"))
        import torch
        import tree
        from kv import engine, llamagen_kv

        self.torch, self.tree, self.engine = torch, tree, engine
        self.family, self.drafter, self.target = family, drafter, target
        self.branching = [int(k) for k in branching]
        torch.set_num_threads(int(threads))
        torch.set_grad_enabled(False)
        if not torch.cuda.is_available():
            raise RuntimeError("generation requires a CUDA GPU (use CUDA_VISIBLE_DEVICES to select one)")
        torch.cuda.set_device(0)
        dev = torch.device("cuda:0")
        self.device = dev
        sizes = [s for s in (drafter, target) if s is not None]
        if family == "llamagen":
            if precision != "bf16":
                raise ValueError("the LlamaGen quality protocol uses bf16")
            self.n_tokens, self.vocab = 576, 16384
            models = {s: llamagen_kv.load_module(s, str(Path(assets["weights"]) / f"c2i_{s}_384.pt"),
                                                dev, torch.bfloat16) for s in dict.fromkeys(sizes)}
            adapter = llamagen_kv.KVLlamaGen
            sys.path.insert(0, str(assets["llamagen_repo"]))
            from tokenizer.tokenizer_image.vq_model import VQ_models

            decoder = VQ_models["VQ-16"](codebook_size=16384, codebook_embed_dim=8)
            decoder.load_state_dict(torch.load(assets["vq"], map_location="cpu", weights_only=True)["model"],
                                    strict=True)
            decoder.eval().requires_grad_(False).to(dev)
            self.decode = lambda tokens, seed: decoder.decode_code(tokens[None], [1, 8, 24, 24])
        elif family == "flexar":
            from kv import flexar_kv
            from hydra.utils import instantiate
            import wrappers

            self.n_tokens, self.vocab = 256, 64000
            # Sampling settings come from each model's config.yaml; the paper's FlexAR runs use cfg_factor 1.5.
            self.generation = {}
            for s in dict.fromkeys(sizes):
                g = wrappers.flexar_config(s, assets["fx_root"]).generation
                self.generation[s] = dict(cfg_factor=float(g.cfg_factor), temperature=float(g.temperature),
                                          top_k=int(g.top_k), top_p=float(g.top_p))
                if formal_check and self.generation[s]["cfg_factor"] != 1.5:
                    raise ValueError(f"FlexAR-{s}: config.yaml has cfg_factor {self.generation[s]['cfg_factor']}, "
                                     f"the paper uses 1.5 (edit generation.cfg_factor, or pass --no-formal-check)")
            # Text is cached lazily, per prompt.
            models = flexar_kv.load_models(sizes, device=dev, prec=precision, root=assets["fx_root"])
            adapter = flexar_kv.KVFlexAR
            cfg = wrappers.flexar_config(target, assets["fx_root"])
            tc = copy.deepcopy(cfg.model.meta_model.models.image_tokenizer)
            tc.model_id = assets["flextok"]
            decoder = instantiate(tc).to(dev).eval()
            g = cfg.generation
            kwargs = dict(timesteps=int(g.get("timesteps", 25)),
                          guidance_scale=float(g.get("tokenizer_cfg_factor", 7.5)),
                          perform_norm_guidance=bool(g.get("tokenizer_perform_norm_guidance", True)),
                          num_keep_tokens=int(g.get("num_keep_tokens", 256)))
            if cfg.get("decode") is not None and cfg.decode.get("vae_image_sizes") is not None:
                kwargs["vae_image_sizes"] = cfg.decode.vae_image_sizes

            def decode(tokens, seed):
                rng = torch.Generator(device=dev).manual_seed(seed)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    return decoder.decode(data_dict={decoder.write_key: tokens[None]}, generator=rng,
                                          **kwargs)["decoded_images"]

            self.decode = decode
        else:
            raise ValueError(f"unknown family {family!r}")
        kw = dict(scratch=max(64, engine.required_scratch([self.branching], self.n_tokens)),
                  graphs=True, graph_bucket=64, strict_graphs=True, attn="sdpa", sdpa_backend="auto", chain_fast=True)
        self.D = engine.KVRole(adapter(models[drafter], size=drafter, **kw), "drafter") if drafter else None
        self.T = engine.KVRole(adapter(models[target], size=target, **kw), "target")
        if self.T.N != self.n_tokens or self.T.V != self.vocab:
            raise ValueError("Model dimensions disagree with the quality protocol")
        import round_gpu
        round_gpu.MAX_GRAPHS = max(round_gpu.MAX_GRAPHS, 512)
        # Graphs are captured lazily as each conditioning is encountered (this is not a timing measurement).
        import tilt_mcsd
        cfg = tilt_mcsd.configuration()
        if formal_check:
            assert cfg["fused"] and cfg["grid"] == 16 and cfg["rounds"] == 2 and cfg["gate"] == 0, \
                f"not the paper's SpecInterp settings: {cfg} (pass --no-formal-check to run anyway)"
        self.description = dict(tilt_configuration=cfg, generation=getattr(self, "generation", None),
                                torch=torch.__version__, cuda=torch.version.cuda,
                                gpu=torch.cuda.get_device_name(0),
                                drafter=self.D.kv.describe() if self.D else None, target=self.T.kv.describe(),
                                batch_size=1, branching=self.branching)

    def generate(self, method, cond, seed, decode_seed):
        """(pixels uint8 [256, 256, 3], tokens int32 [N], stats dict) of one sample."""
        torch = self.torch
        torch.manual_seed(seed)
        with torch.inference_mode():
            if method == "ar":
                tokens, info = self.engine.run_ar_kv(self.T.kv, cond, n_tokens=self.n_tokens, seed=seed,
                                                     sampler="torchrng", rng=self.tree.TorchRNG(seed))
                stats = dict(rounds=self.n_tokens, tokens=self.n_tokens, tokens_per_round=1.0, accepted=0,
                             drafter_passes=0, target_passes=self.n_tokens, tau=1.0)
            else:
                if self.D is None:
                    raise ValueError(f"method {method!r} needs a drafter")
                tokens, rounds = self.engine.generate_kv(
                    self.D, self.T, cond, self.branching, method, self.tree.TorchRNG(seed),
                    n_tokens=self.n_tokens, node_logs=False, round_mode="batched")
                stats = self.engine.summarize(rounds)
                # Online per-node logging is disabled: the empty node-log KL sum is not a measured zero divergence.
                stats.pop("kl_sum", None)
                stats["fast_planned"] = sum(r.get("fast", {}).get("planned", 0) for r in rounds)
                stats["fast_fallbacks"] = sum(r.get("fast", {}).get("fallbacks", 0) for r in rounds)
            # Independent decoder seed: the decode does not depend on the generation RNG consumption.
            torch.manual_seed(decode_seed)
            image = self.decode(tokens, decode_seed).float()
            if not torch.isfinite(image).all():
                raise ValueError("Nonfinite decoded image")
            if self.family == "llamagen":
                image = torch.nn.functional.interpolate(image, (256, 256), mode="bicubic", align_corners=False)
                image = (127.5 * image + 128).clamp(0, 255).to(torch.uint8)
            else:
                image = ((image + 1) * 127.5).round().clamp(0, 255).to(torch.uint8)
            pixels = image[0].permute(1, 2, 0).cpu().numpy()
            token_array = tokens.cpu().numpy().astype(np.int32)
            stats["node_diagnostics_enabled"] = False
            return pixels, token_array, stats
