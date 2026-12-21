"""LlamaGen-384 wrapper vs the official sampler (CPU, fp32).

Official = FoundationVision/LlamaGen @ ce98ec4 (an unmodified clone): GPT_models[GPT-<size>] loaded from
c2i_<size>_384.pt, autoregressive/models/generate.generate (prefill + KV-cache decode, cfg 1.5, T 1, top_k 0,
top_p 1.0); its sample() is wrapped only to record the fp32 logits it receives (after CFG) and the fp32 probs it
returns.  Ours = wrappers.LlamaGenC2I.dists on the official tokens (cache-free path forward, process, float64
softmax).  Also: path batching (official sequence + 3 random sequences) and from_pos slicing.
Usage: python src/tests/test_wrapper_llamagen.py --repo <LlamaGen clone> --weights <dir with c2i_<size>_384.pt>
       [--size B] [--m 40] [--labels 207 980]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import torch  # noqa: E402

import wrappers as W  # noqa: E402


def load_file_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def official_model(repo, size, wpath):
    pkg = types.ModuleType("utils"); pkg.__path__ = []
    sys.modules["utils"] = pkg
    load_file_module("utils.drop_path", os.path.join(repo, "utils", "drop_path.py"))
    gpt = load_file_module("ref_llamagen_gpt", os.path.join(repo, "autoregressive", "models", "gpt.py"))
    gen = load_file_module("ref_llamagen_generate", os.path.join(repo, "autoregressive", "models", "generate.py"))
    model = gpt.GPT_models[f"GPT-{size}"](vocab_size=16384, block_size=576, num_classes=1000, cls_token_num=1,
                                          model_type="c2i")
    sd = dict(torch.load(wpath, map_location="cpu", weights_only=True, mmap=True)["model"])
    stored = sd.pop("freqs_cis")
    torch.testing.assert_close(stored, model.freqs_cis)
    model.load_state_dict(sd, strict=True, assign=True)
    return model.float().eval(), gen


def official_sample(model, gen, label, m, seed, cfg=1.5):
    rec_z, rec_p = [], []
    orig = gen.sample

    def wrapped(logits, temperature=1.0, top_k=0, top_p=1.0, sample_logits=True):
        assert top_k == 0 and top_p == 1.0
        idx, probs = orig(logits, temperature=temperature, top_k=top_k, top_p=top_p, sample_logits=sample_logits)
        rec_z.append((logits[:, -1, :] / max(temperature, 1e-5)).clone())
        rec_p.append(probs.clone())
        return idx, probs
    gen.sample = wrapped
    try:
        torch.manual_seed(seed)
        seq = gen.generate(model, torch.tensor([label]), m, cfg_scale=cfg, cfg_interval=-1, temperature=1.0, top_k=0,
                           top_p=1.0, sample_logits=True)
    finally:
        gen.sample = orig
    assert seq.shape == (1, m) and len(rec_p) == m
    return seq.long(), torch.stack(rec_z, 1), torch.stack(rec_p, 1)


def main():
    ap = argparse.ArgumentParser()
    repo_root = os.path.dirname(os.path.dirname(HERE))
    ap.add_argument("--repo", default=os.environ.get("LLAMAGEN_REPO", os.path.join(repo_root, "third_party", "LlamaGen")))
    ap.add_argument("--weights", default=os.environ.get("LLAMAGEN_WEIGHTS", os.path.join(repo_root, "checkpoints",
                                                                                         "llamagen")))
    ap.add_argument("--size", default="B")
    ap.add_argument("--m", type=int, default=40)
    ap.add_argument("--labels", type=int, nargs="+", default=[207, 980])
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", default=os.path.join(HERE, "results_wrapper_llamagen.json"))
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_grad_enabled(False)
    wpath = os.path.join(a.weights, f"c2i_{a.size}_384.pt")
    off, gen = official_model(a.repo, a.size, wpath)
    ours = W.LlamaGenC2I(a.size, wpath, "cpu")
    res = dict(size=a.size, weights=wpath, sampling=ours.sampling, cases=[])
    for i, label in enumerate(a.labels):
        t0 = time.time()
        ids, z_off, p_off = official_sample(off, gen, label, a.m, 712000 + i)
        t1 = time.time()
        seq = ids[:, : a.m - 1]
        lc, lu = ours.m.forward_full(seq, torch.tensor([label]))
        z = ours.m.process(lc[0], lu[0], torch.arange(a.m))[None]
        P = ours.dists(seq, label)
        tv = 0.5 * (P - p_off.double()).abs().sum(-1)
        c = dict(label=label, m=a.m, official_s=round(t1 - t0, 1), tokens=ids[0].tolist(),
                 max_abs_z=float((z - z_off).abs().max()), z_absmax=float(z_off.abs().max()),
                 max_abs_p_vs_official_fp32=float((P - p_off.double()).abs().max()),
                 max_abs_p_vs_softmax64_of_official_z=float((P - torch.softmax(z_off.double(), -1)).abs().max()),
                 max_tv=float(tv.max()), mean_tv=float(tv.mean()),
                 argmax_agree=int((P.argmax(-1) == p_off.argmax(-1)).sum()))
        g = torch.Generator().manual_seed(1 + i)
        batch = torch.cat([seq, torch.randint(0, ours.V, (3, a.m - 1), generator=g)])
        Pb = ours.dists(batch, label)
        k = a.m // 2
        c["max_abs_row0_in_batch_vs_alone"] = float((Pb[0] - P[0]).abs().max())
        c["max_abs_from_pos_vs_full"] = float((ours.dists(seq, label, from_pos=k)[0] - P[0, k:]).abs().max())
        c["max_abs_short_prefix_vs_full"] = float((ours.dists(seq[:, :k], label)[0] - P[0, : k + 1]).abs().max())
        c["random_rows_differ"] = float((Pb[1] - P[0]).abs().max())
        res["cases"].append(c)
        print(json.dumps(c), flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
