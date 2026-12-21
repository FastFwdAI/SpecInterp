"""FlexAR wrapper vs the official sampler (CPU, fp32).

1. family check: config.yaml of 113M / 382M / 1B / 3B -> image vocabulary (codebook_size, head out_features, image
   tokenizer id, token grid), text conditioning (T5 path, encoder_seqlen_max, decoder_seqlen, text_dim, mask key),
   generation settings; safetensors header shapes of the token embedding and the head; whether the weights exist.
2. official generate_ids (flextok_ar.model.generation, unmodified; sample_with_top_k_top_p is wrapped only to record
   its input logits and its fp32 probabilities) for one prompt (--prompt), m tokens, CPU generator;
   wrappers.FlexAR.dists on the sampled tokens; max |diff| of processed logits and probabilities at positions 0..m-1.
3. path batching: the official sequence inside a batch with 3 random sequences = alone; from_pos slicing = full call.
Usage: SPECTREE_FX_ROOT=<FlexAR weights root> python src/tests/test_wrapper_flexar.py [--size 113M] [--m 24] [--out ...]
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import torch  # noqa: E402

import wrappers as W  # noqa: E402


def st_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n))


def family_check(root):
    rows = {}
    for size in ("113M", "382M", "1B", "3B"):
        cfg = W.flexar_config(size, root)
        mm = cfg.model.meta_model.models
        ar = mm.ar_image_model
        t5 = mm.text_encoder.t5_embedder
        r = dict(codebook=int(ar.preprocessor.codebook_size), head_out=int(ar.head.out_features),
                 grid=list(ar.preprocessor.token_grid_size), image_tokenizer=str(mm.image_tokenizer.model_id),
                 t5=str(t5.hf_hub_path), enc_len=int(t5.encoder_seqlen_max), dec_len=int(t5.decoder_seqlen),
                 text_dim=int(mm.text_encoder.mlp.text_dim), mask_key=str(ar.trunk.self_attn_mask_read_key),
                 enc_key=str(ar.trunk.encoder_output_key), model_type=str(cfg.generation.model_type),
                 gen={k: cfg.generation[k] for k in ("temperature", "top_k", "top_p", "cfg_factor", "num_keep_tokens")},
                 embed_dim=int(ar.trunk.embed_dim), blocks=int(ar.trunk.num_blocks))
        wf = os.path.join(root, "weights/flexar", size, "model.safetensors")
        r["weights_present"] = os.path.isfile(wf)
        if r["weights_present"]:
            h = st_header(wf)
            r["emb_shapes"] = {k: v["shape"] for k, v in h.items()
                               if k.endswith("embedding.weight") or ("head" in k and k.endswith("weight"))}
            r["t5_keys_in_ckpt"] = sum("t5_embedder" in k for k in h)
        rows[size] = r
    same = ("codebook", "head_out", "grid", "image_tokenizer", "t5", "enc_len", "dec_len", "text_dim", "mask_key",
            "enc_key", "model_type", "gen")
    agree = {k: len({json.dumps(rows[s][k], sort_keys=True, default=str) for s in rows}) == 1 for k in same}
    return rows, agree


def official(model, gen, prompt, m, seed):
    import flextok_ar.model.generation as G
    rec_z, rec_p = [], []
    orig = G.sample_with_top_k_top_p

    def wrapped(logits, temperature=1.0, top_k=0, top_p=0.0, **kw):
        assert top_k == 0 and top_p == 0.0
        z = logits / temperature
        rec_z.append(z[:, -1].clone())
        rec_p.append(z[:, -1].softmax(dim=-1).clone())                     # the fp32 probs multinomial receives
        return orig(logits=logits, temperature=temperature, top_k=top_k, top_p=top_p, **kw)
    G.sample_with_top_k_top_p = wrapped
    try:
        ids = model.generate_ids({"text": [prompt]}, sample=True, temperature=gen["temperature"], top_k=gen["top_k"],
                                 top_p=gen["top_p"], cfg_factor=gen["cfg_factor"], num_keep_tokens=m, num_samples=1,
                                 generator=torch.Generator().manual_seed(seed))
    finally:
        G.sample_with_top_k_top_p = orig
    assert len(rec_p) == m and ids.shape == (1, m)
    return ids.long(), torch.stack(rec_z, 1), torch.stack(rec_p, 1)          # [1, m], [1, m, V], [1, m, V]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="113M")
    ap.add_argument("--prompt", default="A cat stares at a television from close up.")
    ap.add_argument("--m", type=int, default=24)
    ap.add_argument("--seed", type=int, default=410000)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--f64-check", action="store_true")
    ap.add_argument("--out", default=os.path.join(HERE, "results_wrapper_flexar.json"))
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    root = W.FX_ROOT
    res = {}
    rows, agree = family_check(root)
    res["family"] = rows
    res["family_agree"] = agree
    print(json.dumps(res, default=str, indent=1), flush=True)
    prompt = a.prompt
    t0 = time.time()
    fx = W.FlexAR(a.size, "cpu")
    res["build_s"] = round(time.time() - t0, 1)
    res["sampling"] = fx.sampling
    t0 = time.time()
    ids, z_off, p_off = official(fx.model, fx.gen, prompt, a.m, a.seed)
    res["official_s"] = round(time.time() - t0, 1)
    seq = ids[:, : a.m - 1]
    t0 = time.time()
    lc, lu = fx.logits(seq, prompt)
    z = fx.process(lc, lu)                                                   # [1, m, V] fp32
    P = fx.dists(seq, prompt)                                                # [1, m, V] float64
    res["wrapper_s"] = round(time.time() - t0, 1)
    tv = 0.5 * (P - p_off.double()).abs().sum(-1)
    res["c"] = dict(prompt=prompt, m=a.m, tokens=ids[0].tolist(),
                    max_abs_z=float((z - z_off).abs().max()), z_absmax=float(z_off.abs().max()),
                    max_abs_p_vs_official_fp32=float((P - p_off.double()).abs().max()),
                    max_abs_p_vs_softmax64_of_official_z=float((P - torch.softmax(z_off.double(), -1)).abs().max()),
                    max_tv=float(tv.max()), mean_tv=float(tv.mean()),
                    argmax_agree=int((P.argmax(-1) == p_off.argmax(-1)).sum()))
    # path batching and from_pos slicing
    g = torch.Generator().manual_seed(1)
    batch = torch.cat([seq, torch.randint(0, fx.V, (3, a.m - 1), generator=g)])
    Pb = fx.dists(batch, prompt)
    k = a.m // 2
    Ps = fx.dists(seq, prompt, from_pos=k)
    Pshort = fx.dists(seq[:, :k], prompt)
    res["batch"] = dict(max_abs_row0_vs_alone=float((Pb[0] - P[0]).abs().max()),
                        max_abs_from_pos_vs_full=float((Ps[0] - P[0, k:]).abs().max()),
                        max_abs_short_prefix_vs_full=float((Pshort[0] - P[0, : k + 1]).abs().max()),
                        random_rows_differ=float((Pb[1] - P[0]).abs().max()))
    print(json.dumps({k: res[k] for k in ("sampling", "c", "batch", "build_s", "official_s", "wrapper_s")},
                     default=str, indent=1), flush=True)
    if a.f64_check:
        # numerical diagnostic: the same comparisons with the whole net in float64.  The official generate_ids still
        # casts the logits to fp32 (logits.float()), so official-vs-ours is then limited by that cast only.
        del fx
        import gc
        gc.collect()
        fx = W.FlexAR(a.size, "cpu", dtype=torch.float64)
        ids64, z_off64, p_off64 = official(fx.model, fx.gen, prompt, a.m, a.seed)
        seq64 = ids64[:, : a.m - 1]
        lc, lu = fx.logits(seq64, prompt)
        z64 = fx.process(lc, lu)
        P64 = fx.dists(seq64, prompt)
        batch = torch.cat([seq64, torch.randint(0, fx.V, (3, a.m - 1), generator=torch.Generator().manual_seed(1))])
        Pb = fx.dists(batch, prompt)
        Pshort = fx.dists(seq64[:, :k], prompt)
        res["f64"] = dict(same_tokens_as_fp32_run=int((ids64 == ids).sum()),
                          max_abs_z_vs_official_fp32cast=float((z64 - z_off64.double()).abs().max()),
                          max_abs_p_vs_official=float((P64 - p_off64.double()).abs().max()),
                          max_abs_row0_vs_alone=float((Pb[0] - P64[0]).abs().max()),
                          max_abs_short_prefix_vs_full=float((Pshort[0] - P64[0, : k + 1]).abs().max()))
        print(json.dumps(res["f64"], indent=1), flush=True)
    json.dump(res, open(a.out, "w"), default=str, indent=1)


if __name__ == "__main__":
    main()
