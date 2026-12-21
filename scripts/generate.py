#!/usr/bin/env python3
"""Generate the quality-evaluation images of one model pair for a list of methods (sequential, one GPU, resumable).

Sample protocol of the paper (sample id i):
  LlamaGen  5000 images: class label i % 1000
  FlexAR    553 GenEval prompts x 4 images: prompt p = i // 4, sample index j = i % 4
The random seeds depend only on the sample id (--seed-base, --decode-seed-base), so a run can be split over GPUs with --shard k --shards n
(sample ids i with i % n == k) and resumed after an interruption.

Output (per method, ':' kept in the folder name):
  <out>/<method>/samples/<i:06d>.npz        image (uint8 [256, 256, 3]) and tokens (int32 [N]) of sample i
  <out>/<method>/stats_<shard>_<shards>.jsonl   one line per sample: id, seed, acceptance statistics
  <out>/runtime_<shard>_<shards>.json        versions, GPU, SpecInterp configuration, SPECTREE_* / K1T_* environment
  LlamaGen: <out>/<method>/images.npy       uint8 [n, 256, 256, 3] in sample-id order (written by --export)
  FlexAR:   <out>/<method>/geneval/<p:05d>/{metadata.jsonl, samples/<j:04d>.png}   (official GenEval layout)
One output folder holds ONE (family, drafter, target): generate.py refuses an --out that already holds another pair
(e.g. the two AR endpoints 'ar --target L' and 'ar --target B' need two folders).

Examples
  python scripts/generate.py --family llamagen --drafter B --target L --methods tilt-mcsd:1,specinfer \
      --weights checkpoints/llamagen --llamagen-repo third_party/LlamaGen --out runs/llamagen_B_L
  python scripts/generate.py --family flexar --drafter 113M --target 3B --methods tilt-mcsd:2 \
      --fx-root checkpoints/flexar --flextok-dir checkpoints/flextok_d18_d28_dfn \
      --prompts third_party/geneval/prompts/evaluation_metadata.jsonl --out runs/flexar_113M_3B
  python scripts/generate.py ... --export        (after all shards are done: images.npy / GenEval folders)
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
SIZES = dict(llamagen=("B", "L", "XL", "XXL", "3B"), flexar=("113M", "382M", "1B", "3B"))
N_SAMPLES = dict(llamagen=5000, flexar=2212)


def samples(a):
    out = []
    if a.family == "llamagen":
        for i in range(N_SAMPLES["llamagen"]):
            out.append(dict(id=i, label=i % 1000, seed=a.seed_base + i, decode_seed=a.decode_seed_base + i))
    else:
        prompts = [json.loads(line) for line in Path(a.prompts).read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(prompts) != 553 or any(not isinstance(p.get("prompt"), str) or not p["prompt"] for p in prompts):
            raise ValueError("GenEval requires the full 553-row official evaluation_metadata.jsonl")
        for p, metadata in enumerate(prompts):
            for j in range(4):
                i = 4 * p + j
                out.append(dict(id=i, prompt_id=p, sample_index=j, prompt_metadata=metadata,
                                seed=a.seed_base + i, decode_seed=a.decode_seed_base + i))
    n = len(out) if a.samples is None else a.samples
    return out[:n]


def sample_path(out, method, i):
    return Path(out) / method / "samples" / f"{i:06d}.npz"


def export(a, rows, methods):
    for method in methods:
        folder = Path(a.out) / method
        missing = [r["id"] for r in rows if not sample_path(a.out, method, r["id"]).exists()]
        if missing:
            raise SystemExit(f"{method}: {len(missing)} samples missing (first: {missing[:5]}); generate them first")
        if a.family == "llamagen":
            arr = np.lib.format.open_memmap(folder / "images.npy.tmp", mode="w+", dtype=np.uint8,
                                            shape=(len(rows), 256, 256, 3))
            for k, r in enumerate(rows):
                with np.load(sample_path(a.out, method, r["id"]), allow_pickle=False) as d:
                    arr[k] = d["image"]
            arr.flush()
            del arr
            os.replace(folder / "images.npy.tmp", folder / "images.npy")
            print(f"{method}: {folder / 'images.npy'} ({len(rows)} images)", flush=True)
        else:
            from PIL import Image
            for r in rows:
                prompt = folder / "geneval" / f'{r["prompt_id"]:05d}'
                (prompt / "samples").mkdir(parents=True, exist_ok=True)
                (prompt / "metadata.jsonl").write_text(
                    json.dumps(r["prompt_metadata"], sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n",
                    encoding="utf-8")
                with np.load(sample_path(a.out, method, r["id"]), allow_pickle=False) as d:
                    Image.fromarray(d["image"]).save(prompt / "samples" / f'{r["sample_index"]:04d}.png', format="PNG")
            print(f"{method}: {folder / 'geneval'} ({len(rows)} images)", flush=True)


def check_methods(methods):
    """parse every method string before any model is loaded (a typo fails in seconds, not after the model load)."""
    src = REPO / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    os.environ.setdefault("SPECTREE_ADAPTERS_DIR", str(src / "lib" / "sjd"))
    import verifiers
    for m in methods:
        if m == "ar":
            continue
        try:
            verifiers.parse_verifier(m)
        except ValueError as e:
            raise SystemExit(f"method {m!r}: {e}")


def check_out(out, a):
    """one (family, drafter, target) per output folder: the sample ids and method folders would otherwise collide."""
    mine = dict(family=a.family, drafter=a.drafter, target=a.target)
    for f in sorted(Path(out).glob("runtime_*.json")):
        old = json.loads(f.read_text())
        theirs = {k: old.get(k) for k in mine}
        if theirs != mine:
            raise SystemExit(f"{out} already holds {theirs} ({f.name}); use another --out for {mine}")


def main(a):
    if a.family not in SIZES or a.target not in SIZES[a.family] or (a.drafter and a.drafter not in SIZES[a.family]):
        raise SystemExit(f"model sizes of {a.family}: {SIZES[a.family]}")
    methods = [m for m in a.methods.split(",") if m]
    if a.drafter is None and any(m != "ar" for m in methods):
        raise SystemExit("tree methods need --drafter")
    if a.family == "flexar" and not a.prompts:
        raise SystemExit("FlexAR requires --prompts (GenEval prompts/evaluation_metadata.jsonl)")
    check_methods(methods)
    check_out(a.out, a)
    rows = samples(a)
    if a.export:
        return export(a, rows, methods)
    if a.family == "llamagen":
        weights = Path(a.weights).expanduser().resolve()
        assets = dict(weights=str(weights), llamagen_repo=str(Path(a.llamagen_repo).expanduser().resolve()),
                      vq=str(Path(a.vq).expanduser().resolve() if a.vq else weights / "vq_ds16_c2i.pt"))
    else:
        assets = dict(fx_root=str(Path(a.fx_root).expanduser().resolve()),
                      flextok=str(Path(a.flextok_dir).expanduser().resolve()))
    import quality_backend
    backend = quality_backend.Backend(a.family, a.drafter, a.target, assets, precision=a.precision,
                                      threads=a.threads, formal_check=not a.no_formal_check)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"runtime_{a.shard}_{a.shards}.json").write_text(json.dumps(dict(
        backend.description, family=a.family, drafter=a.drafter, target=a.target, methods=methods,
        seed_base=a.seed_base, decode_seed_base=a.decode_seed_base, samples=len(rows),
        environment={k: v for k, v in sorted(os.environ.items()) if k.startswith(("SPECTREE_", "K1T_"))}),
        indent=1, default=str) + "\n")
    for method in methods:
        done = 0
        t0 = time.time()
        for r in rows:
            if r["id"] % a.shards != a.shard:
                continue
            path = sample_path(out, method, r["id"])
            if path.exists():
                continue
            cond = r["label"] if a.family == "llamagen" else r["prompt_metadata"]["prompt"]
            image, tokens, stats = backend.generate(method, cond, r["seed"], r["decode_seed"])
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + ".tmp")
            with tmp.open("wb") as f:
                np.savez(f, image=image, tokens=tokens)
            os.replace(tmp, path)
            with (out / method / f"stats_{a.shard}_{a.shards}.jsonl").open("a") as f:
                f.write(json.dumps(dict(id=r["id"], seed=r["seed"], **stats), default=str) + "\n")
            done += 1
            if done % 50 == 0:
                print(f"{method}: {done} new samples, {(time.time() - t0) / done:.2f} s / image", flush=True)
        print(f"{method}: shard {a.shard}/{a.shards} complete ({done} new samples)", flush=True)
    return 0


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--family", choices=("llamagen", "flexar"), required=True)
    p.add_argument("--drafter", help="draft model q (smaller); omit for --methods ar")
    p.add_argument("--target", required=True, help="target model p (larger)")
    p.add_argument("--methods", required=True,
                   help="comma list, e.g. tilt-mcsd:1,specinfer,lenient:0.41 (specinterp:<s> = tilt-mcsd:<s>; the "
                        "output folder is named after the string as given, so use one spelling per run)")
    p.add_argument("--out", required=True)
    p.add_argument("--samples", type=int, help="only the first N sample ids (smoke runs)")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--seed-base", type=int, default=0)
    p.add_argument("--decode-seed-base", type=int, default=10000)
    p.add_argument("--precision", default="bf16", choices=("bf16", "fp32", "amp"),
                   help="model precision (the paper: bf16 for both families)")
    p.add_argument("--threads", type=int, default=4, help="CPU threads (the paper: 4)")
    p.add_argument("--weights", default=os.environ.get("LLAMAGEN_WEIGHTS", str(REPO / "checkpoints" / "llamagen")),
                   help="LlamaGen: directory with c2i_<size>_384.pt and vq_ds16_c2i.pt")
    p.add_argument("--llamagen-repo", default=os.environ.get("LLAMAGEN_REPO", str(REPO / "third_party" / "LlamaGen")),
                   help="LlamaGen: clone of the official repository (VQ decoder code)")
    p.add_argument("--vq", help="LlamaGen VQ checkpoint (default <weights>/vq_ds16_c2i.pt)")
    p.add_argument("--fx-root", default=os.environ.get("SPECTREE_FX_ROOT", str(REPO / "checkpoints" / "flexar")),
                   help="FlexAR: root with weights/flexar/<size>/{config.yaml,model.safetensors} and weights/text/flan-t5-xl")
    p.add_argument("--flextok-dir", "--flextok", dest="flextok_dir",
                   default=os.environ.get("SPECTREE_FLEXTOK", str(REPO / "checkpoints" / "flextok_d18_d28_dfn")),
                   help="FlexAR: FlexTok decoder directory")
    p.add_argument("--prompts", help="FlexAR: GenEval prompts/evaluation_metadata.jsonl (553 rows)")
    p.add_argument("--export", action="store_true", help="write images.npy / the GenEval folders and exit")
    p.add_argument("--no-formal-check", action="store_true",
                   help="allow settings other than the paper's (SpecInterp: M_s at every node, fused, grid 16, rounds 2, gate 0; "
                        "FlexAR: cfg_factor 1.5 in every config.yaml)")
    return p


if __name__ == "__main__":
    args = parser().parse_args()
    if not 0 <= args.shard < args.shards:
        raise SystemExit("--shard must be in [0, --shards)")
    sys.exit(main(args))
