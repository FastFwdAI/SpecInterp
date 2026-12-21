#!/usr/bin/env python3
"""Wall-clock benchmark of the paper (token generation only), a thin wrapper of src/kv/run_wallclock.py.

Protocol: one otherwise idle GPU, batch 1, bf16 models, tree (2, 2, 1, 1), CUDA graphs for every chunk shape (graph
bucket 64) and for the verification rounds (round_gpu LRU 512), 4 CPU threads, configurations interleaved per image
(order reversed on odd images), 1 warm-up image per configuration (excluded), 10 timed images.  The timed interval is
the token generation (CUDA events around the generation, synchronised); model loading, warm-up, text encoding and the
image decode are excluded.  The environment below is the one of the paper's runs (SpecInterp = 'tilt-mcsd:<s>').
The paper's speed runs timed ar, specinfer and tilt-mcsd:<s>, s in {0.25, 0.5, 1, 2, 3, 4, 8}; any other method
string of the README is timed the same way with --methods.

  python scripts/benchmark_speed.py --family llamagen --drafter B --target L --out B_to_L.json
  python scripts/benchmark_speed.py --family flexar --drafter 113M --target 3B --methods ar,specinfer,tilt-mcsd:2 \
      --fx-root checkpoints/flexar --flextok-dir checkpoints/flextok_d18_d28_dfn --out 113M_to_3B.json

FlexAR prompts: by default the built-in captions of src/kv/flexar_kv.py (7 timed captions; with --images 10, image i
uses caption i mod 7 with its own seed).  --prompts-file F (made by `src/kv/fx16/run_wallclock_prompts.py make`)
times on the prompts of F instead, with the same environment and arguments.
Arguments after '--' are passed to src/kv/run_wallclock.py unchanged.
"""
import argparse
import os
from pathlib import Path
import sys

SRC = Path(__file__).resolve().parents[1] / "src"
ENV = dict(SPECTREE_ROUND_MERGE="1", SPECTREE_TILT_IMPL="triton", SPECTREE_KAWARE="1", SPECTREE_TILT_FUSED="1",
           SPECTREE_TF_GRID="16", SPECTREE_TF_ROUNDS="2", SPECTREE_TF_GATE="0", K1T_NPASS="3", K1T_K_END="256", K1T_FALLBACK="masked",
           OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4")
METHODS = "ar,specinfer,tilt-mcsd:0.25,tilt-mcsd:0.5,tilt-mcsd:1,tilt-mcsd:2,tilt-mcsd:3,tilt-mcsd:4,tilt-mcsd:8"


def main():
    argv = sys.argv[1:]
    rest = []
    if "--" in argv:
        k = argv.index("--")
        argv, rest = argv[:k], argv[k + 1:]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--family", choices=("llamagen", "flexar"), default="llamagen")
    p.add_argument("--drafter", required=True)
    p.add_argument("--target", required=True)
    p.add_argument("--methods", default=METHODS)
    p.add_argument("--images", type=int, default=10)
    p.add_argument("--mem-gb", type=float, default=42, help="per-process GPU memory cap (the paper: 42 GB on 48 GB)")
    p.add_argument("--keep-env", action="store_true", help="do not set the paper's SPECTREE_* / K1T_* environment")
    p.add_argument("--weights", help="LlamaGen: directory with c2i_<size>_384.pt (sets LLAMAGEN_WEIGHTS; default "
                                     "$LLAMAGEN_WEIGHTS, else checkpoints/llamagen)")
    p.add_argument("--fx-root", help="FlexAR: weights root (default $SPECTREE_FX_ROOT, else checkpoints/flexar)")
    p.add_argument("--flextok-dir", help="FlexAR: FlexTok decoder (default $SPECTREE_FLEXTOK, else "
                                         "checkpoints/flextok_d18_d28_dfn)")
    p.add_argument("--prompts-file", help="FlexAR: time on the prompts of this file (src/kv/fx16/run_wallclock_prompts.py)")
    p.add_argument("--no-formal-check", action="store_true", help="FlexAR: allow cfg_factor != 1.5 in config.yaml")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    if a.prompts_file and a.family != "flexar":
        p.error("--prompts-file is for --family flexar")
    if not a.keep_env:
        os.environ.update(ENV)
    if a.weights:
        os.environ["LLAMAGEN_WEIGHTS"] = str(Path(a.weights).expanduser().resolve())
    os.environ.setdefault("SPECTREE_ADAPTERS_DIR", str(SRC / "lib" / "sjd"))
    sys.path.insert(0, str(SRC))
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("the speed benchmark needs a CUDA GPU (this torch build sees no CUDA device)")
    paths = []
    if a.family == "flexar":
        if a.fx_root:
            paths += ["--fx-root", str(Path(a.fx_root).expanduser().resolve())]
        if a.flextok_dir:
            paths += ["--flextok-dir", str(Path(a.flextok_dir).expanduser().resolve())]
        if not a.no_formal_check:
            import wrappers
            root = paths[1] if a.fx_root else wrappers.FX_ROOT
            for size in (a.drafter, a.target):
                cfg = float(wrappers.flexar_config(size, root).generation.cfg_factor)
                if cfg != 1.5:
                    raise SystemExit(f"FlexAR-{size}: config.yaml has cfg_factor {cfg}; the paper uses 1.5 (edit "
                                     f"generation.cfg_factor, or pass --no-formal-check)")
    args = ["--family", a.family, "--drafter", a.drafter, "--target", a.target,
            "--device", "cuda", "--dtype", "bf16", "--methods", a.methods, "--trees", "2,2,1,1",
            "--images", str(a.images), "--warmup", "1", "--graphs", "1", "--graph-bucket", "64",
            "--round-max-graphs", "512", "--strict-graphs", "1", "--mem-gb", str(a.mem_gb), "--threads", "4",
            "--require-quiet", "--out", a.out] + paths + rest
    if a.prompts_file:
        from kv.fx16 import run_wallclock_prompts as RWP
        return RWP.main(["run", "--prompts-file", a.prompts_file, "--"] + args)
    sys.argv = ["run_wallclock.py"] + args
    from kv import run_wallclock as RW
    return RW.main()


if __name__ == "__main__":
    sys.exit(main())
