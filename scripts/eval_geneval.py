#!/usr/bin/env python3
"""GenEval scores of FlexAR samples (the GenEval folders written by scripts/generate.py --export), with the
UNMODIFIED official evaluator (github.com/djghosh13/geneval: evaluation/evaluate_images.py and summary_scores.py,
Mask2Former detector and CLIP weights as in its README; official thresholds; binary per-image labels).

This script only runs the two official commands for every method folder and collects the overall score:
  python <geneval>/evaluation/evaluate_images.py <run>/<method>/geneval --outfile <run>/<method>/geneval_results.jsonl \
      --model-path <detector dir>
  python <geneval>/evaluation/summary_scores.py <run>/<method>/geneval_results.jsonl
Run it in the GenEval environment (torch 2.0, mmdet, mmcv, open_clip, clip-benchmark), with one visible GPU.

  python scripts/eval_geneval.py --run runs/flexar_113M_3B --methods tilt-mcsd:2,specinfer \
      --geneval third_party/geneval --model-path checkpoints/geneval_detector
"""
import argparse
from pathlib import Path
import subprocess
import sys


CONFIG = "mask2former/mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco.py"


def model_config(a):
    """--model-config, else the official default (<mmdet>/../configs/...) if it exists, else the copy that pip / mim
    installs of mmdet ship (<mmdet>/.mim/configs/...); None: let the evaluator use its default."""
    if a.model_config:
        return a.model_config
    root = subprocess.check_output([a.python, "-c", "import mmdet, os; print(os.path.dirname(mmdet.__file__))"],
                                   text=True).strip()
    for path in (Path(root).parent / "configs" / CONFIG, Path(root) / ".mim" / "configs" / CONFIG):
        if path.is_file():
            return str(path)
    return None


def main(a):
    ev = Path(a.geneval) / "evaluation"
    config = model_config(a)
    for method in a.methods.split(","):
        folder = Path(a.run) / method
        images = folder / "geneval"
        if not images.is_dir():
            raise SystemExit(f"{images} not found: run scripts/generate.py --export first")
        results = folder / "geneval_results.jsonl"
        if not results.exists() or a.redo:
            subprocess.check_call([a.python, str(ev / "evaluate_images.py"), str(images), "--outfile", str(results),
                                   "--model-path", a.model_path] + (["--model-config", config] if config else []))
        summary = subprocess.check_output([a.python, str(ev / "summary_scores.py"), str(results)], text=True)
        (folder / "geneval_summary.txt").write_text(summary)
        print(f"== {method}\n{summary}", flush=True)
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="output directory of scripts/generate.py (FlexAR)")
    p.add_argument("--methods", required=True)
    p.add_argument("--geneval", required=True, help="clone of the official GenEval repository")
    p.add_argument("--model-path", required=True, help="GenEval object-detector directory (its download script)")
    p.add_argument("--python", default=sys.executable, help="python of the GenEval environment")
    p.add_argument("--model-config", help="Mask2Former config (default: found in the mmdet installation)")
    p.add_argument("--redo", action="store_true", help="re-run the evaluator even if results exist")
    raise SystemExit(main(p.parse_args()))
