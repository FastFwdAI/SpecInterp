"""LlamaGen / FlexAR timing entry for SpecInterp ('tilt-mcsd:<s>') and its baselines (kv/run_wallclock.py).

Accepts all run_wallclock.py flags plus --tilt-impl triton|reference.  Sets SPECTREE_TILT_IMPL and
SPECTREE_ROUND_MERGE=1 (one plan call per run of same-kind levels, for every method) and fills in the defaults below for flags that are not given.  Time only on an otherwise idle GPU (see the README).
"""
import argparse
import os
from pathlib import Path
import sys


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--tilt-impl", choices=("triton", "reference"), default="triton")
    args, rest = ap.parse_known_args()
    os.environ["SPECTREE_TILT_IMPL"] = args.tilt_impl
    # Explicit common batching policy for the method and SpecInfer baseline.
    os.environ["SPECTREE_ROUND_MERGE"] = "1"
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    defaults = {"--family": "llamagen", "--trees": "2,2,1,1", "--images": "10",
                "--graphs": "1", "--graph-bucket": "64", "--dtype": "bf16",
                "--methods": "ar,specinfer,tilt-mcsd:0,tilt-mcsd:1,tilt-mcsd:2,tilt-mcsd:3,tilt-mcsd:4,tilt-mcsd:8"}
    for flag, value in defaults.items():
        if not any(x == flag or x.startswith(flag + "=") for x in rest):
            rest += [flag, value]
    sys.argv = [sys.argv[0]] + rest
    from kv import run_wallclock
    run_wallclock.main()


if __name__ == "__main__":
    main()
