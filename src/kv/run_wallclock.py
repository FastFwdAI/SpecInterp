"""Wall-clock harness of the KV-cache engine: AR baseline and every tree method in ONE engine.

Methods: 'ar' (the target alone, kv/engine.run_ar_kv) and the tree kinds 'specinfer', 'tilt-mcsd:<s>' (SpecInterp;
alias 'specinterp:<s>') and the baselines of baselines.py on every tree of --trees (kv/engine.generate_kv: tree.run_round
with KV-backed models; batched round verification on CUDA, node logs OFF).  All configs share the two adapters (same
dtype, attention kernels, CUDA-graph setting, CFG batching); drafter and target have separate caches (they share the
weights when the sizes agree).  Images (LlamaGen): labels [207, 360, 387, 974, 88, 979, 417, 279] with seeds SEED0 + i
(TorchRNG for the tree methods, a device generator seeded the same for AR), batch 1.

Warm-up (EXCLUDED from the results), in this order:
  1. verifier graphs / Triton kernels: round_gpu.warmup on EVERY prefix branching[:d], d = len .. 1, of every tree (the
     truncated trees of the last rounds of an image are separate round_gpu geometries / graph keys);
  2. adapter graphs: kv/engine.prewarm_graphs (every graph key generate_kv / run_ar_kv can use: all depths, drafter
     pending 1 / 2, all bucket widths; with --graphs 0 one eager forward per key);
  3. --warmup full images per config (labels 1, 2, ..., seeds SEED0 - 1 - w).
  round_gpu's LRU is raised to --round-max-graphs so that interleaving methods does not evict.
Timed images: configs interleaved per image, the order reversed on odd images (ABAB).  Before each image: snapshots
(nvidia-smi, foreign GPU processes, load) and then --spin-s seconds of untimed target steps (the GPU is busy again
before the first config of the image, whichever it is).
Per run: CUDA-event seconds and wall seconds (both bracketed by synchronisations), rounds, tau (= tokens per target
pass; 1 for AR), accepted drafts, tokens, and 'graph_delta': the change of every graph counter during the run (adapter
captures / failures, round_gpu captures / evictions / failures / eager segments, verifiers_gpu captures / evictions /
failed keys).  A run with any capture, eviction or failure is 'unclean': it is moved to 'discarded' and rerun once
(--rerun-unclean); a run still unclean is kept with clean=False and counted in the summary.
--strict-graphs 1 (default): any capture failure (adapter or verifier graphs) aborts the job (exit 4) after writing
the json, instead of a silent eager fallback.
--phases adds the synchronised per-phase sums (draft forward, target forward, children draws, verification, commit) --
these runs synchronise around every model call, so their totals are NOT comparable to runs without --phases (flagged
'phases_sync'); 'summary_phases' gives per-round F (forwards + children + commit), V (verification), the rest, and the
prediction (tau / tau_SI) (F_SI + V_SI) / (F_SI + V) with SpecInfer's F on the same tree.
Evidence: only --graphs 1 runs are wall-clock evidence; eager runs are launch-bound at batch 1 (hundreds of small
kernels per forward), which inflates F and favours the tree methods both vs AR and vs SpecInfer: meta['evidence'] says
so and the printed summary is tagged.
Summary: per config mean / median seconds; paired ratios per image vs AR and vs SpecInfer on the same tree (mean,
median, ratio of means, bootstrap 95 % CI of the mean ratio over images).  The json is rewritten after every image.

CPU smoke: python src/kv/run_wallclock.py --device cpu --dtype fp32 --n-tokens 16 --images 1 --warmup 0 ...
The paper's speed protocol is scripts/benchmark_speed.py (see the README).

Families: --family llamagen (default) | flexar (kv/flexar_kv.KVFlexAR, the same engine and round logic):
FlexAR-<--drafter> -> FlexAR-<--target> (defaults 382M -> 3B), prompts = kv/flexar_kv.PROMPTS (images 0..6, seeds
SEED0 + i; default --images 7), warm-up prompt PROMPTS[7] (kv/fx16/run_wallclock_prompts.py replaces the prompts by a
file's); --dtype fp32 | bf16 | amp (bf16 autocast numerics, see kv/flexar_kv.py).  The prompts are T5-encoded once at
load time on the CPU (excluded from the timed runs, seconds in meta.text_encode_s); each run starts with the adapters'
reset(prompt) (cross-attention K/V of both rows, timed).  Needs an env with hydra / flextok_ar.
Timing scope: with --fixed-costs (default on for flexar on CUDA) the T5 encoder, each size's MLP and the FlexTok decode
are timed on the device BEFORE the timed runs (kv/flexar_kv.fixed_costs; meta flexar.fixed_costs) and the summary is
given twice: summary_cuda_s (token generation only; the paper reports this one) and summary_e2e_s (each run + text_s +
decode_s).  The text tensors of every prompt are put on the device before timing (kv/flexar_kv.prewarm_text); the
per-run bookkeeping (summarize, histograms) is outside the timed interval for every method (record()).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import socket
import statistics
import sys
import time

KV_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(KV_DIR)
for p in (ROOT, os.path.join(ROOT, "tests")):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch  # noqa: E402

import tree as TR  # noqa: E402
import verifiers as VF  # noqa: E402
from kv import engine as E  # noqa: E402
from kv import flexar_kv as FX  # noqa: E402  (imports flextok_ar / hydra only when a FlexAR model is built)
from kv import llamagen_kv as LK  # noqa: E402

LABELS = [207, 360, 387, 974, 88, 979, 417, 279]          # ImageNet classes of the timed images
SEED0 = 20261104                                           # seed of timed image 0 (image i: SEED0 + i)
WARM_LABELS = [1, 2, 3, 4]
FAMILY = dict(llamagen=dict(drafter="B", target="L", images=8, labels=LABELS, warm=WARM_LABELS,
                            dtypes=sorted(LK.DTYPES)),
              flexar=dict(drafter="382M", target="3B", images=FX.TRIAL_IMAGES, labels=FX.PROMPTS[:FX.TRIAL_IMAGES],
                          warm=FX.PROMPTS[FX.TRIAL_IMAGES:], dtypes=list(FX.PRECISIONS)))
MD5_FILES = ("tree.py", "verifiers.py", "verifiers_gpu.py", "round_gpu.py", "baselines.py", "tilt_law_gpu.py",
             "wrappers.py", "lib/tilt_interp/tilt_law.py", "lib/sjd/adapters/llamagen.py", "lib/sjd/adapters/common.py",
             "kv/llamagen_kv.py", "kv/engine.py", "kv/run_wallclock.py", "kv/run_tilt_mcsd.py", "kv/flexar_kv.py")
EXIT_GRAPH_FAILURE = 4


def code_md5():
    out = {}
    files = set(MD5_FILES) | {"tilt_mcsd.py", "kaware_law.py", "kaware_fast.py",
                             "tilt_fused.py", "tilt_fused_ref.py"}
    files.update(os.path.relpath(p, ROOT) for p in __import__("glob").glob(os.path.join(ROOT, "k2fast", "*.py")))
    for f in sorted(files):
        p = os.path.join(ROOT, f)
        if os.path.exists(p):
            out[f] = hashlib.md5(open(p, "rb").read()).hexdigest()
    return out


def _meta_mod():
    try:
        import _meta  # noqa: PLC0415  (tests/_meta.py: env_meta, gpu_snapshot, foreign_gpu_procs)
        return _meta
    except Exception:                                      # noqa: BLE001
        return None


def snapshot(tag):
    M = _meta_mod()
    out = dict(tag=tag, time=time.strftime("%F %T"))
    if M is not None:
        out["load"] = M.loadavg()
        if torch.cuda.is_available():
            out["gpu"] = M.gpu_snapshot()
            out["foreign"] = M.foreign_gpu_procs()
    return out


def parse_trees(s):
    return [tuple(int(x) for x in t.split(",")) for t in s.split(";") if t.strip()]


def make_configs(methods, trees):
    cfgs = []
    for m in methods:
        if m == "ar":
            cfgs.append(dict(name="ar", kind="ar", tree=None, verifier=None))
            continue
        VF.parse_verifier(m)                                # fail fast
        for t in trees:
            cfgs.append(dict(name=f"{m}@{','.join(map(str, t))}", kind="tree", tree=t, verifier=m))
    return cfgs


def phase_sums(rounds):
    keys = ("children_s", "verify_s", "commit_s")
    out = dict(draft_fwd_s=sum(r["drafter"]["seconds"] for r in rounds),
               target_fwd_s=sum(r["target"]["seconds"] for r in rounds))
    for k in keys:
        out[k] = sum(r.get("timing", {}).get(k, 0.0) for r in rounds)
    return out


def run_config(cfg, label, seed, a, D, T, N):
    """the timed work of one run: (tokens, rounds); rounds is None for AR.  The bookkeeping (record) runs after the
    timed interval."""
    if cfg["kind"] == "ar":
        toks, _info = E.run_ar_kv(T.kv, label, n_tokens=N, seed=seed, sampler=a.ar_sampler)
        return toks, None
    rng = TR.TorchRNG(seed)
    return E.generate_kv(D, T, label, cfg["tree"], cfg["verifier"], rng, n_tokens=N, node_logs=False,
                         round_mode=a.round_mode, phases=a.phases)


def record(cfg, rounds, a, N):
    """per-run numbers of run_config's result (outside the timed interval)."""
    if rounds is None:
        return dict(rounds=N, tau=1.0, accepted=0)
    sm = E.summarize(rounds)
    rec = dict(rounds=sm["rounds"], tau=sm["tau"], accepted=sm["accepted"],
               acc_hist=[sum(1 for r in rounds if r["acc_depth"] == k) for k in range(len(cfg["tree"]) + 1)],
               d_eff_hist={str(k): sum(1 for r in rounds if r["d_eff"] == k) for k in range(len(cfg["tree"]) + 1)})
    if a.phases:
        rec["phases"] = phase_sums(rounds)
    fr = [r["fast"] for r in rounds if r.get("fast")]      # grouped SpecInterp plans (k2fast/round_k2.py):
    if fr:                                                # flagged candidates and reference fallbacks of this run
        rec["fast"] = {k: sum(f[k] for f in fr) for k in ("planned", "flagged", "visited", "visited_flagged",
                                                           "fallbacks")}
        rec["fast"]["status_max"] = max(f["status_max"] for f in fr)
    if cfg["verifier"] and str(cfg["verifier"]).startswith(("tilt-mcsd", "specinterp")):
        kind, s = VF.parse_verifier(cfg["verifier"])
        import tilt_mcsd as TM
        rec["method"] = dict(id=kind, s=s, s_eff=min(s, 700.0),
                             tilt_impl="reference" if kind.endswith("-ref") else TM.IMPL,
                             tilt_configuration=TM.configuration(),
                             target_policy="tilt-at-candidate-nodes; p-at-bonus-and-tail")
    return rec


def timed(fn, dev):
    cuda = dev.type == "cuda"
    if cuda:
        torch.cuda.synchronize(dev)
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
    t0 = time.perf_counter()
    out = fn()
    if cuda:
        e1.record()
        torch.cuda.synchronize(dev)
    wall = time.perf_counter() - t0
    return out, wall, (e0.elapsed_time(e1) / 1e3 if cuda else None)


# ------------------------------------------------------------------------------------------------ graph counters
def graph_counters(kvs):
    """every graph counter of the adapters and of the verifier modules that are loaded (not importing them)."""
    out = {}
    for nm, kv in kvs.items():
        for k in ("captures", "capture_failures"):
            out[f"{nm}.{k}"] = int(kv.stats.get(k, 0))
    rg = sys.modules.get("round_gpu")
    if rg is not None:
        for k in ("captures", "evictions", "capture_failures", "eager"):
            out[f"round_gpu.{k}"] = int(rg.STATS.get(k, 0))
        out["round_gpu.bad"] = len(rg.GRAPHS.bad)
        for k in ("fast_planned", "fast_flagged", "fast_visited", "fast_fallbacks"):   # fast plans only
            if k in rg.STATS:
                out[f"round_gpu.{k}"] = int(rg.STATS[k])
    vg = sys.modules.get("verifiers_gpu")
    if vg is not None:
        out["verifiers_gpu.captures"] = int(vg.GRAPHS.n_capture)
        out["verifiers_gpu.evictions"] = int(vg.GRAPHS.n_evict)
        out["verifiers_gpu.bad"] = len(vg.GRAPHS.bad)
    return out


def counter_delta(c0, c1):
    return {k: v - c0.get(k, 0) for k, v in c1.items() if v - c0.get(k, 0)}


def unclean(delta):
    """a capture, eviction or failure happened (eager segments alone do not make a run unclean)."""
    return any(k.endswith((".captures", ".evictions", ".capture_failures", ".bad")) for k in delta)


def failures(counters):
    return {k: v for k, v in counters.items() if k.endswith((".capture_failures", ".bad")) and v}


# ------------------------------------------------------------------------------------------------ summaries
def boot_ci(xs, reps=2000, seed=0):
    if len(xs) < 2:
        return None
    rnd = random.Random(seed)
    ms = sorted(statistics.fmean(rnd.choices(xs, k=len(xs))) for _ in range(reps))
    return [ms[int(0.025 * reps)], ms[int(0.975 * reps) - 1]]


def paired(base, other):
    """per-image ratios base / other (speed-up of `other` over `base`)."""
    r = [b / o for b, o in zip(base, other) if o]
    if not r:
        return None
    return dict(n=len(r), mean=statistics.fmean(r), median=statistics.median(r),
                ratio_of_means=statistics.fmean(base) / statistics.fmean(other), ci95_mean=boot_ci(r), ratios=r)


def summarize(runs, cfgs, key):
    by = {c["name"]: {} for c in cfgs}
    for r in runs:
        by[r["config"]][r["img"]] = r
    out = {}
    imgs = sorted({r["img"] for r in runs})
    for c in cfgs:
        rs = [by[c["name"]][i] for i in imgs if i in by[c["name"]]]
        xs = [r[key] for r in rs if r[key] is not None]
        if not xs:
            continue
        s = dict(n=len(xs), mean=statistics.fmean(xs), median=statistics.median(xs), min=min(xs), max=max(xs),
                 tau_mean=statistics.fmean(r["tau"] for r in rs), n_unclean=sum(1 for r in rs if not r["clean"]))
        common = [i for i in imgs if i in by[c["name"]] and i in by.get("ar", {})]
        if c["name"] != "ar" and common:
            s["speedup_vs_ar"] = paired([by["ar"][i][key] for i in common], [by[c["name"]][i][key] for i in common])
        if c["kind"] == "tree" and c["verifier"] != "specinfer":
            si = f"specinfer@{','.join(map(str, c['tree']))}"
            common = [i for i in imgs if i in by[c["name"]] and i in by.get(si, {})]
            if common:
                s["speedup_vs_specinfer"] = paired([by[si][i][key] for i in common],
                                                   [by[c["name"]][i][key] for i in common])
        out[c["name"]] = s
    return out


def summarize_phases(runs, cfgs):
    """per config, per round: F = draft + target forwards + children draws + commit (identical code for every tree
    method on the same tree), V = verification, rest = wall - F - V (host bookkeeping); and the prediction
    pred_vs_specinfer = (tau / tau_SI) * (F_SI + V_SI) / (F_SI + V) with SpecInfer's F on the same tree."""
    out = {}
    for c in cfgs:
        if c["kind"] != "tree":
            continue
        rs = [r for r in runs if r["config"] == c["name"] and r.get("phases")]
        R = sum(r["rounds"] for r in rs)
        if not R:
            continue
        ph = {k: sum(r["phases"][k] for r in rs) / R for k in rs[0]["phases"]}
        F_ = ph["draft_fwd_s"] + ph["target_fwd_s"] + ph["children_s"] + ph["commit_s"]
        V_ = ph["verify_s"]
        wall = sum(r["wall_s"] for r in rs) / R
        out[c["name"]] = dict(rounds=R, per_round=ph, F_s=F_, V_s=V_, rest_s=wall - F_ - V_, wall_per_round_s=wall,
                              tau=statistics.fmean(r["tau"] for r in rs))
    for c in cfgs:
        e = out.get(c["name"])
        if e is None or c["verifier"] == "specinfer":
            continue
        si = out.get(f"specinfer@{','.join(map(str, c['tree']))}")
        if si is not None:
            e["pred_vs_specinfer"] = (e["tau"] / si["tau"]) * (si["F_s"] + si["V_s"]) / (si["F_s"] + e["V_s"])
    return out


def _fixed_brief(fixed):
    """medians (ms) of fixed_costs() for the log."""
    out = {}
    tx = fixed.get("text", {})
    if "error" in tx:
        out["text_error"] = tx["error"]
    for prec, d in tx.get("t5", {}).items():
        xs = sorted(v["median"] for v in d.values())
        if xs:
            out[f"t5_{prec}_ms_median_over_prompts"] = round(1e3 * xs[len(xs) // 2], 3)
    for prec, d in tx.get("mlp", {}).items():
        out.update({f"mlp_{prec}_{s}_ms": round(1e3 * v["median"], 3) for s, v in d.items()})
    dc = fixed.get("decode")
    if dc:
        out.update(dict(decode_error=dc["error"]) if "error" in dc else
                   dict(decode_ms=round(1e3 * dc["median"], 3), decode_first_call_s=round(dc["first_call_s"], 2)))
    return out


def dump(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def tree_prefixes(trees):
    """every effective branching a generation can use: branching[:d], d = len .. 1."""
    out = []
    for t in trees:
        for d in range(len(t), 0, -1):
            if tuple(t[:d]) not in out:
                out.append(tuple(t[:d]))
    return out


def warm_verifiers(cfgs, V, dev):
    """round_gpu / verifiers_gpu graphs and Triton kernels for the configs in use, on every truncated tree (CUDA)."""
    if dev.type != "cuda":
        return None
    import round_gpu  # noqa: PLC0415
    specs = []
    for c in cfgs:
        if c["kind"] == "tree":
            for t in tree_prefixes([c["tree"]]):
                if (c["verifier"], t) not in specs:
                    specs.append((c["verifier"], t))
    out = dict(specs=[[v, list(t)] for v, t in specs])
    if specs:
        out["round_gpu"] = round_gpu.warmup(specs, V, device=str(dev), node_logs=False)
    return out


def spin(T, secs, dev, label=WARM_LABELS[0]):
    """untimed target steps for >= secs seconds (CUDA only): the GPU is busy again before the next timed config."""
    if secs <= 0 or dev.type != "cuda":
        return 0.0
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < secs:
        E.run_ar_kv(T.kv, label, n_tokens=32, seed=0)
        torch.cuda.synchronize(dev)
    return time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--family", default="llamagen", choices=sorted(FAMILY))
    ap.add_argument("--drafter", default=None, help="default B (llamagen) / 382M (flexar)")
    ap.add_argument("--target", default=None, help="default L (llamagen) / 3B (flexar)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bf16", choices=sorted(set(LK.DTYPES) | set(FX.PRECISIONS)),
                    help="fp32 | bf16 | fp16 | fp64; flexar also amp (bf16 autocast numerics)")
    ap.add_argument("--fx-root", default=None, help="flexar: weights root (default kv/flexar_kv.fx_root())")
    ap.add_argument("--fixed-costs", type=int, default=-1, help="flexar: 1 = measure T5 / MLP / FlexTok decode on the "
                                                                "device before the timed runs (end-to-end summary); "
                                                                "default 1 for flexar on CUDA, else 0")
    ap.add_argument("--decode-cost", type=int, default=1, help="flexar fixed costs: 1 = include the FlexTok decode")
    ap.add_argument("--flextok-dir", default=None, help="flexar: FlexTok weights (default kv/flexar_kv.FLEXTOK_DIR)")
    ap.add_argument("--fixed-reps", type=int, default=5, help="fixed costs: timed repetitions of T5 / MLP")
    ap.add_argument("--decode-reps", type=int, default=3, help="fixed costs: timed repetitions of the decode")
    ap.add_argument("--methods", default="ar,specinfer,tilt-mcsd:1")
    ap.add_argument("--trees", default="2,2,1,1")
    ap.add_argument("--images", type=int, default=None, help="default 8 (llamagen) / 7 (flexar: the trial's images)")
    ap.add_argument("--only-images", default=None, help="comma list of image indices")
    ap.add_argument("--warmup", type=int, default=1, help="full warm-up images per config (excluded)")
    ap.add_argument("--n-tokens", type=int, default=None, help="smoke only: stop after n tokens")
    ap.add_argument("--graphs", type=int, default=0, help="1: CUDA graphs per chunk shape (all methods and AR)")
    ap.add_argument("--graph-bucket", type=int, default=0, help="graphs: 0 = attend over the whole buffer; b > 0 = "
                                                                "one graph per b-slot bucket of the used length")
    ap.add_argument("--strict-graphs", type=int, default=1, help="1: abort (exit 4) on any graph capture failure")
    ap.add_argument("--round-max-graphs", type=int, default=256, help="round_gpu LRU size (module default 32)")
    ap.add_argument("--rerun-unclean", type=int, default=1, help="rerun a timed run once if a graph counter moved")
    ap.add_argument("--spin-s", type=float, default=0.3, help="untimed target steps after each image's snapshots")
    ap.add_argument("--attn", default="sdpa", choices=["sdpa", "split"])
    ap.add_argument("--chain-fast", type=int, default=1)
    ap.add_argument("--sdpa-backend", default="auto", choices=["auto", "math", "efficient", "flash"])
    ap.add_argument("--scratch", type=int, default=None, help="cache scratch slots (default max(64, required))")
    ap.add_argument("--round-mode", default=None, help="tree.run_round mode (default: batched on CUDA, "
                                                         "sequential on CPU)")
    ap.add_argument("--ar-sampler", default="device", choices=["device", "torchrng"])
    ap.add_argument("--phases", action="store_true", help="synchronised per-phase breakdown (separate runs!)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--mem-gb", type=float, default=None)
    ap.add_argument("--require-quiet", action="store_true", help="abort if foreign GPU processes exist at start")
    ap.add_argument("--no-tokens", action="store_true", help="do not store the token ids")
    ap.add_argument("--note", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    fam = FAMILY[a.family]
    a.drafter = a.drafter or fam["drafter"]
    a.target = a.target or fam["target"]
    a.images = fam["images"] if a.images is None else a.images
    if a.dtype not in fam["dtypes"]:
        raise SystemExit(f"--dtype {a.dtype} is not available for --family {a.family} ({fam['dtypes']})")
    labels, warm = fam["labels"], fam["warm"]
    torch.set_num_threads(a.threads)
    torch.set_grad_enabled(False)
    dev = torch.device(a.device)
    if a.round_mode is None:
        a.round_mode = "batched" if dev.type == "cuda" else "sequential"
    if dev.type == "cuda" and a.mem_gb:
        tot = torch.cuda.get_device_properties(dev).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.mem_gb * 2**30 / tot), dev.index or 0)
    snap0 = snapshot("start")
    if a.require_quiet and snap0.get("foreign"):
        print("foreign GPU processes at start:", snap0["foreign"], flush=True)
        sys.exit(3)
    trees = parse_trees(a.trees)
    cfgs = make_configs([m.strip() for m in a.methods.split(",") if m.strip()], trees)
    tree_cfgs = [c for c in cfgs if c["kind"] == "tree"]
    has_ar = any(c["kind"] == "ar" for c in cfgs)
    t0 = time.time()
    fx_meta = None
    fixed = None
    if a.fixed_costs < 0:
        a.fixed_costs = int(a.family == "flexar" and dev.type == "cuda")
    if a.family == "flexar":
        fms = FX.load_masters([a.drafter, a.target], FX.PROMPTS, a.fx_root)      # fp32 on the CPU
        if a.fixed_costs:                          # T5 / MLP / FlexTok decode on the device, untimed
            t_fc = time.time()
            fixed = FX.fixed_costs(fms, FX.PROMPTS, dev, target=a.target, reps=a.fixed_reps,
                                   decode_reps=a.decode_reps, flextok_dir=a.flextok_dir, root=a.fx_root,
                                   decode=bool(a.decode_cost))
            fixed["secs"] = time.time() - t_fc
            print(f"fixed costs ({fixed['secs']:.0f}s): " + json.dumps(_fixed_brief(fixed)), flush=True)
        for fm in fms.values():                    # = FX.load_models: cast / move in place
            fm.cast_(a.dtype, dev)
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        n_text = FX.prewarm_text(fms, FX.PROMPTS, dev)                          # text tensors on the device now
        mT, mD = fms[a.target], fms[a.drafter]
        fx_meta = dict(source=FX.source_info(sorted(fms), a.fx_root), models={s: m.describe() for s, m in fms.items()},
                       text_encode_s={s: m.text.seconds for s, m in fms.items()}, prompts=FX.PROMPTS,
                       text_on_device=n_text, fixed_costs=fixed,
                       note="T5 + MLP text encoding on the CPU at load time (not timed; the engine's text numerics); "
                            "reset(prompt) = cross-attn K/V of both rows (timed, every run); fixed_costs: device "
                            "seconds of T5 / MLP / FlexTok decode measured before the timed runs (summary_e2e_s)",
                       e2e_rule="summary_cuda_s = token generation only; summary_e2e_s: every run + text_s + decode_s,"
                                " text_s = T5(prompt) + MLP of every size that runs (AR: target; tree methods: target"
                                " + drafter if another size), decode_s = FlexTok decode (bf16 autocast, as official); "
                                "fp32 runs use the fp32 T5 / MLP times, bf16 / amp runs the bf16-autocast ones")
        new_kv = FX.KVFlexAR
    else:
        dt = LK.DTYPES[a.dtype]
        mT = LK.load_module(a.target, None, dev, dt)
        mD = mT if a.drafter == a.target else LK.load_module(a.drafter, None, dev, dt)
        new_kv = LK.KVLlamaGen
    N = int(a.n_tokens or mT.N)
    need = E.required_scratch([c["tree"] for c in tree_cfgs], N)
    if a.scratch is None:
        a.scratch = max(64, need)
    elif a.scratch < need:
        raise SystemExit(f"--scratch {a.scratch} < {need} required by the trees {a.trees}")
    kw = dict(scratch=a.scratch, attn=a.attn, graphs=bool(a.graphs), chain_fast=bool(a.chain_fast),
              sdpa_backend=a.sdpa_backend, graph_bucket=a.graph_bucket, strict_graphs=bool(a.strict_graphs))
    kvT = new_kv(mT, size=a.target, **kw)
    kvD = new_kv(mD, size=a.drafter, **kw)
    D, T = E.KVRole(kvD, "drafter"), E.KVRole(kvT, "target")
    kvs = dict(kvD=kvD, kvT=kvT)
    load_s = time.time() - t0
    if dev.type == "cuda":
        import round_gpu  # noqa: PLC0415
        round_gpu.MAX_GRAPHS = max(int(round_gpu.MAX_GRAPHS), int(a.round_max_graphs))
    imgs = list(range(a.images)) if a.only_images is None else [int(x) for x in a.only_images.split(",")]
    M = _meta_mod()
    graphs_on = kvT.use_graphs
    evidence = ("graphs: candidate wall-clock evidence once the GPU verification has passed" if graphs_on else
                "eager: launch-bound at batch 1 (F inflated, favours tree methods vs AR and vs SpecInfer); "
                "engineering reference only, NOT paper wall-clock evidence")
    res = dict(meta=dict(host=socket.gethostname(), started=time.strftime("%F %T"), note=a.note, args=vars(a),
                         family=a.family, flexar=fx_meta,
                         drafter=kvD.describe(), target=kvT.describe(), n_tokens=N, labels=labels, seed0=SEED0,
                         configs=cfgs, code_md5=code_md5(), env=(M.env_meta() if M else None), load_s=load_s,
                         required_scratch=need, evidence=evidence,
                         round_gpu_max_graphs=(sys.modules["round_gpu"].MAX_GRAPHS if "round_gpu" in sys.modules
                                               else None),
                         tf32=torch.backends.cuda.matmul.allow_tf32, cudnn_tf32=torch.backends.cudnn.allow_tf32,
                         flash_sdp=torch.backends.cuda.flash_sdp_enabled(),
                         mem_efficient_sdp=torch.backends.cuda.mem_efficient_sdp_enabled(),
                         timing_note=("phases: synchronised around every model call (NOT comparable)" if a.phases
                                      else "no extra synchronisation inside a run")),
               snapshots=[snap0], warmup=[], runs=[], discarded=[])
    print(f"loaded in {load_s:.0f}s: drafter {kvD.describe()} target {kvT.describe()}", flush=True)
    print(f"evidence: {evidence}", flush=True)

    def check_failures(where):
        bad = failures(graph_counters(kvs))
        if bad and a.strict_graphs:
            res["meta"]["aborted"] = f"graph capture failures {bad} at {where}"
            dump(a.out, res)
            print(f"ABORT: graph capture failures {bad} at {where} (--strict-graphs 1)", flush=True)
            sys.exit(EXIT_GRAPH_FAILURE)
        return bad

    t1 = time.time()
    res["warmup_verifiers"] = warm_verifiers(cfgs, T.V, dev)
    check_failures("verifier warm-up")
    pw_kw = dict(label=warm[0]) if a.family == "flexar" else {}            # llamagen: the default label 0, as before
    res["warmup_adapters"] = E.prewarm_graphs(D, T, [c["tree"] for c in tree_cfgs], N=N,
                                             ar=has_ar or (a.spin_s > 0 and dev.type == "cuda"), **pw_kw)
    print(f"verifier warm-up {res['warmup_verifiers']}; adapter pre-capture {res['warmup_adapters']}", flush=True)
    check_failures("adapter pre-capture")
    for w in range(a.warmup):
        lab, sd = warm[w % len(warm)], SEED0 - 1 - w
        for c in cfgs:
            g0 = graph_counters(kvs)
            (toks, rounds), wall, cs = timed(lambda: run_config(c, lab, sd, a, D, T, N), dev)
            rec = record(c, rounds, a, N)
            res["warmup"].append(dict(config=c["name"], label=lab, seed=sd, wall_s=wall, cuda_s=cs,
                                      graph_delta=counter_delta(g0, graph_counters(kvs)), **rec))
            print(f"warm-up {c['name']:24s} wall {wall:.3f}s graph_delta {res['warmup'][-1]['graph_delta']}",
                  flush=True)
    check_failures("warm-up images")
    res["meta"]["warmup_s"] = time.time() - t1
    res["meta"]["graph_stats"] = dict(drafter=dict(kvD.stats), target=dict(kvT.stats))
    res["meta"]["graph_counters_after_warmup"] = graph_counters(kvs)
    dump(a.out, res)
    for i in imgs:
        lab, sd = labels[i % len(labels)], SEED0 + i
        order = cfgs if i % 2 == 0 else cfgs[::-1]
        res["snapshots"].append(snapshot(f"before img {i}"))
        res["snapshots"][-1]["spin_s"] = spin(T, a.spin_s, dev, warm[0])
        for c in order:
            for attempt in range(1 + max(0, a.rerun_unclean)):
                if dev.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(dev)
                g0 = graph_counters(kvs)
                (toks, rounds), wall, cs = timed(lambda: run_config(c, lab, sd, a, D, T, N), dev)
                rec = record(c, rounds, a, N)
                del rounds
                gd = counter_delta(g0, graph_counters(kvs))
                tl = toks.tolist()
                if len(tl) != N or not all(0 <= t < T.V for t in tl):
                    raise RuntimeError(f"invalid tokens from {c['name']} img {i}")
                r = dict(config=c["name"], kind=c["kind"], tree=c["tree"], verifier=c["verifier"], img=i, label=lab,
                         seed=sd, wall_s=wall, cuda_s=cs, phases_sync=bool(a.phases), attempt=attempt,
                         graph_delta=gd, clean=not unclean(gd),
                         peak_gb=(torch.cuda.max_memory_allocated(dev) / 2**30 if dev.type == "cuda" else None), **rec)
                if fixed is not None:
                    fs = FX.fixed_seconds(fixed, lab, a.target, a.drafter if c["kind"] == "tree" else None, a.dtype)
                    if fs is not None:
                        r["text_s"], r["decode_s"] = fs
                        r["e2e_s"] = (cs if cs is not None else wall) + fs[0] + fs[1]
                if not a.no_tokens:
                    r["tokens"] = tl
                print(f"{time.strftime('%H:%M:%S')} img {i} {c['name']:24s} wall {wall:8.3f}s "
                      f"cuda {cs if cs is None else round(cs, 3)} rounds {rec['rounds']} tau {rec['tau']:.3f}"
                      + ("" if r["clean"] else f" UNCLEAN {gd}"), flush=True)
                check_failures(f"img {i} {c['name']}")
                if r["clean"] or attempt == a.rerun_unclean:
                    res["runs"].append(r)
                    break
                res["discarded"].append(r)
        res["snapshots"].append(snapshot(f"after img {i}"))
        res["summary_cuda_s"] = summarize(res["runs"], cfgs, "cuda_s") if dev.type == "cuda" else None
        res["summary_wall_s"] = summarize(res["runs"], cfgs, "wall_s")
        if fixed is not None and res["runs"] and all("e2e_s" in r for r in res["runs"]):
            res["summary_e2e_s"] = summarize(res["runs"], cfgs, "e2e_s")
        if a.phases:
            res["summary_phases"] = summarize_phases(res["runs"], cfgs)
        dump(a.out, res)
    res["meta"]["finished"] = time.strftime("%F %T")
    res["meta"]["graph_stats_end"] = dict(drafter=dict(kvD.stats), target=dict(kvT.stats))
    res["meta"]["graph_counters_end"] = graph_counters(kvs)
    res["meta"]["n_unclean_kept"] = sum(1 for r in res["runs"] if not r["clean"])
    dump(a.out, res)
    key = "summary_cuda_s" if dev.type == "cuda" else "summary_wall_s"
    tag = "" if graphs_on else " [eager: engineering reference only]"
    for k2, title in ((key, "token generation only"), ("summary_e2e_s", "end-to-end (+ text + decode)")):
        if not res.get(k2):
            continue
        print(f"--- {title} ({k2})", flush=True)
        for name, s in res[k2].items():
            line = f"{name:24s} mean {s['mean']:.3f}s median {s['median']:.3f}s tau {s['tau_mean']:.3f}"
            if "speedup_vs_ar" in s:
                line += f" | vs AR {s['speedup_vs_ar']['mean']:.3f}x"
            if "speedup_vs_specinfer" in s:
                line += f" | vs SI {s['speedup_vs_specinfer']['mean']:.3f}x"
            if s.get("n_unclean"):
                line += f" | {s['n_unclean']} unclean"
            print(line + tag, flush=True)
    for name, s in (res.get("summary_phases") or {}).items():
        print(f"phases {name:24s} per round: F {s['F_s'] * 1e3:.3f} ms V {s['V_s'] * 1e3:.3f} ms rest "
              f"{s['rest_s'] * 1e3:.3f} ms tau {s['tau']:.3f}"
              + (f" | formula vs SI {s['pred_vs_specinfer']:.3f}x" if "pred_vs_specinfer" in s else ""), flush=True)
    print(f"discarded unclean runs: {len(res['discarded'])}, kept unclean: {res['meta']['n_unclean_kept']}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
