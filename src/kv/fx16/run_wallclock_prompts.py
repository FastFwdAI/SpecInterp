"""FlexAR wall-clock on prompts taken from a file: a wrapper of kv/run_wallclock.py.

Why.  kv/run_wallclock.py takes its FlexAR prompts from kv/flexar_kv.PROMPTS / TRIAL_IMAGES when the module is
IMPORTED (8 COCO captions: 7 timed + 1 warm-up).  The acceptance of the tree methods depends on the prompts, so the
timing that goes next to GenEval scores should use GenEval test prompts.  This wrapper sets
    FX.PROMPTS = timed + warm-up prompts,   FX.TRIAL_IMAGES = len(timed)
BEFORE importing kv.run_wallclock, checks that run_wallclock.FAMILY['flexar'] picked them up, and then calls its
main() with the arguments after '--' UNCHANGED (the patch lives in this process only).  A sidecar <out>.prompts.json
records the prompts file, its sha256 and the lists.  'timed' = the file's timed prompts; with '--images m' among the
passed arguments (written in full, no '--only-images') only the first min(m, n) of them are loaded: run_wallclock
gives image i the prompt labels[i % len(labels)], so image i gets the SAME prompt as with the whole list.
In kv/run_wallclock.py, FX.PROMPTS / FX.TRIAL_IMAGES feed FAMILY['flexar'] (timed labels, warm-up labels, default
--images), the T5 encoding at load time, the fixed costs and the device text cache; at least ONE warm-up prompt is
required.

Prompts file (json): dict(schema 1, rule, source {file, sha256, n}, timed [{prompt_index, tag, prompt}], warm [...]).
'make' builds it from the official GenEval evaluation_metadata.jsonl (553 rows; row index = prompt index) by a fixed
rule (no random numbers).  Both rules: tags (tasks) in order of first appearance; q = ceil(n / n_tags) prompts per
tag; order = round-robin over the tags (the k-th prompt of every tag, k = 0, 1, ...), cut to n, so that every prefix
(--images m <= n) is balanced over the tags to within one prompt; warm-up prompt w: the first row of tag
(w mod n_tags) that is not a timed prompt.  They differ in WHICH q rows of a tag are taken:
  first-per-tag-v1        (default) the first q rows of the tag in file order.  With n = 48: the first 8 prompts of
                          each of the 6 tasks (rows 0-7, 80-87, 179-186, 259-266, 353-360, 453-460).
  tag-stratified-even-v1  the rows at the positions floor((k + 0.5) n_tag / q), k = 0..q-1, of the tag's rows (evenly
                          spread over the tag; the first version of this file).

Usage (an env with the FlexAR packages):
  python src/kv/fx16/run_wallclock_prompts.py make --metadata <GenEval>/prompts/evaluation_metadata.jsonl \
         --n 48 --warm 2 [--rule first-per-tag-v1] --out wc_prompts.json
  python -u src/kv/fx16/run_wallclock_prompts.py run --prompts-file wc_prompts.json -- --family flexar --drafter 382M \
         --target 3B --device cuda --dtype bf16 --methods ar,specinfer,tilt-mcsd:1 --trees 2,2,1,1 \
         --images 48 --warmup 1 --graphs 1 --graph-bucket 64 --require-quiet --out wc_382M_3B.json
  ... run --prompts-file wc_prompts.json --dry -- --family flexar ...     prints the patched FAMILY entry, runs nothing
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time

FX16_DIR = os.path.dirname(os.path.abspath(__file__))
KV_DIR = os.path.dirname(FX16_DIR)
ROOT = os.path.dirname(KV_DIR)
for _p in (ROOT, os.path.join(ROOT, "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

_COMMON = ("tags in order of first appearance; q = ceil(n / n_tags) prompts per tag: {which}; round-robin over the "
           "tags, cut to n; warm-up prompt w = the first row of tag (w mod n_tags) that is not a timed prompt")
RULES = {"first-per-tag-v1": _COMMON.format(which="the first q rows of the tag in file order"),
         "tag-stratified-even-v1": _COMMON.format(which="the rows at positions floor((k + 0.5) n_tag / q), k = 0..q-1")}
RULE = "first-per-tag-v1"              # the default (n = 48: 8 prompts per task)
RULE_TEXT = RULES[RULE]
EXIT_USAGE = 2


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def select_prompts(rows, n, n_warm, rule=RULE):
    """a rule of the module docstring on rows = [dict(tag, prompt), ...] (index = prompt index).  Returns (timed,
    warm): lists of dict(prompt_index, tag, prompt); all prompt strings distinct."""
    if rule not in RULES:
        raise ValueError(f"unknown rule {rule!r}: {sorted(RULES)}")
    if n < 1 or n_warm < 1:
        raise ValueError("need n >= 1 timed and n_warm >= 1 warm-up prompts (run_wallclock uses warm[0])")
    tags, members = [], {}
    for i, r in enumerate(rows):
        if not isinstance(r.get("prompt"), str) or not r["prompt"] or not isinstance(r.get("tag"), str):
            raise ValueError(f"row {i}: no prompt / tag")
        if r["tag"] not in members:
            tags.append(r["tag"])
            members[r["tag"]] = []
        members[r["tag"]].append(i)
    q = math.ceil(n / len(tags))
    short = [t for t in tags if len(members[t]) < q + math.ceil(n_warm / len(tags))]
    if short:
        raise ValueError(f"tags {short} have too few prompts for {q} timed + warm-up prompts each")
    used, texts = set(), set()

    def take(tag, pos):
        """the first row of the tag at position >= pos (cyclic) that is unused and has a new prompt string."""
        m = members[tag]
        for d in range(len(m)):
            i = m[(pos + d) % len(m)]
            if i not in used and rows[i]["prompt"] not in texts:
                used.add(i)
                texts.add(rows[i]["prompt"])
                return dict(prompt_index=i, tag=tag, prompt=rows[i]["prompt"])
        raise ValueError(f"tag {tag}: no unused prompt left")

    timed = []
    for k in range(q):
        for t in tags:
            if len(timed) < n:
                timed.append(take(t, k if rule == "first-per-tag-v1" else int((k + 0.5) * len(members[t]) / q)))
    warm = [take(tags[w % len(tags)], 0) for w in range(n_warm)]
    return timed, warm


def make_prompts_file(metadata, n, n_warm, out, rule=RULE):
    rows = [json.loads(ln) for ln in open(metadata, encoding="utf-8").read().splitlines() if ln.strip()]
    timed, warm = select_prompts(rows, n, n_warm, rule)
    obj = dict(schema=1, rule=rule, rule_text=RULES[rule], source=dict(file=os.path.abspath(metadata),
               sha256=sha256_file(metadata), n=len(rows)), n_timed=len(timed), n_warm=len(warm), timed=timed,
               warm=warm, created=time.strftime("%F %T"))
    tmp = f"{out}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp, out)
    return obj


def load_prompts_file(path):
    obj = json.load(open(path, encoding="utf-8"))
    timed, warm = [x["prompt"] for x in obj["timed"]], [x["prompt"] for x in obj["warm"]]
    if not timed or not warm:
        raise ValueError(f"{path}: needs >= 1 timed and >= 1 warm-up prompt")
    if any(not isinstance(p, str) or not p for p in timed + warm):
        raise ValueError(f"{path}: empty / non-string prompt")
    if len(set(timed + warm)) != len(timed + warm):
        raise ValueError(f"{path}: duplicate prompt strings (a warm-up prompt must not be a timed prompt)")
    return obj, timed, warm


def arg_value(args, name):
    """the value of '--name v' / '--name=v' in an argument list (last occurrence), or None."""
    val = None
    for i, x in enumerate(args):
        if x == name and i + 1 < len(args):
            val = args[i + 1]
        elif x.startswith(name + "="):
            val = x.split("=", 1)[1]
    return val


def used_prompts(timed, rest):
    """the timed prompts the wrapped run can use (module docstring).  With '--images m' written in full and no
    '--only...' argument: the first min(m, len(timed)) prompts -- run_wallclock takes images i = 0 .. m - 1 with the
    prompt labels[i % len(labels)], which is timed[i] for either list.  In every other case (no --images, an
    abbreviated spelling this function does not see, --only-images with free indices) the whole list."""
    images = arg_value(rest, "--images")
    if images is None or any(x.startswith("--only") for x in rest):
        return list(timed)
    m = int(images)
    if m < 1:
        raise ValueError(f"--images {images}: must be >= 1")
    return list(timed[:m])


def patch_prompts(timed, warm):
    """FX.PROMPTS / FX.TRIAL_IMAGES <- the file's prompts, then import kv.run_wallclock and check its FAMILY entry.
    Returns (run_wallclock module, original (PROMPTS, TRIAL_IMAGES))."""
    if "kv.run_wallclock" in sys.modules:
        raise RuntimeError("kv.run_wallclock is already imported: its FAMILY['flexar'] was built from the old "
                           "prompts; patch before the first import (use this wrapper as the entry point)")
    from kv import flexar_kv as FX  # noqa: PLC0415
    orig = (list(FX.PROMPTS), int(FX.TRIAL_IMAGES))
    FX.PROMPTS = list(timed) + list(warm)
    FX.TRIAL_IMAGES = len(timed)
    from kv import run_wallclock as RW  # noqa: PLC0415
    fam = RW.FAMILY["flexar"]
    if fam["labels"] != list(timed) or fam["warm"] != list(warm) or fam["images"] != len(timed):
        raise RuntimeError("kv.run_wallclock.FAMILY['flexar'] did not pick up the patched prompts (its code changed: "
                           "read the list of uses in this file's docstring again)")
    return RW, orig


def cmd_run(a, rest):
    if arg_value(rest, "--family") != "flexar":
        print("ERROR: the wrapped run must be '--family flexar' (LlamaGen runs use class labels)", flush=True)
        return EXIT_USAGE
    obj, timed, warm = load_prompts_file(a.prompts_file)
    used = used_prompts(timed, rest)
    RW, orig = patch_prompts(used, warm)
    images = arg_value(rest, "--images")
    n_img = int(images) if images is not None else len(used)
    info = dict(wrapper="kv/fx16/run_wallclock_prompts.py", wrapper_md5=hashlib.md5(open(__file__, "rb").read()).hexdigest(),
                prompts_file=os.path.abspath(a.prompts_file), prompts_sha256=sha256_file(a.prompts_file),
                rule=obj.get("rule"), source=obj.get("source"), n_timed=len(timed), n_loaded=len(used),
                n_warm=len(warm), images=n_img, prompts_repeat=n_img > len(used), timed=obj["timed"],
                warm=obj["warm"], replaced=dict(prompts=orig[0], trial_images=orig[1]), argv=list(rest),
                time=time.strftime("%F %T"))
    print(f"prompts wrapper: {len(used)} of the {len(timed)} timed + {len(warm)} warm-up prompts from "
          f"{a.prompts_file} (rule {obj.get('rule')}); --images {n_img}"
          + (" (> timed prompts: they repeat with new seeds)" if n_img > len(used) else ""), flush=True)
    if a.dry:
        fam = RW.FAMILY["flexar"]
        print(json.dumps(dict(images=fam["images"], labels=fam["labels"], warm=fam["warm"], argv=list(rest)),
                         indent=1, ensure_ascii=False), flush=True)
        return 0
    out = arg_value(rest, "--out")
    if out:
        with open(out + ".prompts.json", "w", encoding="utf-8") as f:
            json.dump(info, f, indent=1, ensure_ascii=False)
    sys.argv = ["kv/run_wallclock.py"] + list(rest)
    return RW.main()


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    rest = []
    if "--" in argv:
        k = argv.index("--")
        argv, rest = argv[:k], argv[k + 1:]
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make", help="build a prompts file from the official GenEval metadata")
    m.add_argument("--metadata", required=True, help="GenEval prompts/evaluation_metadata.jsonl (553 rows)")
    m.add_argument("--n", type=int, default=48, help="timed prompts")
    m.add_argument("--warm", type=int, default=2, help="warm-up prompts (>= 1)")
    m.add_argument("--rule", default=RULE, choices=sorted(RULES), help="selection rule (module docstring)")
    m.add_argument("--out", required=True)
    r = sub.add_parser("run", help="kv/run_wallclock.py with the file's prompts; its own arguments after '--'")
    r.add_argument("--prompts-file", required=True)
    r.add_argument("--dry", action="store_true", help="print the patched prompts and exit")
    a = ap.parse_args(argv)
    if a.cmd == "make":
        if rest:
            ap.error("'make' takes no arguments after '--'")
        obj = make_prompts_file(a.metadata, a.n, a.warm, a.out, a.rule)
        cnt = {}
        for x in obj["timed"]:
            cnt[x["tag"]] = cnt.get(x["tag"], 0) + 1
        print(f"wrote {a.out}: {obj['n_timed']} timed {cnt} + {obj['n_warm']} warm-up prompts (rule {a.rule})", flush=True)
        return 0
    return cmd_run(a, rest)


if __name__ == "__main__":
    sys.exit(main())
