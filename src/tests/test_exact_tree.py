"""Exact sequence law of the tree engine on a tiny synthetic two-model AR (CPU).

(a) For every start prefix h, the round kernel {(committed tokens, flags): prob} of tree.run_round is computed by
    EXACT enumeration of all its random choices (tests/enum_rng.py: children draws, every acceptance coin, fallback
    and bonus draws), then composed over rounds into the law of the full length-L sample.  Checks:
      specinfer, tilt-mcsd s=0  : token law == target AR law (exact)                       [tol 1e-12]
      every non-wrong verifier  : (tokens, flags) law == independent HMM law of synth.expected_joint
                                  (for tilt-mcsd this is the product of the node laws M given prefix and round state)
      wrong-deepest             : token law != target AR law when some level OTHER THAN THE LAST has K >= 2
                                  (must FAIL: TV > 1e-6, i.e. far above the 1e-16 enumeration noise); = target law
                                  when K >= 2 only at the last level, e.g. (1, 2), or K = 1 everywhere
(b) K = 1 everywhere (trees (1,), (1,1), (1,1,1)): the round kernels of specinfer and tilt-mcsd:0 are identical and
    equal to the textbook speculative-sampling kernel (written here independently); same-seed TorchRNG runs of
    generate() give identical tokens and flags.
(mc) Monte Carlo of generate() with the real TorchRNG (end-to-end loop + RNG path) against the exact laws: chi-square
    of the empirical (tokens, flags) law against the engine's exact joint law must not be significant (Wilson-Hilferty
    z < 4.5, p ~ 3e-6; the seeds are fixed, so the verdict is deterministic); specinfer's token law must also match the
    target AR law, and wrong-deepest's token law (K >= 2 above the last level) must be rejected (z > 4.5).

Usage: python src/tests/test_exact_tree.py [a|b|mc|all] [--jobs 12] [--out results.json]     (exit 1 on FAIL)
"""
from __future__ import annotations

import argparse
import itertools
import json
import multiprocessing as mp
import os
import sys
import time
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import torch  # noqa: E402

import synth as S  # noqa: E402
import tree as TR  # noqa: E402
import verifiers as VF  # noqa: E402
from enum_rng import enumerate_outcomes  # noqa: E402

CASES = [dict(V=3, L=4, seed=11), dict(V=4, L=3, seed=12)]
TREES = [(1, 1), (2, 1), (2, 2), (3, 1), (1, 2)]
VERIFIERS = ["specinfer", "tilt-mcsd:0", "tilt-mcsd:0.5", "tilt-mcsd:2", "wrong-deepest"]


def memo_plan():
    cache = {}

    def plan(kind, s, p, q, K):
        key = (kind, s, K, p.numpy().tobytes(), q.numpy().tobytes())
        if key not in cache:
            cache[key] = VF.plan_node(kind, s, p, q, K)
        return cache[key]
    return plan


def seq_law(case, branching, verifier):
    V, L = case["V"], case["L"]
    PT, PD = S.random_pair(V, L, case["seed"])
    T, D = S.TableModel(PT, V, L), S.TableModel(PD, V, L)
    plan = memo_plan()
    kern, leaves = {}, 0

    def kernel(h):
        nonlocal leaves
        if h not in kern:
            ht = torch.tensor(h, dtype=torch.long)

            def fn(rng):
                toks, flags, _ = TR.run_round(D, T, None, ht, branching, verifier, rng, L, plan_fn=plan,
                                              node_logs=False)
                return tuple(toks), tuple(flags)
            kern[h], n = enumerate_outcomes(fn)
            leaves += n
        return kern[h]
    states = {((), ()): 1.0}
    joint = defaultdict(float)
    while states:
        new = defaultdict(float)
        for (toks, flags), pr in states.items():
            if len(toks) >= L:
                assert len(toks) == L
                joint[(toks, flags)] += pr
                continue
            for (t2, f2), p2 in kernel(toks).items():
                new[(toks + t2, flags + f2)] += pr * p2
        states = new
    return dict(joint), leaves, kern


def job_a(args):
    ci, branching, verifier = args
    case = CASES[ci]
    t0 = time.time()
    joint, leaves, _ = seq_law(case, branching, verifier)
    PT, PD = S.random_pair(case["V"], case["L"], case["seed"])
    ar = S.ar_law(PT, case["V"], case["L"])
    marg = S.marginal(joint)
    r = dict(case=case, tree=list(branching), verifier=verifier, leaves=leaves, secs=round(time.time() - t0, 1),
             total=sum(joint.values()), vs_target=S.compare(marg, ar))
    kind, s = VF.parse_verifier(verifier)
    if kind != "wrong-deepest":
        exp = S.expected_joint(PT, PD, case["V"], case["L"], branching, kind, s)
        r["vs_hmm_joint"] = S.compare(joint, exp)
        r["hmm_vs_target"] = S.compare(S.marginal(exp), ar)
        if kind == "tilt-mcsd":
            # token-level KL of the sample law from the target law (lossy distance actually realised)
            r["seq_kl_vs_target"] = float(sum(pm * np.log(pm / ar[k]) for k, pm in marg.items() if pm > 0))
    exact = kind == "specinfer" or (kind == "tilt-mcsd" and s == 0)
    if kind == "wrong-deepest":
        # must FAIL the exactness check whenever a node with K >= 2 has descendants, i.e. some level other than the
        # last has K >= 2.  With K = 1 everywhere it IS speculative sampling, and with K >= 2 only at the last level
        # every passing child is a leaf (depth 1), ties keep the first passing child, so it equals SpecInfer in law.
        r["must_fail"] = any(K >= 2 for K in branching[:-1])
        r["pass"] = bool(r["vs_target"]["tv"] > 1e-6) if r["must_fail"] else bool(r["vs_target"]["max_abs"] < 1e-12)
    else:
        ok = r["vs_hmm_joint"]["max_abs"] < 1e-12 and abs(r["total"] - 1) < 1e-12
        if exact:
            ok = ok and r["vs_target"]["max_abs"] < 1e-12
        r["pass"] = bool(ok)
    return r


# ---------------------------------------------------------------------------------------------- (b) K = 1
def ss_kernel(PT, V, h, gamma, PD):
    """textbook speculative sampling (Leviathan et al. / Chen et al.) round kernel from prefix h, gamma drafts."""
    out = defaultdict(float)

    def rec(toks, flags, prob, j):
        hh = h + toks
        p = PT[hh]
        if j == gamma:
            f = "t" if gamma == 0 else "b"
            for y in range(V):
                if p[y] > 0:
                    out[(toks + (y,), flags + (f,))] += prob * p[y]
            return
        q = PD[hh]
        for y in range(V):
            r = max(p[y] - q[y], 0.0)
            if r > 0:
                out[(toks + (y,), flags + ("f",))] += prob * r
        for x in range(V):
            a = min(p[x], q[x])
            if a > 0:
                rec(toks + (x,), flags + ("a",), prob * a, j + 1)
    rec((), (), 1.0, 0)
    return dict(out)


def job_b(args):
    ci, branching = args
    case = CASES[ci]
    V, L = case["V"], case["L"]
    PT, PD = S.random_pair(V, L, case["seed"])
    _, _, kS = seq_law(case, branching, "specinfer")
    _, _, kD = seq_law(case, branching, "tilt-mcsd:0")
    worst_sd, worst_ss = 0.0, 0.0
    for h in kS:
        gamma = min(len(branching), L - len(h) - 1)
        ref = ss_kernel(PT, V, h, gamma, PD)
        worst_sd = max(worst_sd, S.compare(kS[h], kD[h])["max_abs"])
        worst_ss = max(worst_ss, S.compare(kS[h], ref)["max_abs"], S.compare(kD[h], ref)["max_abs"])
    # same seed, real RNG: identical outputs
    T, D = S.TableModel(PT, V, L), S.TableModel(PD, V, L)
    same_tok = same_flags = 0
    nseed = 2000
    for sd in range(nseed):
        a, ra = TR.generate(D, T, None, branching, "specinfer", TR.TorchRNG(sd), n_tokens=L)
        b, rb = TR.generate(D, T, None, branching, "tilt-mcsd:0", TR.TorchRNG(sd), n_tokens=L)
        same_tok += bool(torch.equal(a, b))
        same_flags += [f for r in ra for f in r["flags"]] == [f for r in rb for f in r["flags"]]
    return dict(case=case, tree=list(branching), n_prefixes=len(kS), max_abs_specinfer_vs_tilt0=worst_sd,
                max_abs_vs_textbook_SS=worst_ss, same_seed_identical_tokens=f"{same_tok}/{nseed}",
                same_seed_identical_flags=f"{same_flags}/{nseed}",
                pass_=bool(worst_sd < 1e-13 and worst_ss < 1e-13 and same_tok == nseed and same_flags == nseed))


# ---------------------------------------------------------------------------------------------- (mc)
def job_mc(args):
    ci, branching, verifier, n, seed0 = args
    case = CASES[ci]
    V, L = case["V"], case["L"]
    PT, PD = S.random_pair(V, L, case["seed"])
    T, D = S.TableModel(PT, V, L), S.TableModel(PD, V, L)
    plan = memo_plan()
    cnt = defaultdict(int)
    for i in range(n):
        toks, rounds = TR.generate(D, T, None, branching, verifier, TR.TorchRNG(seed0 + i), n_tokens=L, plan_fn=plan,
                                   node_logs=False)
        cnt[(tuple(toks.tolist()), tuple(f for r in rounds for f in r["flags"]))] += 1
    return (ci, tuple(branching), verifier), dict(cnt)


def mc_report(key, counts, n):
    ci, branching, verifier = key
    case = CASES[ci]
    joint, _, _ = seq_law(case, branching, verifier)
    PT, _ = S.random_pair(case["V"], case["L"], case["seed"])
    ar = S.ar_law(PT, case["V"], case["L"])
    emp = {k: c / n for k, c in counts.items()}
    em = S.marginal(emp)
    out = dict(case=case, tree=list(branching), verifier=verifier, n=n)
    for name, ref, e in (("tokens_vs_target", ar, em), ("tokens_vs_engine_exact", S.marginal(joint), em),
                         ("joint_vs_engine_exact", joint, emp)):
        keys = set(ref) | set(e)
        z = []
        chi2, dof = 0.0, 0
        for k in keys:
            pe, pr = e.get(k, 0.0), ref.get(k, 0.0)
            if pr == 0:
                if pe > 0:
                    z.append(float("inf"))
                continue
            sd = (pr * (1 - pr) / n) ** 0.5
            z.append(abs(pe - pr) / sd)
            if pr * n >= 5:
                chi2 += n * (pe - pr) ** 2 / pr; dof += 1
        out[name] = dict(tv=0.5 * sum(abs(e.get(k, 0) - ref.get(k, 0)) for k in keys), max_z=max(z),
                         chi2=chi2, dof=dof - 1, chi2_z=chi2_z(chi2, dof - 1))
    ok = out["joint_vs_engine_exact"]["chi2_z"] < MC_Z
    if verifier == "specinfer":
        ok = ok and out["tokens_vs_target"]["chi2_z"] < MC_Z
    if verifier == "wrong-deepest" and any(K >= 2 for K in branching[:-1]):
        ok = ok and out["tokens_vs_target"]["chi2_z"] > MC_Z
    out["pass"] = bool(ok)
    return out


MC_Z = 4.5


def chi2_z(x, k):
    """Wilson-Hilferty normal approximation of a chi-square(k) statistic x (upper tail: large z = significant)."""
    if k <= 0:
        return 0.0
    return ((x / k) ** (1 / 3) - (1 - 2 / (9 * k))) / (2 / (9 * k)) ** 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", nargs="?", default="all")
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--mc-n", type=int, default=100000)
    ap.add_argument("--mc-split", type=int, default=4)
    ap.add_argument("--verifiers", nargs="*", default=VERIFIERS)
    ap.add_argument("--mc-verifiers", nargs="*", default=None, help="restrict the mc part to these verifiers")
    ap.add_argument("--out", default=os.path.join(HERE, "results_exact_tree.json"))
    a = ap.parse_args()
    torch.set_num_threads(1)
    res = {}
    if os.path.exists(a.out):
        res = json.load(open(a.out))
    ctx = mp.get_context("spawn")
    if a.part in ("a", "all"):
        jobs = [(ci, t, v) for ci in range(len(CASES)) for t in TREES for v in a.verifiers]
        jobs.sort(key=lambda j: -(CASES[j[0]]["V"] ** (sum(j[1]) + j[1][0] * j[1][-1])))
        out = []
        with ctx.Pool(a.jobs) as pool:
            for r in pool.imap_unordered(job_a, jobs):
                out.append(r)
                print(json.dumps(r), flush=True)
        keep = [r for r in res.get("a", []) if r["verifier"] not in a.verifiers]
        res["a"] = sorted(keep + out, key=lambda r: (r["case"]["V"], r["tree"], r["verifier"]))
    if a.part in ("b", "all"):
        jobs = [(ci, t) for ci in range(len(CASES)) for t in [(1,), (1, 1), (1, 1, 1)]]
        out = []
        with ctx.Pool(a.jobs) as pool:
            for r in pool.imap_unordered(job_b, jobs):
                out.append(r)
                print(json.dumps(r), flush=True)
        res["b"] = out
    if a.part in ("mc", "all"):
        specs = [(0, (2, 2), v) for v in ("specinfer", "tilt-mcsd:2", "wrong-deepest")] + \
                [(1, (3, 1), v) for v in ("specinfer", "tilt-mcsd:0.5")]
        if a.mc_verifiers:
            specs = [sp for sp in specs if sp[2] in a.mc_verifiers]
        per = a.mc_n // a.mc_split
        jobs = [(ci, t, v, per, 10 ** 7 * (j + 1)) for (ci, t, v) in specs for j in range(a.mc_split)]
        acc = defaultdict(lambda: defaultdict(int))
        with ctx.Pool(a.jobs) as pool:
            for key, cnt in pool.imap_unordered(job_mc, jobs):
                for k, c in cnt.items():
                    acc[key][k] += c
        out = []
        for key in acc:
            r = mc_report(key, acc[key], per * a.mc_split)
            out.append(r)
            print(json.dumps(r), flush=True)
        res["mc"] = out
    json.dump(res, open(a.out, "w"), indent=1)
    print("written", a.out)
    verdict = [r.get("pass") is True for r in res.get("a", []) + res.get("mc", [])] + \
        [r.get("pass_") is True for r in res.get("b", [])]
    bad = verdict.count(False)
    print(f"{'PASS' if not bad else 'FAIL'}: {len(verdict) - bad}/{len(verdict)} checks", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
