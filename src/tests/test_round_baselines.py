"""Batched rounds of the baselines (round_gpu + baselines.batch_level) against the sequential path, CPU.

  same  tree.generate with the same TorchRNG seed, round_mode 'batched' (predraw) vs 'sequential': identical tokens
        and flags (synthetic two-model AR, several trees, every baseline kind, node_logs off and on)
  enum  exact enumeration (EnumRNG, no predraw) of ONE round from several prefixes: the {(tokens, flags): prob}
        kernel of the batched round == that of the sequential round (tol 1e-12)
  table batch_level's table / fallback law == the per-node plan's decide quantities (law of plan_node) on random
        nodes with V up to 16384 (fallback law compared after normalisation)
Usage: python src/tests/test_round_baselines.py [all|same|enum|table]     (default all; exit 1 on FAIL)
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import torch  # noqa: E402

import baselines as BL  # noqa: E402
import synth as S  # noqa: E402
import tree as TR  # noqa: E402
from enum_rng import enumerate_outcomes  # noqa: E402

VERS = ["mix:0.3", "cascade:0.0", "cascade:-1", "lenient:0.4", "lenient:1", "cactus:0.5", "cactus:0"]
TREES = [(1, 1), (2, 1), (2, 2), (3, 1), (2, 2, 1, 1)]


def models(V, L, seed):
    PT, PD = S.random_pair(V, L, seed)
    return S.TableModel(PD, V, L), S.TableModel(PT, V, L)


def main():
    part = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if len(sys.argv) > 2 or part not in ('all', 'same', 'enum', 'table'):
        print(__doc__)
        return 0 if part in ('-h', '--help') and len(sys.argv) == 2 else 2
    bad = []
    n_same = 0
    for V, L, seed in (() if part not in ('all', 'same') else ((5, 7, 3), (8, 5, 4))):
        D, T = models(V, L, seed)
        for br in TREES:
            print('same', V, br, flush=True)
            for v in VERS:
                for logs in (False, True):
                    outs = []
                    for mode in ("sequential", "batched"):
                        rng = TR.TorchRNG(1234)
                        toks, rounds = TR.generate(D, T, None, br, v, rng, n_tokens=L, node_logs=logs, round_mode=mode)
                        outs.append((toks.tolist(), [r["flags"] for r in rounds],
                                     [[(n["l"], n["acc"], n["beta"]) for n in r["nodes"]] for r in rounds] if logs else None))
                    n_same += 1
                    if outs[0][:2] != outs[1][:2] or (logs and outs[0][2] != outs[1][2]):
                        bad.append(("same", V, br, v, logs))
    worst = 0.0
    V, L = 4, 4
    D, T = models(V, L, 12)
    for br in ([] if part not in ('all', 'enum') else [(1, 1), (2, 1), (2, 2), (3, 1)]):
        print('enum', br, flush=True)
        for v in VERS:
            for h in (((), (1,), (0, 2)) if br in ((1, 1), (2, 1)) else ((),)):
                ht = torch.tensor(h, dtype=torch.long)
                ker = []
                for mode in ("sequential", "batched"):
                    def fn(rng, mode=mode):
                        toks, flags, _ = TR.run_round(D, T, None, ht, br, v, rng, L, node_logs=False, round_mode=mode,
                                                      round_opts=dict(predraw=False) if mode == "batched" else None)
                        return tuple(toks), tuple(flags)
                    ker.append(enumerate_outcomes(fn)[0])
                keys = set(ker[0]) | set(ker[1])
                worst = max(worst, max(abs(ker[0].get(k, 0) - ker[1].get(k, 0)) for k in keys))
    if worst > 1e-12:
        bad.append(("enum", worst))
    g = torch.Generator().manual_seed(7)
    wt = 0.0
    for V in (() if part not in ('all', 'table') else (3, 64, 16384)):
        P = torch.rand(6, V, dtype=torch.float64, generator=g) ** 3
        Q = torch.rand(6, V, dtype=torch.float64, generator=g) ** 3
        for K in (1, 2, 4):
            Y = torch.multinomial(Q, K, replacement=True, generator=g)
            for v in VERS:
                kind, knob = BL.parse(v)
                a, W = BL.batch_level(kind, knob, P, Q, Y, K)
                for i in range(6):
                    pl = BL.plan_node(kind, knob, P[i], Q[i], K)
                    ch = pl.chain
                    for j in range(K):
                        y = int(Y[i, j]); qy = float(pl.q[y])
                        if kind in BL.RRS_KINDS:
                            R = pl.T
                            for _ in range(j):
                                R = BL._next(R, pl.q)
                            ref = min(1.0, float(R[y]) / qy)
                        elif kind == "lenient":
                            ref = min(1.0, float(ch[j][y]) / (knob * qy))
                        else:
                            ref = min(1.0, BL._gamma1(float(ch[j][y]), knob) / qy)
                        wt = max(wt, abs(float(a[i, j]) - ref))
                    # fallback law: compare the emitted law rebuilt from the table... (normalised fallback rows)
                    if kind in BL.RRS_KINDS:
                        Wr = pl.T
                        for _ in range(K):
                            Wr = BL._next(Wr, pl.q)
                    elif kind == "lenient":
                        Wr = ch[K]
                    else:
                        continue                              # cactus: fallback depends on x_K (covered by same/enum)
                    wt = max(wt, float((W[i] / W[i].sum() - Wr / Wr.sum()).abs().max()))
    if wt > 1e-12:
        bad.append(("table", wt))
    print(f"same: {n_same} runs; enum worst {worst:.2e}; table worst {wt:.2e}")
    print("FAIL" if bad else "PASS", bad[:10])
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
