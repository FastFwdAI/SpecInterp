"""Node verifiers of verifiers.py / baselines.py on random small nodes (CPU, float64).

Checks (max over nodes; V in {2, 3, 5, 8}, K in {1, 2, 3, 4}):
  parse   'specinterp:<s>' parses to ('tilt-mcsd', s); malformed and unknown method strings raise ValueError
  rrs     verifiers.rrs_chain_beta vs an independent numpy residual chain
  s0      tilt-mcsd at s = 0 emits exactly p (SpecInfer)
  span    SpecInterp law M: ln(M / p) has span <= s on supp M, M = 0 off supp p, KL(M || p) <= kappa(s)
  sample  exact enumeration (tests/enum_rng.py) of verifiers.decide over all child draws and coins (V <= 5, K <= 3):
          emitted law == node_output_law's M and P(accept) == beta, for specinfer, tilt-mcsd (s in {0.5, 3}) and
          every baseline
Usage: python src/tests/test_verifiers.py [--out results_verifiers.json]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import torch  # noqa: E402

import synth as S  # noqa: E402
import verifiers as VF  # noqa: E402
from enum_rng import enumerate_outcomes  # noqa: E402

SAMPLED = ("specinfer", "tilt-mcsd:0.5", "specinterp:3", "lenient:0.4", "cactus:0.01", "mix:0.3", "cascade:0.05")


def nodes(seed=0, reps=4):
    rng = np.random.default_rng(seed)
    for V in (2, 3, 5, 8):
        for _ in range(reps):
            yield "dirichlet", rng.dirichlet(np.ones(V)), rng.dirichlet(np.ones(V))
            yield "peaked", rng.dirichlet(np.full(V, 0.2)), rng.dirichlet(np.full(V, 0.2))
            p = rng.dirichlet(np.ones(V))
            q = np.zeros(V); q[rng.integers(V)] = 1.0
            yield "onehot_q", p, q
            q = rng.dirichlet(np.ones(V)); p = np.zeros(V); p[rng.integers(V)] = 1.0
            yield "onehot_p", p, q
            p = rng.dirichlet(np.ones(V)); q = p.copy()
            yield "p_eq_q", p, q
            p = rng.dirichlet(np.ones(V)); p[rng.integers(V)] = 0.0; p = p / p.sum() if p.sum() > 0 else np.ones(V) / V
            yield "zero_in_p", p, rng.dirichlet(np.ones(V))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "results_verifiers.json"))
    a = ap.parse_args()
    torch.set_num_threads(4)
    t0 = time.time()
    W = dict(rrs_beta=0.0, s0_M=0.0, span_over_s=0.0, off_support=0.0, kl_over_kappa=0.0, sample_law=0.0,
             sample_beta=0.0)
    where, nn, nsampled = {}, 0, 0
    bad = []

    def upd(key, val, tag):
        if val > W[key]:
            W[key] = val
            where[key] = tag

    # ---- parse
    if VF.parse_verifier("specinterp:2") != VF.parse_verifier("tilt-mcsd:2") or \
            VF.parse_verifier("specinterp:2") != ("tilt-mcsd", 2.0):
        bad.append("parse: specinterp alias")
    for v in ("typical:0.1", "bild:2", "medusa:0.1", "lantern:0.1", "dmix:0",
              "specinterp", "specinterp:1:2", "tilt-mcsd:-1", "tilt-mcsd:inf"):
        try:
            VF.parse_verifier(v)
            bad.append(f"parse: {v!r} accepted")
        except ValueError:
            pass
    for fam, p, q in nodes():
        V = len(p)
        pt = torch.tensor(p, dtype=torch.float64)
        qt = torch.tensor(q, dtype=torch.float64)
        for K in (1, 2, 3, 4):
            nn += 1
            tag = f"{fam} V={V} K={K}"
            # ---- RRS acceptance vs an independent numpy chain
            R, Wk = S.rrs_chain_np(p / p.sum(), q / q.sum(), K)
            upd("rrs_beta", abs(VF.rrs_chain_beta(pt / pt.sum(), qt / qt.sum(), K) - (1.0 - Wk)), tag)
            # ---- s = 0
            pl0 = VF.plan_node("tilt-mcsd", 0.0, pt, qt, K)
            upd("s0_M", float((pl0.M - pt / pt.sum()).abs().max()), tag)
            # ---- SpecInterp law
            for s in (0.25, 1.0, 3.0, 8.0):
                pl = VF.plan_node("tilt-mcsd", s, pt, qt, K)
                M = pl.M.numpy()
                pn = p / p.sum()
                upd("off_support", float(M[pn == 0].sum()) if (pn == 0).any() else 0.0, tag + f" s={s}")
                sup = M > 0
                if sup.any():
                    lr = np.log(M[sup] / pn[sup])
                    upd("span_over_s", float(lr.max() - lr.min()) / s, tag + f" s={s}")
                upd("kl_over_kappa", pl.kl / VF.kappa(s), tag + f" s={s}")
            # ---- sampler exactness by enumeration
            if V <= 5 and K <= 3:
                for ver in SAMPLED:
                    kind, s = VF.parse_verifier(ver)
                    pl = VF.plan_node(kind, s, pt, qt, K)

                    def fn(rng, pl=pl):
                        ch = [int(c) for c in rng.children(pl.q[None], K)[0].tolist()]
                        k, tok = VF.decide(pl, ch, rng)
                        return tok, k >= 0
                    res, _ = enumerate_outcomes(fn)
                    emit = np.zeros(V)
                    pacc = 0.0
                    for (tok, acc), pr in res.items():
                        emit[tok] += pr
                        pacc += pr * acc
                    Mt, bt = VF.node_output_law(pl)
                    upd("sample_law", float(np.abs(emit - Mt.numpy()).max()), tag + " " + ver)
                    upd("sample_beta", abs(pacc - bt), tag + " " + ver)
                    nsampled += 1
    tol = dict(rrs_beta=1e-12, s0_M=1e-15, span_over_s=1.0 + 1e-9, off_support=0.0, kl_over_kappa=1.0 + 1e-9,
               sample_law=1e-12, sample_beta=1e-12)
    W = {k: float(v) for k, v in W.items()}
    ok = {k: bool(W[k] <= tol[k]) for k in W}
    out = dict(nodes=nn, sampled_nodes=nsampled, secs=round(time.time() - t0, 1), worst=W, where=where, tol=tol,
               ok=ok, parse_failures=bad, all_ok=all(ok.values()) and not bad)
    print(json.dumps(out, indent=1))
    json.dump(out, open(a.out, "w"), indent=1)
    return 0 if out["all_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
