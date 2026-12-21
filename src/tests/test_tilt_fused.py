"""tilt_fused (SPECTREE_TILT_FUSED=1) checks.  Run from the source root with SPECTREE_TILT_FUSED=1:
    python src/tests/test_tilt_fused.py --device cpu  [--out r.json]     node laws + tiny-model integration on the CPU
    python src/tests/test_tilt_fused.py --device cuda [--out r.json]     kernels vs the torch reference, graphs, cost,
                                                                     tiny-model integration on one GPU
cpu:  'tilt-mcsd' plans carry tilt_mcsd.target's law (the fused grid law) at K = 1, 2, 4; exhaustive enumeration of
      decide() reproduces it; ln(M/p) span <= s; KL <= s^2/8; distance to the converged laws (kaware_law).
cuda: tilt_fused.law_rows on CUDA == tilt_fused_ref on the CPU (V = 32, 1000, 16384, 64000; K = 1, 2; default knobs
      and GRID 16 x ROUNDS 2), normalised and raw, zero rows of p / q, graph replay == eager, plan_nodes rows, and
      the per-call cost against the previous paths (shared GPU: not a wall-clock claim)."""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "kv"))
import verifiers as VF  # noqa: E402
import tilt_mcsd as TM  # noqa: E402
import tilt_fused as TF  # noqa: E402
import tilt_fused_ref as TFR  # noqa: E402
import kaware_law as KL  # noqa: E402
import kaware_fast as KF  # noqa: E402
import test_tilt_mcsd as T0  # noqa: E402
from enum_rng import enumerate_outcomes  # noqa: E402

F64 = torch.float64
S = (0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 8.0)


def pair(B, V, seed, sig=2.5, d=1.2):
    g = torch.Generator().manual_seed(seed)
    zp = sig * torch.randn(B, V, generator=g)
    zq = zp + d * torch.randn(B, V, generator=g)
    return torch.softmax(zp, -1).float(), torch.softmax(zq, -1).float()


def cpu_nodes():
    cases = [([.7, .2, .1], [.1, .3, .6]), ([1., 0., 0.], [0., .5, .5]), ([.5, .5, 0.], [0., .5, .5]),
             ([.2, .3, .5], [.2, .3, .5]), ([.01, .09, .9], [1., 0., 0.]), ([.25, .25, .25, .25], [.7, .1, .1, .1])]
    gen = torch.Generator().manual_seed(4242)
    for V in (3, 4, 5):
        for _ in range(6):
            p = torch.rand(V, generator=gen, dtype=F64) ** 2
            q = torch.rand(V, generator=gen, dtype=F64) ** 3
            cases.append(((p / p.sum()).tolist(), (q / q.sum()).tolist()))
    w = dict(law=0.0, enum=0.0, span=0.0, kl=0.0, conv=0.0)
    n = 0
    for a, b in cases:
        p = torch.tensor(a, dtype=F64)
        q = torch.tensor(b, dtype=F64)
        for s in S:
            for K in (1, 2, 4):
                plan = VF.plan_node("tilt-mcsd", s, p, q, K)
                exp = TM.target(p, q, s, K=K)[0]
                w["law"] = max(w["law"], float((plan.M - exp).abs().sum()))
                conv = KL.kaware_exact(p[None], q[None], s)[0] if (K == 2 and TM.KAWARE) else KL.kaware(p[None], q[None], s, 0)[0]
                w["conv"] = max(w["conv"], float((plan.M - conv).abs().sum()))

                def sample(rng, plan=plan, K=K):
                    return VF.decide(plan, rng.children(q[None], K)[0].tolist(), rng)[1]
                dist, _ = enumerate_outcomes(sample, max_leaves=200000)
                act = torch.tensor([dist.get(i, 0.0) for i in range(p.numel())], dtype=F64)
                w["enum"] = max(w["enum"], float((act - plan.M).abs().max()))
                sup = plan.M > 0
                lr = torch.log(plan.M[sup] / p[sup])
                w["span"] = max(w["span"], float(lr.max() - lr.min()) - s)
                w["kl"] = max(w["kl"], float((plan.M[sup] * lr).sum()) - s * s / 8.0)
                n += 1
    assert w["law"] < 1e-12 and w["enum"] < 1e-12 and w["span"] < 1e-9 and w["kl"] < 1e-12, w
    if TF.GATE == 0:
        assert w["conv"] < 0.2, w
    return dict(plans=n, gate=TF.GATE, **w)


def bench(fn, args, n=400):
    for _ in range(5):
        fn(*args)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = fn(*args)
    for _ in range(20):
        g.replay()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        g.replay()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n * 1e3, out


def cuda_checks():
    import verifiers_gpu as VG
    dev = torch.device("cuda")
    res = dict(gpu=torch.cuda.get_device_name(0), grid=TF.GRID, rounds=TF.ROUNDS, gate=TF.GATE)
    worst = dict(ref=0.0, raw=0.0, graph=0.0, plan=0.0, err=0.0, gate=0.0)
    nbig = 0
    ncmp = 0
    for V in (32, 1000, 16384, 64000):
        P, Q = pair(5, V, V)
        P[0, : V // 8] = 0.0                                         # zero target mass, drafter mass off supp p
        Q[1, V // 2:] = 0.0
        P = P * 3.0                                                  # unnormalised rows
        for s in S:
            for K in (1, 2):
                for G, R, gt in ((None, None, 0.0), (16, 2, 0.0), (None, None, 0.3 / V), (None, None, 2.0 / V)):
                    Mc, _ = TF.law_rows(P, Q, s, K=K, grid=G, rounds=R, gate=gt)
                    Mg, eg = TF.law_rows(P.to(dev), Q.to(dev), s, K=K, grid=G, rounds=R, gate=gt)
                    if gt > 0:                                       # gated tokens sit exactly at the lower level
                        pn = P.double().to(dev)
                        pn = pn / pn.sum(-1, keepdim=True)
                        rt = torch.where((pn < gt) & (pn > 0), Mg / pn, torch.full_like(Mg, float("nan")))
                        lo_ = torch.where((pn > 0), Mg / pn, torch.full_like(Mg, float("inf"))).amin(-1, keepdim=True)
                        dev_ = torch.nan_to_num((rt / lo_ - 1.0).abs(), nan=0.0).max()
                        worst["gate"] = max(worst.get("gate", 0.0), float(dev_))
                    d = float((Mg.cpu() - Mc).abs().sum(-1).max())
                    ncmp += 1
                    nbig += d > 1e-4                                 # (the kernels search in fp32: ~1e-6 expected)
                    worst["ref"] = max(worst["ref"], d)
                    worst["err"] = max(worst["err"], float(eg.max()))
                    Mu, _ = TF.law_rows(P.to(dev), Q.to(dev), s, K=K, grid=G, rounds=R, normalise=False, gate=gt)
                    worst["raw"] = max(worst["raw"], float((Mu / Mu.sum(-1, keepdim=True) - Mg).abs().sum(-1).max()))
            if V in (32, 16384):
                for K in (1, 2):
                    Pd, Qd = P.to(dev).double().contiguous(), Q.to(dev).double().contiguous()
                    fn = lambda a, b: TF.law_rows(a, b, s, K=K)[0]   # noqa: E731
                    eager = fn(Pd, Qd).clone()
                    _, out = bench(fn, (Pd, Qd), n=3)
                    worst["graph"] = max(worst["graph"], float((out - eager).abs().max()))
                    plans = VG.plan_nodes("tilt-mcsd", s, Pd, Qd, K, diag=False)
                    for b in range(P.shape[0]):
                        refp = VF.plan_node("tilt-mcsd", s, P[b].double(), Q[b].double(), K)
                        worst["plan"] = max(worst["plan"], float((plans[b].M.cpu() - refp.M).abs().sum()))
    assert worst["ref"] < 1e-3 and worst["raw"] < 1e-12 and worst["graph"] == 0.0 and worst["err"] == 0.0, worst
    assert nbig == 0, (nbig, ncmp)
    assert worst["plan"] < 1e-4, worst
    assert worst.get("gate", 0.0) < 1e-9, worst
    res["checks"] = dict(worst, comparisons=ncmp, cell_flips=int(nbig))
    cost = {}
    kern = TM.kernel()
    for B, K in ((3, 2), (2, 1), (1, 1)):
        P, Q = pair(B, 16384, 7 + B)
        P, Q = P.to(dev).double().contiguous(), Q.to(dev).double().contiguous()
        cases = {"fused": lambda a, b: TF.law_rows(a, b, 2.0, K=K)[0],
                 "fused raw": lambda a, b: TF.law_rows(a, b, 2.0, K=K, normalise=False)[0],
                 "fused 16x2 raw": lambda a, b: TF.law_rows(a, b, 2.0, K=K, grid=16, rounds=2, normalise=False)[0],
                 "fused 64x1 raw": lambda a, b: TF.law_rows(a, b, 2.0, K=K, grid=64, rounds=1, normalise=False)[0],
                 "fused gated raw": lambda a, b: TF.law_rows(a, b, 2.0, K=K, normalise=False, gate=2e-5)[0],
                 "old": (lambda a, b: KF.kaware_fast(a, b, 2.0, 1, 4095)) if K == 2 else
                        (lambda a, b: kern.clip_law_only(a, b, 2.0)[0])}
        for name, fn in cases.items():
            ms, _ = bench(fn, (P, Q))
            cost[f"B{B}_K{K} {name}"] = round(ms, 4)
            print(f"B{B} K{K} {name:16s} {ms:7.4f} ms", flush=True)
    res["graph_replay_ms"] = cost
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out")
    args = ap.parse_args()
    assert TM.FUSED, "run with SPECTREE_TILT_FUSED=1"
    torch.set_num_threads(2)
    torch.manual_seed(42)
    with torch.inference_mode():
        res = dict(fused=True, kaware=bool(TM.KAWARE))
        if args.device == "cpu":
            res["node_checks"] = cpu_nodes()
        else:
            res.update(cuda_checks())
    res["integration"] = T0.integration(args.device)
    rec = res["integration"].pop("records")
    res["token_digest"] = [sum((i + 1) * t for i, t in enumerate(r["tokens"])) for r in rec]
    res["status"] = "PASS"
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))
    print("TILT_FUSED_OK")
