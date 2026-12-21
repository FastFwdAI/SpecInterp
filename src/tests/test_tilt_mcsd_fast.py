"""Fast-law equivalence, metadata and reference fallback tests (CUDA)."""
import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tests'))
sys.path.insert(0, str(ROOT / 'kv'))
import verifiers as VF
import verifiers_gpu as VG
import tilt_mcsd as TM
import tilt_law_gpu as TL
import round_gpu as RG
import tree as TR
import test_kv_engine as KT
from kv import engine as E


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("test_tilt_mcsd_fast.py is a CUDA test (this torch build sees no CUDA device)")
    torch.set_num_threads(2)
    torch.manual_seed(55)
    out = dict(scope='correctness only, shared GPU; no timing evidence')
    with torch.inference_mode():
        for value in ('tilt-mcsd', 'tilt-mcsd:-1', 'tilt-mcsd:nan',
                      'tilt-mcsd:inf', 'tilt-mcsd:1:2', 'tilt-mcsdfoo:1'):
            try:
                VF.parse_verifier(value)
            except ValueError:
                pass
            else:
                raise AssertionError(value)
        assert VF.parse_verifier(('tilt-mcsd', 8)) == ('tilt-mcsd', 8.)

        # sorting solver: the exact law; fused solver: a fixed point whose precision costs optimality only
        # (RRS is exact for any normalised M), same tolerance as test_tilt_fused.py
        LAW_TOL = 1e-3 if TM.FUSED else 1e-10
        worst = 0.
        checked = flagged = 0
        for V in (3, 32, 16384, 64000):
            p = torch.softmax(3 * torch.randn(4, V, dtype=torch.float64, device='cuda'), -1)
            q = torch.softmax(3 * torch.randn_like(p), -1)
            p[0] = 0; p[0, 0] = 1
            q[0] = 0; q[0, 1] = 1  # disjoint support
            q[1] = p[1]            # equal laws
            p[2, :V//2] = 0; p[2] /= p[2].sum()  # sparse target
            for s in (0., 1e-12, 1., 2., 3., 4., 8., 32., 700., 1000.):
                M, err = TM.target(p, q, s)
                ref, _ = TM.target(p, q, s, reference=True)
                good = err <= 1e-12
                flagged += int((~good).sum())
                delta = (M - ref).abs().sum(1)
                if good.any():
                    worst = max(worst, float(delta[good].max()))
                    assert float(delta[good].max()) < LAW_TOL, (V, s, delta, err)
                assert bool(torch.isfinite(M).all())
                assert bool((M[p == 0] == 0).all())
                checked += len(p)
        out.update(law_rows=checked, max_L1_error=worst, flagged_rows=flagged)

        p = torch.tensor([[.7, .2, .1]], device='cuda', dtype=torch.float64)
        q = torch.tensor([[.1, .3, .6]], device='cuda', dtype=torch.float64)
        for K in (1, 2, 4):
            pl = VG.plan_nodes('tilt-mcsd', 2, p, q, K, diag=True)[0]
            expected = TL.kl_rows(pl.M, pl.p)
            assert abs(pl.kl - float(expected)) < 1e-12 and pl.kl > 0
            assert pl.kind == 'tilt-mcsd' and pl.s == 2
            assert torch.allclose(pl.p, p[0], atol=1e-14, rtol=0)
            fast = VG.plan_nodes('tilt-mcsd', 2, p, q, K, diag=False)[0]
            assert torch.equal(pl.M, fast.M)
            zero = VG.plan_nodes('tilt-mcsd', 0, p, q, K)[0]
            base = VG.plan_nodes('specinfer', 0, p, q, K)[0]
            assert torch.equal(zero.R, base.R) and zero.kl == 0.
        out['diagnostics_and_s0'] = 'PASS'

        # Direct-node fallback: flag a deliberately wrong fast law. No uniforms
        # may be consumed before re-planning with the independent reference.
        original = TM.target
        def bad_target(P, Q, s, reference=False, K=1, raw=False):
            if reference:
                return original(P, Q, s, reference=True, K=K, raw=raw)
            return Q / Q.sum(1, keepdim=True), torch.ones(P.shape[0], device=P.device, dtype=P.dtype)
        with patch.object(TM, 'target', bad_target):
            VG.GRAPHS.clear()
            for seed in range(20):
                pl = VG.plan_node('tilt-mcsd', 2, p, q, 2)
                ref = VG.plan_node('tilt-mcsd-ref', 2, p, q, 2)
                a, b = TR.TorchRNG(seed), TR.TorchRNG(seed)
                assert VF.decide(pl, [2, 1], a) == VF.decide(ref, [2, 1], b)
                assert torch.equal(a.g.get_state(), b.g.get_state())
                assert pl.method == 'tilt-reference-fallback+mcsd'
                assert abs(pl.kl - ref.kl) < 1e-12
        VG.GRAPHS.clear()
        out['direct_fallback_cases'] = 20

        mt = KT.tiny_module(12, V=32, grid=(4,4), dtype=torch.bfloat16, device='cuda')
        md = KT.tiny_module(11, V=32, grid=(4,4), dtype=torch.bfloat16, device='cuda', like=mt)
        D, T = KT.kv_pair(md, mt, scratch=64, graphs=True, graph_bucket=64,
                         strict_graphs=True, attn='sdpa', sdpa_backend='auto', chain_fast=True)
        rk = RG._rk()
        count = 0
        for s in (1, 2, 3, 4, 8):
            common = dict(n_tokens=16, node_logs=True, round_mode='batched',
                          round_opts=dict(graphs=True, merge=True))
            rng_a, rng_b = TR.TorchRNG(29), TR.TorchRNG(29)
            with patch.object(rk, 'FORCE', 'all'):
                a, rounds = E.generate_kv(D, T, 1, [2,2,1,1], f'tilt-mcsd:{s}', rng_a, **common)
            b, _ = E.generate_kv(D, T, 1, [2,2,1,1], f'tilt-mcsd-ref:{s}', rng_b, **common)
            assert torch.equal(rng_a.g.get_state(), rng_b.g.get_state())
            assert torch.equal(a, b), (s, a, b)
            assert sum(r.get('fast', {}).get('fallbacks', 0) for r in rounds) > 0
            count += 1
        out['forced_round_fallback_cases'] = count

        # Exercise the ordinary fast diagnostics and recorded-law checker.
        _, rounds = E.generate_kv(D, T, 1, [2,2,1,1], 'tilt-mcsd:2', TR.TorchRNG(17),
                                 n_tokens=16, node_logs=True, round_mode='batched',
                                 round_opts=dict(graphs=False, merge=True, fp_record=True))
        records = [rec for r in rounds for rec in r.get('fp_records', [])]
        assert records and all(check_fast(rec)['ok'] for rec in records)
        assert all(n['kl'] >= 0 for r in rounds for n in r['nodes'])
        assert any(n['kl'] > 0 for r in rounds for n in r['nodes'])
        assert not RG.GRAPHS.bad and not VG.GRAPHS.bad
        out.update(recorded_laws_checked=len(records), round_graph_stats=dict(RG.STATS), status='PASS')
    destination = Path(args.out) if args.out else ROOT / 'validation_tilt_mcsd/fast_checks.json'
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps(out, indent=2))



def check_fast(rec):
    """a recorded fast SpecInterp node law (round_k2.make_record) against the sorted reference law of the same node
    ('tilt-mcsd-ref'), including support, normalisation and flag consistency."""
    import math
    ref = VF.plan_node("tilt-mcsd-ref", rec["s"], rec["p"], rec["q"], rec["K"])
    M = rec["M"]
    l1 = float((M - ref.M).abs().sum())
    mass_error = abs(float(M.sum()) - 1.0)
    valid = bool(torch.isfinite(M).all() and (M >= 0).all())
    valid = valid and not bool(((M > 0) & (ref.p == 0)).any())
    flagged, fixed = rec["fast"]["status"] > 0, bool(rec["fast"]["fixed"])
    consistent = flagged == fixed and math.isfinite(float(rec["fast"]["status"]))
    tol = 1e-3 if TM.FUSED else 1e-10                       # as LAW_TOL in main()
    return dict(ok=valid and l1 <= tol and mass_error <= 1e-12 and consistent, L1_ref=l1, mass=mass_error)


if __name__ == '__main__':
    main()
