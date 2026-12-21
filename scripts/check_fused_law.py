#!/usr/bin/env python3
"""GPU check of the fused SpecInterp law (CUDA only): for K = 1 / 2 and the seven strengths of the paper, the fused
Triton law under CUDA-graph capture against its torch reference on the CPU (L1 < 1e-4), finite / normalised rows,
correct replay with changed inputs, and s = 0 equals the target law.

  python scripts/check_fused_law.py [--out check_dir]
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def gpu_law_witness(out):
    import torch
    import tilt_mcsd as TM
    cfg = TM.configuration()
    assert cfg['fused'] and (cfg['grid'], cfg['rounds'], cfg['gate']) == (16, 2, 0)
    gen = torch.Generator().manual_seed(20261115)
    p = torch.softmax(2.5 * torch.randn(4, 16384, generator=gen, dtype=torch.float64), -1)
    q = torch.softmax(2.5 * torch.randn(4, 16384, generator=gen, dtype=torch.float64), -1)
    p[0, :4096] = 0
    p /= p.sum(-1, keepdim=True)
    q[1] = p[1]
    pg, qg = p.cuda(), q.cuda()
    checks = []
    for K in [1, 2]:
        for s in [.25, .5, 1, 2, 3, 4, 8]:
            ref, _ = TM.target(p, q, s, K=K, reference=True)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    TM.target(pg, qg, s, K=K)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                got, err = TM.target(pg, qg, s, K=K)
            graph.replay()
            first = got.clone()
            delta = float((got.cpu() - ref).abs().sum(-1).max())
            assert delta < 1e-4, (K, s, delta)
            assert float(err.max()) == 0 and torch.isfinite(got).all() and (got >= 0).all()
            torch.testing.assert_close(got.sum(-1), torch.ones(4, device='cuda', dtype=got.dtype), rtol=0, atol=1e-12)
            pg.copy_(p.flip(0))
            qg.copy_(q.flip(0))
            graph.replay()
            assert torch.equal(got, first.flip(0)), (K, s, 'changed-input replay')
            pg.copy_(p)
            qg.copy_(q)
            checks.append(dict(K=K, s=s, l1_vs_cpu=delta))
    m0, _ = TM.target(pg, qg, 0, K=2)
    torch.testing.assert_close(m0, pg, rtol=1e-12, atol=1e-12)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'gpu_law_witness.json').write_text(json.dumps(dict(
        ok=True, configuration=cfg, checks=checks, changed_input_replay=True,
        zero_strength_equals_target=True, gpu=torch.cuda.get_device_name(0)), indent=1) + "\n")
    print('FUSED_LAW_OK', flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="check_fused_law")
    out = Path(ap.parse_args().out)
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("check_fused_law.py is a CUDA check (this torch build sees no CUDA device)")
    gpu_law_witness(out)
