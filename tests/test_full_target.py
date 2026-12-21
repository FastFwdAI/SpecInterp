"""Independent full-sequence distribution oracle for static ensemble/Cascades."""
from pathlib import Path
import itertools
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'src/tests')]
import torch
import tree
from enum_rng import enumerate_outcomes
from kv import engine, llamagen_kv as LK
from kv.test_kv_engine import tiny_module


class LawModel:
    V, N, device = 2, 3, torch.device('cpu')
    def __init__(self, is_draft, disjoint=False):
        self.is_draft, self.disjoint = is_draft, disjoint

    def law(self, h):
        if self.disjoint:
            return [1., 0.] if self.is_draft else [0., 1.]
        a = (0.8 if sum(h) % 2 == 0 else 0.35) if self.is_draft else (0.2 if len(h) % 2 == 0 else 0.9)
        return [a, 1-a]

    def dists(self, seqs, cond, from_pos=0):
        return torch.tensor([[self.law(row[:i].tolist()) for i in range(from_pos, len(row)+1)]
                             for row in seqs], dtype=torch.float64)


class FullTargetTest(unittest.TestCase):
    def test_exact_sequence_law(self):
        for disjoint in [False, True]:
            D, T = LawModel(True, disjoint), LawModel(False, disjoint)
            for method in ['mix:0', 'mix:0.5', 'mix:1', 'cascade:0', 'cascade:0.74']:
                kind, value = method.split(':'); value = float(value)
                expected = {}
                for seq in itertools.product(range(2), repeat=3):
                    pr = 1.
                    for i, tok in enumerate(seq):
                        p, q = T.law(seq[:i]), D.law(seq[:i])
                        law = [(1-value)*a+value*b for a,b in zip(p,q)] if kind == 'mix' else (
                            p if max(q) < max(p)-value else q)
                        pr *= law[tok]
                    expected[seq] = pr
                for br in [(1,), (2,)]:
                    for mode in ['sequential', 'batched']:
                        with self.subTest(disjoint=disjoint, method=method, branching=br, mode=mode):
                            def generate(rng):
                                out,_ = tree.generate(D,T,None,br,method,rng,n_tokens=3,node_logs=False,
                                    round_mode=mode,round_opts={'predraw':False} if mode=='batched' else None)
                                return tuple(out.tolist())
                            got,_ = enumerate_outcomes(generate)
                            for seq in expected:
                                self.assertAlmostEqual(got.get(seq,0.),expected[seq],places=12)

    def test_kv_leaf_and_tail_laws_against_uncached_model(self):
        torch.set_num_threads(1)
        model = tiny_module(19)
        kv = LK.KVLlamaGen(model)
        role = engine.KVRole(kv,'drafter')
        for br in [(2,2,1,1),(2,),(1,1)]:
            role.start(2)
            n, d = 0, len(br)
            st = engine.structure(br, torch.device('cpu'))
            role._ctx = (n,br,st)
            paths = torch.zeros((1,0),dtype=torch.long)
            for l in range(d+1):
                got = role.dists(paths,2,from_pos=l)[:,0]
                # Independent adapter starts with no retained KV for each path.
                for i,row in enumerate(paths):
                    refkv = LK.KVLlamaGen(model)
                    ref = engine.KVRole(refkv,'target')
                    ref.start(2);ref._ctx = (l,(),None)
                    expected = ref.dists(row[None],2,from_pos=l)[0,0]
                    torch.testing.assert_close(got[i],expected,rtol=1e-5,atol=1e-7)
                if l < d:
                    paths=torch.cat([paths.repeat_interleave(br[l],0),
                                     torch.arange(st.nl[l+1]).remainder(kv.V)[:,None]],1)
        role.start(2);role._ctx=(0,(),None)
        self.assertEqual(tuple(role.dists(torch.empty((1,0),dtype=torch.long),2,0).shape),(1,1,kv.V))


if __name__ == '__main__':
    unittest.main(verbosity=2)
