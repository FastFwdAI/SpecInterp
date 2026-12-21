"""CPU integration checks of unified API on tiny real LlamaGen architectures."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch
import comparison
from kv import engine, llamagen_kv as LK
from kv.test_kv_engine import tiny_module
from tree import TorchRNG


class ComparisonTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.t = tiny_module(12)
        cls.d = tiny_module(11, like=cls.t, eps=0.3)

    def adapters(self):
        return LK.KVLlamaGen(self.d), LK.KVLlamaGen(self.t)

    def sample(self, method, mode="batched", **kw):
        d, t = self.adapters()
        return comparison.generate(d, t, 2, method, seed=13, n_tokens=16,
                                   round_mode=mode, **kw)[0]

    def test_tilt_zero_is_specinfer(self):
        self.assertTrue(torch.equal(self.sample("tilt-mcsd:0"), self.sample("specinfer")))

    def test_tree_modes_and_direct_engine(self):
        for method in ("specinfer", "tilt-mcsd:2", "lenient:0.5", "cactus:0.001",
                       "mix:0.3", "cascade:0.01"):
            with self.subTest(method=method):
                out = self.sample(method)
                self.assertTrue(torch.equal(out, self.sample(method, "sequential")))
                d, t = self.adapters()
                ref, _ = engine.generate_kv(engine.KVRole(d, "drafter"), engine.KVRole(t, "target"),
                    2, (2, 2, 1, 1), method, TorchRNG(13), n_tokens=16,
                    node_logs=False, round_mode="batched")
                self.assertTrue(torch.equal(out, ref))

    def test_lossless_baseline_endpoints(self):
        si = self.sample("specinfer")
        for method in ("lenient:1", "cactus:0", "mix:0", "cascade:-1"):
            with self.subTest(method=method):
                self.assertTrue(torch.equal(self.sample(method), si))

    def test_ar_and_alias(self):
        self.assertEqual(len(self.sample("ar")), 16)
        self.assertTrue(torch.equal(self.sample("specinterp:2"), self.sample("tilt-mcsd:2")))

    def test_reject_unknown_or_wrong_methods(self):
        for method in ("bild-full", "dmix:0", "bild:9", "typical:0.1"):
            with self.subTest(method=method):
                with self.assertRaises(ValueError):
                    self.sample(method)


if __name__ == "__main__":
    unittest.main(verbosity=2)
