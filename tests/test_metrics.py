"""FID / Recall helpers of scripts/eval_llamagen.py on synthetic features (CPU, no TensorFlow needed)."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from eval_llamagen import fid, recall  # noqa: E402


class QualityMetricTests(unittest.TestCase):
    def test_identical_statistics_have_zero_fid(self):
        x = np.random.default_rng(12).normal(size=(30, 5))
        self.assertAlmostEqual(fid(x, x.mean(0), np.cov(x, rowvar=False)), 0, places=10)

    def test_recall_matches_brute_force_generated_manifold(self):
        x = np.random.default_rng(12).normal(size=(280, 5)).astype(np.float32)
        r = np.random.default_rng(13).normal(size=(300, 5)).astype(np.float32)
        d = np.square(x[:, None] - x[None]).sum(2)
        np.fill_diagonal(d, np.inf)
        radius = np.sort(d, axis=1)[:, 2]
        expected = (np.square(r[:, None] - x[None]).sum(2) <= radius[None]).any(1).mean()
        self.assertEqual(recall(x, r), expected)


if __name__ == "__main__":
    unittest.main()
