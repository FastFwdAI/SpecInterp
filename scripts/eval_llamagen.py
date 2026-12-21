#!/usr/bin/env python3
"""FID and Recall of LlamaGen ImageNet-256 samples (images.npy of scripts/generate.py), CPU only.

Protocol of the paper: Inception pool features from the ADM evaluator (LlamaGen's evaluations/c2i/evaluator.py,
TensorFlow), FID against the ImageNet reference statistics (mu, sigma), Recall with k = 3 nearest neighbours of the
generated manifold against 10000 reference features.  The paper uses 5000 images per point (labels i % 1000).

Reference assets (--assets): reference.npy (float32 [10000, 2048] pool features of the reference images) and
ref_stats.npz (mu [2048], sigma [2048, 2048]).  --make-reference builds both from the ADM reference batch
(VIRTUAL_imagenet256_labeled.npz of the ADM / LlamaGen evaluation instructions) with the same evaluator.

Run in a TensorFlow environment (the one of LlamaGen's evaluation instructions); no GPU is used.
  python scripts/eval_llamagen.py --make-reference --ref-batch VIRTUAL_imagenet256_labeled.npz --assets eval_assets \
      --evaluator third_party/LlamaGen/evaluations/c2i/evaluator.py --inception classify_image_graph_def.pb
  python scripts/eval_llamagen.py --run runs/llamagen_B_L --methods tilt-mcsd:1,specinfer --assets eval_assets \
      --evaluator third_party/LlamaGen/evaluations/c2i/evaluator.py --inception classify_image_graph_def.pb
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
from scipy.linalg import eigh


def fid(features, mu, cov):
    # symmetric eigensolver and float64 statistics
    x = features.astype(np.float64)
    ev, u = eigh(cov)
    root = (u * np.sqrt(ev.clip(0))) @ u.T
    cx = np.cov(x, rowvar=False)
    z = root @ cx @ root
    return float(np.square(x.mean(0) - mu).sum() + np.trace(cov) + np.trace(cx)
                 - 2 * np.sqrt(eigh((z + z.T) / 2, eigvals_only=True).clip(0)).sum())


def recall(features, reference, k=3):
    # k = 3 generated manifold; blockwise CPU computation
    x = np.asarray(features, dtype=np.float32)
    r = np.asarray(reference, dtype=np.float32)
    if len(x) <= k:
        raise ValueError("Recall requires at least four images")
    norm = np.square(x).sum(1)
    radii = []
    for start in range(0, len(x), 256):
        part = x[start:start + 256]
        d = np.maximum(np.square(part).sum(1)[:, None] + norm[None] - 2 * part @ x.T, 0)
        d[np.arange(len(part)), start + np.arange(len(part))] = np.inf
        radii.append(np.partition(d, k - 1, axis=1)[:, k - 1])
    radii = np.concatenate(radii)
    covered = 0
    for start in range(0, len(r), 256):
        part = r[start:start + 256]
        d = np.maximum(np.square(part).sum(1)[:, None] + norm[None] - 2 * part @ x.T, 0)
        covered += np.any(d <= radii[None], axis=1).sum()
    return float(covered / len(r))


def load_images(run, method, n_expected=None):
    images = np.load(Path(run) / method / "images.npy", mmap_mode="r", allow_pickle=False)
    if images.ndim != 4 or images.shape[1:] != (256, 256, 3) or images.dtype != np.uint8:
        raise ValueError(f"{method}: malformed images.npy {images.shape} {images.dtype}")
    if n_expected is not None and len(images) != n_expected:
        raise ValueError(f"{method}: {len(images)} images, expected {n_expected} (use --allow-partial for smoke runs)")
    return images


def main(a):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import tensorflow.compat.v1 as tf
    spec = importlib.util.spec_from_file_location("adm_evaluator", a.evaluator)
    adm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adm)
    adm.INCEPTION_V3_PATH = a.inception
    assets = Path(a.assets)
    config = tf.ConfigProto(device_count={"GPU": 0}, intra_op_parallelism_threads=a.threads,
                            inter_op_parallelism_threads=2, allow_soft_placement=True)
    with tf.Session(config=config) as sess:
        evaluator = adm.Evaluator(sess)
        if a.make_reference:
            assets.mkdir(parents=True, exist_ok=True)
            pool, spatial = evaluator.read_activations(a.ref_batch)
            stats, _ = evaluator.read_statistics(a.ref_batch, (pool, spatial))
            np.save(assets / "reference.npy", pool.astype(np.float32))
            np.savez(assets / "ref_stats.npz", mu=stats.mu, sigma=stats.sigma)
            print(f"wrote {assets / 'reference.npy'} {pool.shape} and {assets / 'ref_stats.npz'}", flush=True)
            return 0
        ref = np.load(assets / "reference.npy", allow_pickle=False)
        if ref.shape[1] != 2048 or not np.isfinite(ref).all():
            raise ValueError("Invalid reference features")
        with np.load(assets / "ref_stats.npz", allow_pickle=False) as st:
            mu, cov = st["mu"], st["sigma"]
        results = {}
        for method in a.methods.split(","):
            images = load_images(a.run, method, None if a.allow_partial else 5000)
            folder = Path(a.run) / method
            print(f"Extracting {method}: {len(images)} images", flush=True)
            features, _ = evaluator.compute_activations(images[i:i + 64] for i in range(0, len(images), 64))
            if features.shape != (len(images), 2048) or not np.isfinite(features).all():
                raise ValueError("Invalid generated features")
            np.save(folder / "features.npy", features)
            result = dict(method=method, n=len(images), FID=fid(features, mu, cov), Recall=recall(features, ref))
            (folder / "quality.json").write_text(json.dumps(result, indent=1) + "\n")
            results[method] = result
            print(json.dumps(result), flush=True)
    (Path(a.run) / "quality_summary.json").write_text(json.dumps(results, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", help="output directory of scripts/generate.py")
    p.add_argument("--methods", help="comma list of method folders under --run")
    p.add_argument("--assets", required=True, help="directory with reference.npy and ref_stats.npz")
    p.add_argument("--evaluator", required=True, help="LlamaGen evaluations/c2i/evaluator.py")
    p.add_argument("--inception", required=True, help="Inception graph classify_image_graph_def.pb")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--allow-partial", action="store_true", help="accept fewer than 5000 images (smoke runs)")
    p.add_argument("--make-reference", action="store_true", help="build reference.npy / ref_stats.npz and exit")
    p.add_argument("--ref-batch", help="--make-reference: ADM reference batch .npz")
    args = p.parse_args()
    if args.make_reference and not args.ref_batch:
        p.error("--make-reference needs --ref-batch")
    if not args.make_reference and not (args.run and args.methods):
        p.error("--run and --methods are required")
    raise SystemExit(main(args))
