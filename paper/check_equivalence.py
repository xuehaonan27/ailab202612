"""Reproduce the equivalence sensitivity analysis from saved LP-5k predictions.

Run python3 -B paper/check_equivalence.py from the repository root. Requires NumPy.
Uses the paired resampling protocol in scripts/stats.py at upstream commit 210af00.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from compare_lr import ROOT, load, require


CONTRASTS = (("Early", "Shuffled"), ("Late", "Fixed25"))


def bootstrap(scores, draws=20_000, chunk=500):
    """Return paired accuracy differences in percentage points."""
    rng = np.random.default_rng(0)
    hits = {(lr, name): values.astype(np.float32)
            for lr, groups in scores.items() for name, values in groups.items()}
    seeds, images = next(iter(hits.values())).shape
    probs = np.full(images, 1.0 / images)
    diffs = {(lr, a, b): np.empty(draws) for lr in scores for a, b in CONTRASTS}
    for start in range(0, draws, chunk):
        size = min(chunk, draws - start)
        # Use the same image counts and seed indices for every method.
        weights = rng.multinomial(images, probs, size=size).astype(np.float32) / images
        indices = rng.integers(seeds, size=(size, seeds))
        # Accelerate can raise spurious FP flags for this float32 matmul.
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            acc = {key: np.take_along_axis(weights @ x.T, indices, axis=1).mean(axis=1)
                   for key, x in hits.items()}
        for (lr, a, b), delta in diffs.items():
            delta[start:start + size] = acc[lr, a] - acc[lr, b]
    return {key: 100 * delta for key, delta in diffs.items()}


def tost(delta, margin):
    """Unadjusted bootstrap TOST p-value with a one-replicate lower bound."""
    return max(np.mean(delta <= -margin), np.mean(delta >= margin), 1 / len(delta))


def main():
    labels = np.load(ROOT / "test_labels_cifar10.npy", allow_pickle=False)
    require(labels.shape == (10_000,) and np.all(np.bincount(labels) == 1000),
            "Unexpected CIFAR-10 test labels")
    splits = {}
    scores = {lr: load(lr, labels, splits) for lr in ("cosine", "constant")}
    print("\nLR        Contrast             90% CI (pp)        TOST p (±1)   TOST p (±0.5)")
    for (lr, a, b), delta in bootstrap(scores).items():
        lo, hi = np.percentile(delta, [5, 95])
        print(f"{lr:9} {a + ' - ' + b:20} [{lo:+.3f}, {hi:+.3f}]"
              f"    {tost(delta, 1):.5f}       {tost(delta, 0.5):.5f}")


if __name__ == "__main__":
    main()
