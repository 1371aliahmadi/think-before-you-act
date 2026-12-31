"""Intervals and paired tests, in a few lines."""
import numpy as np


def wilson(k, n, z=1.96):
    """95% interval for k successes in n tests."""
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return mid - half, mid + half


def bootstrap(values, groups=None, repeats=10000, seed=0):
    """Mean and 95% interval. With `groups`, whole groups are drawn, because their members are alike."""
    values, rng = np.asarray(values, float), np.random.default_rng(seed)
    if groups is None:
        means = values[rng.integers(0, len(values), (repeats, len(values)))].mean(1)
    else:
        groups = np.asarray(groups)
        names = np.unique(groups)
        sums = np.array([values[groups == g].sum() for g in names])
        counts = np.array([(groups == g).sum() for g in names])
        pick = rng.integers(0, len(names), (repeats, len(names)))
        means = sums[pick].sum(1) / counts[pick].sum(1)
    return values.mean(), *np.percentile(means, [2.5, 97.5])
