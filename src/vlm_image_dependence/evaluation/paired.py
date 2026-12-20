"""Image-level paired bootstrap for accuracy differences."""

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np


class Estimate(NamedTuple):
    mean: float
    low: float
    high: float


def paired_bootstrap(
    differences: Sequence[float] | np.ndarray,
    *,
    seed: int = 20260915,
    draws: int = 20_000,
) -> Estimate:
    """Take one contrast per image and return its mean and 95% percentile interval.

    Inputs should be in the desired reporting unit. Compute differences *before*
    resampling so that each draw retains all conditions for an image.
    """
    x = np.asarray(differences, dtype=float)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all() or draws < 1:
        raise ValueError("Expected finite paired differences, at least one image and one draw")
    rng = np.random.default_rng(seed)
    means = np.empty(draws)
    for start in range(0, draws, 512):
        batch = means[start : start + 512]
        indices = rng.integers(0, x.size, (batch.size, x.size))
        batch[:] = x[indices].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return Estimate(float(x.mean()), float(low), float(high))
