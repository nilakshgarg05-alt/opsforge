"""
Statistics used in the metrics. Plain functions, standard library only.
"""

from __future__ import annotations

import math
import random


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """
    95% confidence interval for a success rate (Wilson score interval).
    Better than "p +/- 1.96*sqrt(p(1-p)/n)" for small n or p near 0 or 1:
    it never goes below 0 or above 1, and 0/10 does not give the interval [0, 0].
    """
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half_width = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return (max(0.0, centre - half_width), min(1.0, centre + half_width))


def pass_at_k(n: int, c: int, k: int) -> float:
    """
    Chance that at least one of k trials (drawn from the n we ran) succeeds,
    given c of the n succeeded:  1 - C(n-c, k) / C(n, k).
    "Can the model solve it at all if we let it try k times?"
    """
    if k > n:
        raise ValueError("k cannot exceed the number of trials n")
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def pass_hat_k(n: int, c: int, k: int) -> float:
    """
    Chance that ALL k trials succeed:  C(c, k) / C(n, k).
    "Can we rely on it every time?" (pass^k, from tau-bench). Falls as k grows
    unless the model is consistent.
    """
    if k > n:
        raise ValueError("k cannot exceed the number of trials n")
    return math.comb(c, k) / math.comb(n, k)


def bootstrap_mean_ci(values: list[float], n_resamples: int = 2000, seed: int = 0,
                      level: float = 0.95) -> tuple[float, float]:
    """
    Confidence interval for the mean of `values` by bootstrap: resample the values
    with replacement many times, take the mean each time, and read off the middle
    `level` share of those means. Used for "model A minus model B" per task:
    if the interval excludes 0, the difference is unlikely to be luck.
    """
    if not values:
        return (0.0, 0.0)
    rng = random.Random(seed)  # seeded: the same data always gives the same interval
    means = sorted(sum(rng.choices(values, k=len(values))) / len(values)
                   for _ in range(n_resamples))
    tail = (1 - level) / 2 * 100
    return (percentile(means, tail), percentile(means, 100 - tail))


def percentile(values: list[float], p: float) -> float | None:
    """p-th percentile (0-100) with linear interpolation between the closest ranks."""
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * p / 100
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)
