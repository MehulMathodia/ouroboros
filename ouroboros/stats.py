from __future__ import annotations

import math
import random


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def paired_bootstrap(a: list[int], b: list[int], n_boot: int = 5000, seed: int = 0) -> tuple[float, float]:
    """Mean paired difference a-b and one-sided p-value for H0: a <= b."""
    d = [x - y for x, y in zip(a, b)]
    if not d:
        return 0.0, 1.0
    mean = sum(d) / len(d)
    nz = [x for x in d if x != 0]          # zero diffs contribute nothing; resample them implicitly
    if not nz:
        return 0.0, 1.0
    rng = random.Random(seed)
    n, le = len(d), 0
    for _ in range(n_boot):
        s = 0
        for _ in range(n):
            s += d[rng.randrange(n)]
        if s <= 0:
            le += 1
    return mean, le / n_boot


def sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))
