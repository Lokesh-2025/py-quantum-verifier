"""Small, dependency-free statistics (stdlib only — no scipy)."""
from __future__ import annotations

import math
from statistics import NormalDist

_N = NormalDist()


def wilson_interval(successes: int, total: int, alpha: float = 0.05) -> tuple[float, float]:
    """Wilson score interval at the (1 - 2*alpha) level."""
    if total <= 0:
        return 0.0, 1.0
    z = _N.inv_cdf(1 - alpha)
    p = successes / total
    z2 = z * z
    denom = 1 + z2 / total
    center = (p + z2 / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z2 / (4 * total * total)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def two_proportion_pvalue(k1: int, n1: int, k2: int, n2: int) -> float:
    """One-sided p-value for H1: p1 > p2 (pooled z-test)."""
    if n1 <= 0 or n2 <= 0:
        return 1.0
    p1, p2 = k1 / n1, k2 / n2
    pooled = (k1 + k2) / (n1 + n2)
    se = math.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    if se == 0:
        return 0.0 if p1 > p2 else 1.0
    return 1 - _N.cdf((p1 - p2) / se)


def tvd(a: dict, b: dict) -> float:
    ta, tb = sum(a.values()), sum(b.values())
    keys = set(a) | set(b)
    return 0.5 * sum(abs(a.get(k, 0) / ta - b.get(k, 0) / tb) for k in keys)


def required_shots(n_marked: int, n_qubits: int, amplification: float,
                   confidence: float = 0.95, power: float = 0.80) -> int | None:
    """Shots needed to tell p0=n_marked/2^n from p1=amplification*p0. None if no effect claimed."""
    p0 = n_marked / 2 ** n_qubits
    p1 = min(amplification * p0, 1.0)
    if p1 <= p0:
        return None
    za = _N.inv_cdf(1 - (1 - confidence) / 2)
    zb = _N.inv_cdf(power)
    pbar = (p0 + p1) / 2
    num = za * math.sqrt(2 * pbar * (1 - pbar)) + zb * math.sqrt(p0 * (1 - p0) + p1 * (1 - p1))
    return math.ceil((num / (p1 - p0)) ** 2)
