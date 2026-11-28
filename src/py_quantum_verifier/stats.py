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


def _log_pmf(k: int, n: int, p: float) -> float:
    if p <= 0.0:
        return 0.0 if k == 0 else -math.inf
    if p >= 1.0:
        return 0.0 if k == n else -math.inf
    return (math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
            + k * math.log(p) + (n - k) * math.log1p(-p))


def binom_tail(k: int, n: int, p: float, alternative: str) -> float:
    """Exact one-sided binomial p-value: 'less' = P(X <= k), 'greater' = P(X >= k)."""
    rng = range(0, k + 1) if alternative == "less" else range(k, n + 1)
    # log-sum-exp for stability
    logs = [_log_pmf(i, n, p) for i in rng]
    m = max(logs, default=-math.inf)
    if m == -math.inf:
        return 0.0
    return min(1.0, math.exp(m) * sum(math.exp(x - m) for x in logs))


def norm_ppf(q: float) -> float:
    return _N.inv_cdf(q)
