"""Sharpe ratio statistics that allow for fat tails and for picking the best of many tries.

All Sharpe ratios here are per observation (per trade or per day), not annualized.

References
    Bailey and Lopez de Prado (2012), The Sharpe Ratio Efficient Frontier.
    Bailey and Lopez de Prado (2014), The Deflated Sharpe Ratio.
"""

import math
from statistics import NormalDist
from typing import NamedTuple, Optional

import numpy as np

_NORMAL = NormalDist()
_EULER_GAMMA = 0.5772156649015329


class Moments(NamedTuple):
    n: int
    sharpe: float
    skew: float
    kurtosis: float  # 3 for a normal distribution

    @property
    def spread(self) -> float:
        """Standard error of the Sharpe ratio, times sqrt(n - 1)."""
        sr = self.sharpe
        variance = 1 - self.skew * sr + (self.kurtosis - 1) / 4 * sr * sr
        # Can only reach 0 for degenerate two-valued samples.
        return math.sqrt(max(variance, 1e-12))


def moments(results) -> Moments:
    x = np.asarray(results, dtype=float)
    if x.ndim != 1 or x.size < 3:
        raise ValueError("need at least 3 results")
    if not np.isfinite(x).all():
        raise ValueError("results contain a value that is not a number")
    centered = x - x.mean()
    m2 = float(np.mean(centered ** 2))
    if m2 <= (1e-12 * max(1.0, float(np.abs(x).max()))) ** 2:
        raise ValueError("every result is the same, so there is nothing to measure")
    return Moments(
        n=x.size,
        sharpe=float(x.mean() / x.std(ddof=1)),
        skew=float(np.mean(centered ** 3) / m2 ** 1.5),
        kurtosis=float(np.mean(centered ** 4) / m2 ** 2),
    )


def luck_factor(trials: int) -> float:
    """Expected best z-score among ``trials`` independent strategies with no skill."""
    if int(trials) != trials or trials < 1:
        raise ValueError("trials must be a whole number of 1 or more")
    if trials == 1:
        return 0.0
    first = _NORMAL.inv_cdf(1 - 1 / trials)
    second = _NORMAL.inv_cdf(1 - 1 / (trials * math.e))
    return (1 - _EULER_GAMMA) * first + _EULER_GAMMA * second


def probabilistic_sharpe(m: Moments, benchmark: float = 0.0) -> float:
    """One minus the p-value for a true Sharpe ratio no better than ``benchmark``."""
    return _NORMAL.cdf((m.sharpe - benchmark) * math.sqrt(m.n - 1) / m.spread)


def best_by_luck(trials: int, n: int, sharpe_variance: Optional[float] = None) -> float:
    """Sharpe ratio the best of ``trials`` skill-free strategies is expected to show.

    ``sharpe_variance`` is the variance of the Sharpe ratios across the versions
    tried. When it is unknown, 1 / (n - 1) is used: the variance that pure noise
    would give.
    """
    variance = 1 / (n - 1) if sharpe_variance is None else sharpe_variance
    if variance < 0:
        raise ValueError("sharpe_variance must be 0 or more")
    return math.sqrt(variance) * luck_factor(trials)


def deflated_sharpe(m: Moments, trials: int, sharpe_variance: Optional[float] = None) -> float:
    """Confidence that luck does not explain the result, after trying ``trials`` versions.

    This is one minus a p-value. It is not the probability that the edge is real.
    """
    return probabilistic_sharpe(m, best_by_luck(trials, m.n, sharpe_variance))


def trades_needed(m: Moments, trials: int = 1, confidence: float = 0.95) -> Optional[int]:
    """Results needed for the deflated Sharpe ratio to reach ``confidence``.

    Assumes future results look like the ones so far. None if there is no edge.
    With one trial this is the minimum track record length of Bailey and Lopez de Prado.
    """
    if m.sharpe <= 0:
        return None
    z = _NORMAL.inv_cdf(confidence)
    return math.ceil(1 + ((luck_factor(trials) + z * m.spread) / m.sharpe) ** 2)
