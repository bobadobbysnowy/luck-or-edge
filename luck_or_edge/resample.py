"""Bootstrap tests on a single list of trade results."""

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .bootstrap import Block, resolve_block, stationary_indices


def max_drawdown(results) -> np.ndarray:
    """Largest fall from a peak, as a positive number. Works on the last axis.

    The starting balance counts as a peak, so an account that only loses has a drawdown.
    """
    equity = np.cumsum(np.asarray(results, dtype=float), axis=-1)
    peak = np.maximum(np.maximum.accumulate(equity, axis=-1), 0.0)
    return (peak - equity).max(axis=-1)


@dataclass(frozen=True)
class MeanTest:
    mean: float
    low: float
    high: float
    p_value: float


def mean_test(results, *, samples: int = 5000, block: Block = None,
              confidence: float = 0.95, seed: Optional[int] = None) -> MeanTest:
    """Confidence interval for the average, and the chance of it if the true average were zero.

    The p-value is one-sided. It is the share of resamples of the results, shifted
    to average zero, whose average is at least as good as the one observed.
    """
    x = np.asarray(results, dtype=float)
    block = resolve_block(x, block)
    rng = np.random.default_rng(seed)
    means = np.concatenate([x[i].mean(axis=1) for i in stationary_indices(x.size, samples, rng, block)])
    mean = float(x.mean())
    tail = (1 - confidence) / 2
    low, high = np.quantile(means, [tail, 1 - tail])
    beaten = int(np.sum(means - mean >= mean - 1e-12 * max(1.0, abs(mean))))
    return MeanTest(mean, float(low), float(high), (1 + beaten) / (samples + 1))


@dataclass(frozen=True)
class Outlook:
    """What the same number of trades could look like if drawn again."""

    drawdowns: np.ndarray
    totals: np.ndarray
    bands: np.ndarray  # equity at 5%, 50% and 95%, one column per step
    steps: np.ndarray  # trade number of each column in bands

    @property
    def chance_of_loss(self) -> float:
        return float(np.mean(self.totals <= 0))

    def drawdown(self, quantile: float) -> float:
        return float(np.quantile(self.drawdowns, quantile))


def outlook(results, *, samples: int = 5000, block: Block = None,
            points: int = 120, seed: Optional[int] = None) -> Outlook:
    x = np.asarray(results, dtype=float)
    block = resolve_block(x, block)
    rng = np.random.default_rng(seed)
    steps = np.unique(np.linspace(1, x.size, min(points, x.size)).astype(int))
    drawdowns, totals, paths = [], [], []
    for index in stationary_indices(x.size, samples, rng, block):
        drawn = x[index]
        equity = np.cumsum(drawn, axis=1)
        drawdowns.append(max_drawdown(drawn))
        totals.append(equity[:, -1])
        paths.append(equity[:, steps - 1])
    bands = np.quantile(np.concatenate(paths), [0.05, 0.5, 0.95], axis=0)
    return Outlook(np.concatenate(drawdowns), np.concatenate(totals), bands, steps)
