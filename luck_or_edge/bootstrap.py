"""Stationary bootstrap (Politis and Romano, 1994).

Resamples a series in blocks of random length, so streaks in the original
results survive in the resampled ones.

References
    Politis and White (2004), Automatic Block-Length Selection for the Dependent Bootstrap.
    Patton, Politis and White (2009), Correction to "Automatic Block-Length Selection".
"""

import math
from typing import Iterator, Optional, Union

import numpy as np

_CELLS_PER_BATCH = 2_000_000

Block = Union[None, float, str]


def default_block(n: int) -> float:
    """Average block length used when none is given: the cube root of n."""
    return max(1.0, round(n ** (1 / 3)))


def _flat_top(t: np.ndarray) -> np.ndarray:
    """Trapezoid lag window of Politis and Romano: 1 up to 1/2, then falling to 0 at 1."""
    t = np.abs(t)
    return np.where(t <= 0.5, 1.0, np.where(t <= 1.0, 2.0 * (1.0 - t), 0.0))


def optimal_block(results) -> float:
    """Average block length for the stationary bootstrap, chosen from the data.

    The Politis and White (2004) rule with the Patton, Politis and White (2009)
    correction, following the tuning in Patton's reference code. It finds where the
    autocorrelations stop being significant, then balances bias against variance
    for the mean. For a table, the columns' lengths are averaged. Never below 1 or
    above the smaller of 3 * sqrt(n) and n / 3, rounded up.
    """
    x = np.asarray(results, dtype=float)
    if x.ndim == 2:
        return float(np.mean([optimal_block(column) for column in x.T]))
    if x.ndim != 1 or x.size < 11:
        raise ValueError("need at least 11 results to choose a block length")
    if not np.isfinite(x).all():
        raise ValueError("results contain a value that is not a number")
    n = x.size
    eps = x - x.mean()
    if float(eps @ eps) <= 1e-300:
        return 1.0
    cap = math.ceil(min(3 * math.sqrt(n), n / 3))
    k_n = max(5, int(math.log10(n)))
    m_max = math.ceil(math.sqrt(n)) + k_n
    bound = 2 * math.sqrt(math.log10(n) / n)
    autocov = np.zeros(m_max + 1)
    corr = np.zeros(m_max + 1)
    m_hat = None
    for lag in range(m_max + 1):
        cross = float(eps[lag:] @ eps[:n - lag])
        autocov[lag] = cross / n
        left, right = eps[lag + 1:], eps[:-(lag + 1)]
        corr[lag] = abs(cross) / math.sqrt(float(left @ left) * float(right @ right))
        # First run of k_n insignificant autocorrelations in a row.
        if m_hat is None and lag >= k_n and np.all(corr[lag - k_n:lag] < bound):
            m_hat = lag - k_n
    big_m = min(2 * max(m_hat, 1), m_max) if m_hat is not None else m_max
    k = np.arange(1, big_m + 1)
    weights = _flat_top(k / big_m)
    big_g = float(2 * np.sum(weights * k * autocov[1:big_m + 1]))
    g = float(autocov[0] + 2 * np.sum(weights * autocov[1:big_m + 1]))
    if g <= 0 or big_g == 0:
        return 1.0
    # Corrected constant for the stationary bootstrap: D = 2 * g(0)^2.
    block = (2 * big_g ** 2 / (2 * g ** 2)) ** (1 / 3) * n ** (1 / 3)
    return float(min(max(block, 1.0), cap))


def resolve_block(results, block: Block) -> Optional[float]:
    """Turn the ``block`` argument into a number: None keeps the default, "auto" estimates it."""
    if isinstance(block, str):
        if block.lower() != "auto":
            raise ValueError('block must be a number of 1 or more, or "auto"')
        return optimal_block(results)
    return block


def stationary_indices(n: int, samples: int, rng: np.random.Generator,
                       block: Optional[float] = None,
                       length: Optional[int] = None) -> Iterator[np.ndarray]:
    """Yield batches of row indices, each shaped (batch, length), ``samples`` rows in all.

    At every step the next index follows on from the last one, except with
    probability 1/block, when it jumps to a random place. The end of the
    series wraps around to the start.
    """
    block = default_block(n) if block is None else float(block)
    if not block >= 1:
        raise ValueError("block must be 1 or more")
    length = n if length is None else length
    batch = max(1, _CELLS_PER_BATCH // length)
    done = 0
    while done < samples:
        rows = min(batch, samples - done)
        jump = rng.random((rows, length)) < 1 / block
        jump[:, 0] = True
        starts = rng.integers(0, n, (rows, length))
        steps = np.arange(length)
        # Position of the most recent jump, for every cell.
        last = np.maximum.accumulate(np.where(jump, steps, 0), axis=1)
        yield (np.take_along_axis(starts, last, axis=1) + steps - last) % n
        done += rows
