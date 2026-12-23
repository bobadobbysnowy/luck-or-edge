"""Stationary bootstrap (Politis and Romano, 1994).

Resamples a series in blocks of random length, so streaks in the original
results survive in the resampled ones.
"""

from typing import Iterator, Optional

import numpy as np

_CELLS_PER_BATCH = 2_000_000


def default_block(n: int) -> float:
    """Average block length used when none is given: the cube root of n."""
    return max(1.0, round(n ** (1 / 3)))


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
