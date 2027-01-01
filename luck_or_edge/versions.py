"""Tests for when you still have the results of every version you tried.

Input is a table with one column per version and one row per period (usually a
day). Every version must cover the same periods.

References
    White (2000), A Reality Check for Data Snooping.
    Bailey, Borwein, Lopez de Prado and Zhu (2017), The Probability of Backtest Overfitting.
"""

from dataclasses import dataclass
from itertools import combinations
from typing import List, Optional

import numpy as np

from .bootstrap import Block, resolve_block, stationary_indices


def _table(table, versions: int = 2) -> np.ndarray:
    x = np.asarray(table, dtype=float)
    if x.ndim != 2 or x.shape[1] < versions:
        raise ValueError(f"need a table with at least {versions} version(s), one per column")
    if not np.isfinite(x).all():
        raise ValueError("the table contains a value that is not a number")
    return x


def sharpes(table) -> np.ndarray:
    """Sharpe ratio of each column. A column that never changes scores 0."""
    x = np.asarray(table, dtype=float)
    return _score(x.sum(axis=0), (x ** 2).sum(axis=0), x.shape[0])


def _score(total, squares, n):
    mean = total / n
    variance = (squares - n * mean ** 2) / (n - 1)
    flat = variance <= 1e-12 * squares / n
    return np.where(flat, 0.0, mean / np.sqrt(np.where(flat, 1.0, variance)))


def reality_check(table, *, samples: int = 5000, block: Block = None,
                  seed: Optional[int] = None) -> float:
    """Chance that the best version looks this good if none of them has an edge.

    White's Reality Check on t-statistics. The spread is measured again in every
    resample. That matters for strategies with rare big losses: a version that
    happened to dodge them shows a spread that is too small and a score that is too good.
    Rows are resampled together, so versions that behave alike are handled correctly.
    """
    x = _table(table, 1)
    block = resolve_block(x, block)
    n = x.shape[0]
    means, squares = x.mean(axis=0), x ** 2
    best = sharpes(x).max()
    rng = np.random.default_rng(seed)
    beaten = 0
    for index in stationary_indices(n, samples, rng, block):
        for row in index:
            counts = np.bincount(row, minlength=n).astype(float)
            total = counts @ x
            # Same spread as the resample, average moved so that zero edge is the truth.
            variance = (counts @ squares - total ** 2 / n) / (n - 1)
            usable = variance > 1e-12 * (means ** 2 + variance)
            shifted = total[usable] / n - means[usable]
            beaten += usable.any() and (shifted / np.sqrt(variance[usable])).max() >= best
    return (1 + int(beaten)) / (samples + 1)


@dataclass(frozen=True)
class Overfitting:
    probability: float      # PBO: how often the in-sample winner lands in the bottom half later
    chance_of_loss: float   # how often the in-sample winner loses money later
    in_sample: np.ndarray   # Sharpe of the winner where it was picked, one per split
    out_of_sample: np.ndarray  # Sharpe of the same version on the other half
    dropped_rows: int


def backtest_overfitting(table, *, blocks: int = 16) -> Overfitting:
    """Probability of backtest overfitting, by combinatorially symmetric cross-validation.

    Cuts the rows into ``blocks`` equal pieces. For every way of choosing half of
    them, picks the best version on that half and ranks it on the other half.
    """
    x = _table(table)
    if blocks < 2 or blocks % 2 or blocks > 20:
        raise ValueError("blocks must be an even number from 2 to 20")
    size = x.shape[0] // blocks
    if size < 2:
        raise ValueError(f"need at least {2 * blocks} rows for {blocks} blocks")
    dropped = x.shape[0] - size * blocks
    x = x[dropped:]  # leftover rows are taken off the start, the oldest data
    pieces = x.reshape(blocks, size, -1)
    total, squares = pieces.sum(axis=1), (pieces ** 2).sum(axis=1)

    picks = np.array(list(combinations(range(blocks), blocks // 2)))
    chosen = np.zeros((len(picks), blocks))
    np.put_along_axis(chosen, picks, 1.0, axis=1)
    half = size * blocks // 2
    versions = x.shape[1]
    inside, outside, ranks = [], [], []
    for part in np.array_split(chosen, max(1, len(chosen) * versions // 2_000_000)):
        seen = _score(part @ total, part @ squares, half)
        unseen = _score((1 - part) @ total, (1 - part) @ squares, half)
        best = seen.argmax(axis=1)[:, None]
        later = np.take_along_axis(unseen, best, axis=1)
        # Ties share the average rank, so identical versions do not count as overfit.
        below, equal = (unseen < later).sum(axis=1), (unseen == later).sum(axis=1)
        ranks.append(below + (equal + 1) / 2)
        inside.append(np.take_along_axis(seen, best, axis=1)[:, 0])
        outside.append(later[:, 0])
    relative = np.concatenate(ranks) / (versions + 1)
    out = np.concatenate(outside)
    # relative <= 1/2 is the same as logit <= 0 in the paper.
    return Overfitting(float(np.mean(relative <= 0.5)), float(np.mean(out < 0)),
                       np.concatenate(inside), out, dropped)


@dataclass(frozen=True)
class WalkForward:
    results: np.ndarray   # what you would have made, period by period
    picks: List[int]      # version chosen in each step
    picked_mean: float    # average per period of the picks, where they were picked
    actual_mean: float    # average per period of the picks afterwards

    @property
    def kept(self) -> Optional[float]:
        """Share of the backtest average that was left afterwards."""
        return self.actual_mean / self.picked_mean if self.picked_mean > 0 else None


def walk_forward(table, *, steps: int = 5, rolling: bool = False) -> WalkForward:
    """Repeatedly pick the best version on past rows only, then trade it on the next ones.

    The rows are cut into steps + 1 pieces. With ``rolling`` only the latest piece
    is used for picking; otherwise all past rows are.
    """
    x = _table(table)
    if steps < 1:
        raise ValueError("steps must be 1 or more")
    edges = np.linspace(0, x.shape[0], steps + 2).astype(int)
    if np.diff(edges).min() < 2:
        raise ValueError(f"need at least {2 * (steps + 1)} rows for {steps} steps")
    results, picks, before = [], [], []
    for step in range(1, steps + 1):
        past = x[edges[step - 1] if rolling else 0:edges[step]]
        best = int(sharpes(past).argmax())
        picks.append(best)
        before.append(past[:, best].mean())
        results.append(x[edges[step]:edges[step + 1], best])
    joined = np.concatenate(results)
    weights = [len(r) for r in results]
    return WalkForward(joined, picks, float(np.average(before, weights=weights)), float(joined.mean()))
