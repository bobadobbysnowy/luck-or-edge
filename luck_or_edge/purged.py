"""Combinatorial purged cross-validation (Lopez de Prado, 2018, chapters 7 and 12).

The rows are cut into ``groups`` pieces in time order. Every way of holding out
``test_groups`` of them is one split: the best version is picked on the rest and
traded on the held-out pieces. Training rows next to a held-out piece are removed
first, so that results which overlap in time cannot leak from the test rows into
the pick. The held-out results are then joined into complete backtest paths, each
covering every row once, out of sample.

With groups N and test_groups k there are C(N, k) splits and C(N-1, k-1) paths.
"""

from dataclasses import dataclass
from itertools import combinations
from math import comb
from typing import Iterator, List, Tuple

import numpy as np

from .versions import sharpes


def group_edges(rows: int, groups: int) -> np.ndarray:
    """Start of each group and the end of the last one, as near equal in size as possible."""
    return np.linspace(0, rows, groups + 1).astype(int)


def purged_splits(rows: int, *, groups: int = 6, test_groups: int = 2, horizon: int = 0,
                  embargo: int = 0) -> Iterator[Tuple[np.ndarray, Tuple[int, ...]]]:
    """Yield (training rows, held-out groups) for every split, in a fixed order.

    ``horizon`` is how many rows one result depends on after its own row, for
    example the holding period of a trade. Training rows within ``horizon`` rows of
    a held-out row, on either side, are purged, because their results overlap.
    ``embargo`` removes that many more training rows after each held-out piece, for
    effects that last longer than the overlap itself.
    """
    if not 1 <= test_groups < groups:
        raise ValueError("test_groups must be at least 1 and less than groups")
    if horizon < 0 or embargo < 0:
        raise ValueError("horizon and embargo must be 0 or more")
    edges = group_edges(rows, groups)
    if np.diff(edges).min() < 2:
        raise ValueError(f"need at least {2 * groups} rows for {groups} groups")
    for held in combinations(range(groups), test_groups):
        train = np.ones(rows, dtype=bool)
        for g in held:
            start, end = edges[g], edges[g + 1]
            train[max(0, start - horizon):min(rows, end + horizon + embargo)] = False
        yield np.flatnonzero(train), held


@dataclass(frozen=True)
class PurgedPaths:
    paths: np.ndarray          # out-of-sample results, one row per path, one column per period
    path_sharpes: np.ndarray   # Sharpe ratio per period of each path
    picks: List[int]           # version picked in each split
    fewest_training_rows: int

    @property
    def median_sharpe(self) -> float:
        return float(np.median(self.path_sharpes))

    @property
    def losing_paths(self) -> float:
        """Share of the paths that lose money."""
        return float(np.mean(self.paths.sum(axis=1) <= 0))


def purged_cv(table, *, groups: int = 6, test_groups: int = 2, horizon: int = 0,
              embargo: int = 0) -> PurgedPaths:
    """Out-of-sample backtest paths for "pick the version with the best Sharpe ratio".

    ``table`` has one column per version and one row per period. The spread of the
    path Sharpe ratios shows how much the result of the whole search depends on which
    stretch of data happened to be used for picking.
    """
    x = np.asarray(table, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("need a table of numbers, one column per version")
    rows = x.shape[0]
    edges = group_edges(rows, groups)
    count = comb(groups - 1, test_groups - 1)
    paths = np.zeros((count, rows))
    used = np.zeros(groups, dtype=int)  # how many paths each group has filled so far
    picks, fewest = [], rows
    for train, held in purged_splits(rows, groups=groups, test_groups=test_groups,
                                     horizon=horizon, embargo=embargo):
        if train.size < 2:
            raise ValueError("purge and embargo leave too few training rows; use smaller values")
        fewest = min(fewest, int(train.size))
        best = int(sharpes(x[train]).argmax())
        picks.append(best)
        for g in held:
            start, end = edges[g], edges[g + 1]
            paths[used[g], start:end] = x[start:end, best]
            used[g] += 1
    return PurgedPaths(paths, sharpes(paths.T), picks, fewest)
