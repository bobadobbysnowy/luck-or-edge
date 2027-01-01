"""Tests for many strategies at once: is any of them better than luck, which ones,
and how much of a Sharpe ratio is left after counting every try.

Input for the first two is the same table as ``compare``: one column per version,
one row per period, all covering the same periods.

References
    Hansen (2005), A Test for Superior Predictive Ability.
    Romano and Wolf (2005), Stepwise Multiple Testing as Formalized Data Snooping.
    Romano and Wolf (2016), Efficient Computation of Adjusted p-Values for
        Resampling-Based Stepdown Multiple Testing.
    Holm (1979), A Simple Sequentially Rejective Multiple Test Procedure.
    Benjamini and Yekutieli (2001), The Control of the False Discovery Rate in
        Multiple Testing under Dependency.
    Harvey and Liu (2015), Backtesting.
    Harvey, Liu and Zhu (2016), ... and the Cross-Section of Expected Returns.
"""

import math
from dataclasses import dataclass
from statistics import NormalDist
from typing import List, NamedTuple, Optional, Sequence

import numpy as np

from .bootstrap import Block, resolve_block, stationary_indices

_NORMAL = NormalDist()
_CELLS_PER_BATCH = 2_000_000


def _table(table) -> np.ndarray:
    x = np.asarray(table, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or x.shape[0] < 10:
        raise ValueError("need a table with at least 10 rows, one column per version")
    if not np.isfinite(x).all():
        raise ValueError("the table contains a value that is not a number")
    return x


def resampled_moments(table, *, samples: int, block: Block = None, seed: Optional[int] = None):
    """Averages and variances of every version in each stationary-bootstrap redraw.

    Rows are redrawn together, so versions that move together stay together.
    Returns two arrays shaped (samples, versions).
    """
    x = _table(table)
    n = x.shape[0]
    block = resolve_block(x, block)
    rng = np.random.default_rng(seed)
    squares = x ** 2
    means, variances = [], []
    for index in stationary_indices(n, samples, rng, block):
        for part in np.array_split(index, max(1, index.size // _CELLS_PER_BATCH)):
            rows = part.shape[0]
            flat = (part + n * np.arange(rows)[:, None]).ravel()
            counts = np.bincount(flat, minlength=rows * n).reshape(rows, n).astype(float)
            total = counts @ x
            means.append(total / n)
            variances.append((counts @ squares - total ** 2 / n) / (n - 1))
    return np.concatenate(means), np.concatenate(variances)


@dataclass(frozen=True)
class SuperiorAbility:
    """Hansen's test that no version has a positive average (or beats the benchmark)."""

    lower: float        # p-value with every version treated as harmless as possible
    consistent: float   # Hansen's recommended p-value
    upper: float        # p-value with every version treated as a true zero: a Reality Check
    statistic: float    # largest t-statistic, or 0 if none is positive
    best: int


def spa_test(table, *, benchmark: Optional[Sequence[float]] = None, samples: int = 5000,
             block: Block = None, seed: Optional[int] = None) -> SuperiorAbility:
    """Superior Predictive Ability test of Hansen (2005), on t-statistics.

    The null is that no version has a positive average (or, with ``benchmark``,
    that none beats it). Unlike the Reality Check, versions that are clearly worse
    than zero are moved out of the way before the test, so adding bad versions to a
    search does not hide a good one.

    As in ``reality_check``, the spread is measured again in every redraw. With the
    same seed, the upper p-value is the Reality Check p-value.
    """
    x = _table(table)
    if benchmark is not None:
        base = np.asarray(benchmark, dtype=float)
        if base.shape != (x.shape[0],):
            raise ValueError("the benchmark needs one value per row")
        x = x - base[:, None]
    boot_mean, boot_var = resampled_moments(x, samples=samples, block=block, seed=seed)
    return _spa(x, boot_mean, boot_var)


def _spa(x, boot_mean, boot_var) -> SuperiorAbility:
    n, samples = x.shape[0], boot_mean.shape[0]
    mean, sd = x.mean(axis=0), x.std(axis=0, ddof=1)
    flat = sd <= 1e-12 * (np.abs(mean) + sd + 1e-300)
    if flat.all():
        raise ValueError("every version is constant, so there is nothing to test")
    t = np.where(flat, -np.inf, mean / np.where(flat, 1.0, sd))
    usable = (boot_var > 1e-12 * (mean ** 2 + boot_var)) & ~flat
    scale = np.sqrt(np.where(usable, boot_var, 1.0))
    statistic = max(0.0, float(t.max()))
    # A version is clearly bad when its average is further below zero than this:
    # sqrt(2 log log n) standard errors, the standard error taken from the redraws.
    threshold = -boot_mean.std(axis=0) * math.sqrt(2 * math.log(math.log(n)))
    # Where the redraws are centered. Centering at a version's own average treats it
    # as a true zero; centering at 0 leaves a negative version below zero, out of the way.
    centers = {"lower": np.maximum(mean, 0.0),
               "consistent": np.where(mean >= threshold, mean, 0.0),
               "upper": mean}
    p = {}
    for name, center in centers.items():
        z = np.where(usable, (boot_mean - center) / scale, -np.inf)
        top = np.maximum(z.max(axis=1), 0.0)
        p[name] = float((1 + np.sum(top >= statistic)) / (samples + 1))
    return SuperiorAbility(p["lower"], p["consistent"], p["upper"],
                           statistic * math.sqrt(n), int(t.argmax()))


@dataclass(frozen=True)
class Stepdown:
    """Which versions beat luck, with the chance of any false claim held to ``alpha``."""

    p_values: np.ndarray   # adjusted p-value of each version, in column order
    t_stats: np.ndarray
    alpha: float

    @property
    def real(self) -> List[int]:
        """Columns whose adjusted p-value is at or below alpha, best first."""
        keep = np.flatnonzero(self.p_values <= self.alpha)
        return [int(i) for i in keep[np.argsort(-self.t_stats[keep])]]


def romano_wolf(table, *, alpha: float = 0.05, samples: int = 5000, block: Block = None,
                seed: Optional[int] = None) -> Stepdown:
    """Romano and Wolf (2005) stepdown test on t-statistics, with adjusted p-values.

    Each version's null is that its true average is zero or less. The chance of
    calling even one no-edge version real is held to ``alpha``, however the versions
    are related. The first step is the same as the Reality Check; later steps drop
    the versions already found, which lets weaker real ones through.
    The spread is measured again inside every redraw, as in ``reality_check``.
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    x = _table(table)
    boot_mean, boot_var = resampled_moments(x, samples=samples, block=block, seed=seed)
    return _stepdown(x, boot_mean, boot_var, alpha)


def _stepdown(x, boot_mean, boot_var, alpha) -> Stepdown:
    n, samples = x.shape[0], boot_mean.shape[0]
    mean, sd = x.mean(axis=0), x.std(axis=0, ddof=1)
    flat = sd <= 1e-12 * (np.abs(mean) + sd + 1e-300)
    t = np.where(flat, -np.inf, mean / np.where(flat, 1.0, sd))
    usable = boot_var > 1e-12 * (mean ** 2 + boot_var)
    null = np.where(usable, (boot_mean - mean) / np.sqrt(np.where(usable, boot_var, 1.0)), -np.inf)
    null[:, flat] = -np.inf
    order = np.argsort(-t, kind="stable")
    # Largest null statistic among the versions at each step and below it.
    tail = np.maximum.accumulate(null[:, order][:, ::-1], axis=1)[:, ::-1]
    raw = (1 + np.sum(tail >= t[order], axis=0)) / (samples + 1)
    adjusted = np.maximum.accumulate(raw)
    p_values = np.empty_like(adjusted)
    p_values[order] = adjusted
    p_values[flat] = 1.0
    return Stepdown(p_values, t * math.sqrt(n), alpha)


def spa_and_stepdown(table, *, alpha: float = 0.05, samples: int = 5000, block: Block = None,
                     seed: Optional[int] = None):
    """``spa_test`` and ``romano_wolf`` from one set of redraws, which halves the work.

    With the same seed the results are those of the two functions called alone.
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    x = _table(table)
    boot_mean, boot_var = resampled_moments(x, samples=samples, block=block, seed=seed)
    return _spa(x, boot_mean, boot_var), _stepdown(x, boot_mean, boot_var, alpha)


def adjust_p_values(p_values, method: str = "holm") -> np.ndarray:
    """Adjusted p-values for many tests: "bonferroni", "sidak", "holm", "bh" or "bhy".

    Bonferroni and Holm hold the chance of any false claim to the chosen level.
    Sidak does the same when the tests are independent.
    BH (Benjamini and Hochberg) and BHY (Benjamini and Yekutieli) hold the expected
    share of false claims among the claims made; BHY stays valid when the tests are
    related in any way, which is why Harvey, Liu and Zhu use it for strategies.
    """
    p = np.asarray(p_values, dtype=float)
    if p.ndim != 1 or p.size == 0 or np.any((p < 0) | (p > 1)) or not np.isfinite(p).all():
        raise ValueError("p-values must be a list of numbers from 0 to 1")
    m = p.size
    order = np.argsort(p, kind="stable")
    ranked = p[order]
    rank = np.arange(1, m + 1)
    if method == "bonferroni":
        adjusted = ranked * m
    elif method == "sidak":
        adjusted = -np.expm1(m * np.log1p(-np.minimum(ranked, 1 - 1e-16)))
        adjusted[ranked >= 1] = 1.0
    elif method == "holm":
        adjusted = np.maximum.accumulate(ranked * (m - rank + 1))
    elif method in ("bh", "bhy"):
        scale = m * (np.sum(1.0 / rank) if method == "bhy" else 1.0)
        adjusted = np.minimum.accumulate((ranked * scale / rank)[::-1])[::-1]
    else:
        raise ValueError('method must be "bonferroni", "sidak", "holm", "bh" or "bhy"')
    out = np.empty(m)
    out[order] = np.minimum(adjusted, 1.0)
    return out


class Haircut(NamedTuple):
    sharpe: float        # observed, per row
    adjusted: float      # after the multiple-testing correction, per row
    p_value: float       # two-sided, one test
    adjusted_p: float

    @property
    def haircut(self) -> float:
        """Share of the Sharpe ratio taken off by the correction."""
        return 1 - self.adjusted / self.sharpe if self.sharpe else 0.0


def _two_sided(t: np.ndarray) -> np.ndarray:
    return np.array([math.erfc(abs(v) / math.sqrt(2)) for v in np.atleast_1d(t)])


def _back_to_sharpe(p: np.ndarray, t: np.ndarray, n: int) -> np.ndarray:
    """Sharpe ratio whose two-sided p-value is ``p``, with the sign of ``t``.

    A p-value too small to hold in a float means no measurable haircut, so the
    original t-statistic is kept.
    """
    out = []
    for v, original in zip(p, t):
        if v >= 1:
            size = 0.0
        elif v <= 0:
            size = abs(original)
        else:
            size = -_NORMAL.inv_cdf(v / 2)
        out.append(math.copysign(size, original))
    return np.array(out) / math.sqrt(n)


def haircut_sharpe(sharpe: float, n: int, tests: int, method: str = "bonferroni") -> Haircut:
    """Sharpe ratio after correcting for ``tests`` tries (Harvey and Liu, 2015).

    Only the winner is known here, so the correction is Bonferroni, or Sidak, which
    assumes the tries were independent. ``sharpe`` and ``n`` can be per period, or
    annual with ``n`` in years: the t-statistic is sharpe * sqrt(n) either way. The
    p-values are two-sided, as in the paper.
    """
    if n < 2 or int(tests) != tests or tests < 1:
        raise ValueError("n must be 2 or more and tests a whole number of 1 or more")
    if method not in ("bonferroni", "sidak"):
        raise ValueError('with only the winner known, method must be "bonferroni" or "sidak"')
    t = sharpe * math.sqrt(n)
    p = float(_two_sided(np.array([t]))[0])
    if tests == 1:
        return Haircut(sharpe, sharpe, p, p)
    if method == "bonferroni":
        adjusted_p = min(1.0, p * tests)
    else:
        adjusted_p = 1.0 if p >= 1 else float(-math.expm1(tests * math.log1p(-p)))
    adjusted = float(_back_to_sharpe(np.array([adjusted_p]), np.array([t]), n)[0])
    return Haircut(sharpe, adjusted, p, adjusted_p)


def haircut_sharpes(sharpes, n: int, method: str = "bhy") -> List[Haircut]:
    """Haircut Sharpe ratios for every version tried, when all of them are known.

    ``method`` is any of those in ``adjust_p_values``. BHY is the default, as in
    Harvey, Liu and Zhu: it allows for versions that are related.
    """
    if n < 2:
        raise ValueError("n must be 2 or more")
    s = np.asarray(sharpes, dtype=float)
    t = s * math.sqrt(n)
    p = _two_sided(t)
    adjusted_p = adjust_p_values(p, method)
    adjusted = _back_to_sharpe(adjusted_p, t, n)
    return [Haircut(float(a), float(b), float(c), float(d)) for a, b, c, d in zip(s, adjusted, p, adjusted_p)]
