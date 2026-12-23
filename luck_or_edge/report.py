"""Turns the tests into a verdict in plain English."""

from dataclasses import asdict, dataclass, field
from typing import List, Optional, Sequence

import numpy as np

from .resample import Outlook, max_drawdown, mean_test, outlook
from .sharpe import deflated_sharpe, moments, trades_needed
from .versions import backtest_overfitting, reality_check, sharpes, walk_forward

NO_EDGE = "No edge"
LUCK = "Could easily be luck"
HOLDS = "Holds up so far"

PASS, WARN, FAIL = "pass", "warn", "fail"


@dataclass(frozen=True)
class Check:
    status: str
    name: str
    detail: str


@dataclass
class Report:
    title: str
    verdict: str
    summary: str
    checks: List[Check]
    numbers: dict
    results: np.ndarray = field(repr=False, default=None)
    outlook: Optional[Outlook] = field(repr=False, default=None)

    def to_dict(self) -> dict:
        return {"title": self.title, "verdict": self.verdict, "summary": self.summary,
                "checks": [asdict(c) for c in self.checks], "numbers": self.numbers}

    def to_text(self) -> str:
        lines = [self.title, "", f"VERDICT: {self.verdict}", self.summary, ""]
        lines += [f"[{c.status.upper():4}] {c.name}\n       {c.detail}" for c in self.checks]
        lines.append("")
        width = max(len(name) for name in self.numbers)
        lines += [f"{name:<{width}}  {show(value)}" for name, value in self.numbers.items()]
        return "\n".join(lines)


def show(value) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, str):
        return value
    if isinstance(value, (int, np.integer)):
        return f"{value:,}"
    return f"{value:,.2f}"


def percent(value: float) -> str:
    """Whole percent. Never 0% or 100%, because these come from estimates."""
    if value < 0.01:
        return "under 1%"
    if value > 0.99:
        return "over 99%"
    return f"{value:.0%}"


def fine_percent(value: float) -> str:
    """One decimal, for values that are compared with a limit."""
    if value < 0.001:
        return "under 0.1%"
    if value > 0.999:
        return "over 99.9%"
    return f"{value:.1%}"


def _verdict(mean, checks):
    if mean <= 0:
        return NO_EDGE, "On average these trades lose money. There is nothing to protect from luck."
    if any(c.status == FAIL for c in checks):
        return LUCK, "These results are not strong enough to rule out chance."
    if any(c.status == WARN for c in checks):
        return HOLDS, ("Chance alone is an unlikely explanation, but read the warnings. "
                       "Only new trades can confirm it.")
    return HOLDS, "Chance alone is an unlikely explanation. Only new trades can confirm it."


def check_trades(results: Sequence[float], tried: int, *, title: str = "Backtest check",
                 samples: int = 5000, block: Optional[float] = None,
                 seed: Optional[int] = 0) -> Report:
    """Check one list of trade results, oldest first.

    ``tried`` is how many versions of the strategy were tested before settling on
    this one: every setting, filter, market and timeframe that was looked at.
    """
    x = np.asarray(results, dtype=float)
    if x.ndim != 1 or x.size < 20:
        raise ValueError(f"need at least 20 trades, got {x.size}")
    m = moments(x)
    test = mean_test(x, samples=samples, block=block, seed=seed)
    future = outlook(x, samples=samples, block=block, seed=seed)
    confidence = deflated_sharpe(m, tried)
    needed = trades_needed(m, tried)
    gains, losses = x[x > 0].sum(), -x[x < 0].sum()
    checks = []

    if test.mean <= 0:
        checks.append(Check(FAIL, "Makes money", f"The average trade is {show(test.mean)}."))
    else:
        checks.append(Check(PASS, "Makes money", f"The average trade is {show(test.mean)}."))
        chance = fine_percent(test.p_value)
        checks.append(Check(
            PASS if test.p_value < 0.05 else FAIL, "Better than chance, if this was your only try",
            f"With no edge at all, results this good would turn up {chance} of the time. The limit is 5%."))
        versions = "1 version" if tried == 1 else f"{tried:,} versions"
        advice = "" if confidence >= 0.95 else f" At this quality you would need about {needed:,} trades; you have {m.n:,}."
        checks.append(Check(
            PASS if confidence >= 0.95 else FAIL, f"Still good after trying {versions}",
            f"Confidence after correcting for luck: {fine_percent(confidence)}. The bar is 95%.{advice}"))

        top = max(1, round(0.05 * m.n))
        rest = float(np.sort(x)[:-top].sum())
        checks.append(Check(
            PASS if rest > 0 else WARN, "Not carried by a few trades",
            f"Without the best {top} trade{'s' if top > 1 else ''}, the total goes from {show(float(x.sum()))} to {show(rest)}."))
        first, second = (float(part.mean()) for part in np.array_split(x, 2))
        checks.append(Check(
            PASS if min(first, second) > 0 else WARN, "Works in both halves",
            f"Average trade: {show(first)} in the first half, {show(second)} in the second."))

    numbers = {
        "Trades": m.n,
        "Versions tried": int(tried),
        "Total": float(x.sum()),
        "Average trade": test.mean,
        "Average trade, 95% range": f"{show(test.low)} to {show(test.high)}",
        "Win rate": f"{np.mean(x > 0):.1%}",
        "Profit factor": float(gains / losses) if losses > 0 else "no losses",
        "Sharpe ratio per trade": m.sharpe,
        "Worst drawdown so far": float(max_drawdown(x)),
        "Drawdown to plan for (1 in 20)": future.drawdown(0.95),
        f"Chance of losing over the next {m.n:,} trades, if the backtest is right": percent(future.chance_of_loss),
        "Extra cost per trade that erases the edge": test.mean if test.mean > 0 else None,
    }
    verdict, summary = _verdict(test.mean, checks)
    return Report(title, verdict, summary, checks, numbers, x, future)


def check_versions(names: Sequence[str], table, *, title: str = "Version check",
                   samples: int = 5000, block: Optional[float] = None, blocks: int = 16,
                   steps: int = 5, seed: Optional[int] = 0) -> Report:
    """Check the best of several versions, given the results of all of them."""
    x = np.asarray(table, dtype=float)
    scores = sharpes(x)
    best = int(scores.argmax())
    mean = float(x[:, best].mean())
    chance = reality_check(x, samples=samples, block=block, seed=seed)
    overfit = backtest_overfitting(x, blocks=blocks)
    forward = walk_forward(x, steps=steps)
    count = x.shape[1]
    checks = [Check(PASS if mean > 0 else FAIL, "The best version makes money",
                    f"{names[best]} averages {show(mean)} per period.")]
    if mean > 0:
        checks.append(Check(
            PASS if chance < 0.05 else FAIL, f"Better than the best of {count:,} lucky versions",
            f"With no edge in any version, the best would look this good {fine_percent(chance)} of the time. The limit is 5%."))
        p = overfit.probability
        checks.append(Check(
            PASS if p < 0.2 else WARN if p < 0.5 else FAIL, "Picking the winner works",
            f"The version that wins on half of the data lands in the bottom half on the rest {percent(p)} of the time. "
            "Under 20% is good, 50% is a coin flip."))
        kept = forward.kept
        share = "" if kept is None or kept <= 0 else f", {percent(kept)} of what the backtest showed"
        checks.append(Check(
            PASS if forward.actual_mean > 0 else WARN, "Survives walk-forward",
            f"Picking on past data only, then trading the next stretch, averages {show(forward.actual_mean)} per period{share}."))
    numbers = {
        "Periods": x.shape[0],
        "Versions": count,
        "Best version": str(names[best]),
        "Its average per period": mean,
        "Its Sharpe ratio per period": float(scores[best]),
        "Reality Check p-value": f"{chance:.4f}",
        "Probability of backtest overfitting": percent(overfit.probability),
        "Winner loses money on unseen half": percent(overfit.chance_of_loss),
        "Walk-forward average per period": forward.actual_mean,
        "Walk-forward picks": ", ".join(str(names[i]) for i in forward.picks),
    }
    verdict, summary = _verdict(mean, checks)
    return Report(title, verdict, summary, checks, numbers)
