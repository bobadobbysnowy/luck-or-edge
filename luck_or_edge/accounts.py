"""Position size, break-even win rate and odds of passing an account with drawdown rules."""

import math
import random
import statistics
from dataclasses import dataclass
from typing import List, Optional, Sequence

# Dollars per 1.00 point of price movement, per contract.
POINT_VALUES = {
    "NQ": 20.0, "MNQ": 2.0,
    "ES": 50.0, "MES": 5.0,
    "YM": 5.0, "MYM": 0.5,
    "RTY": 50.0, "M2K": 5.0,
    "GC": 100.0, "MGC": 10.0,
    "CL": 1000.0, "MCL": 100.0,
}

DRAWDOWN_MODES = ("static", "eod", "trade")


def _positive(name: str, value: float) -> None:
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a number greater than 0")


def _not_negative(name: str, value: float) -> None:
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be 0 or more")


def position_size(risk: float, stop: float, point_value: float, cost: float = 0.0) -> int:
    """Most contracts whose full loss (stop plus costs) stays within ``risk`` dollars."""
    _positive("risk", risk)
    _positive("stop", stop)
    _positive("point_value", point_value)
    _not_negative("cost", cost)
    # The tiny allowance keeps 0.1 + 0.2 style rounding from dropping a contract.
    return math.floor(risk / (stop * point_value + cost) + 1e-9)


def trade_outcomes(stop: float, target: float, point_value: float,
                   contracts: int = 1, cost: float = 0.0):
    """Return ``(win, loss)`` in dollars after costs. ``loss`` is negative."""
    _positive("stop", stop)
    _positive("target", target)
    _positive("point_value", point_value)
    _positive("contracts", contracts)
    _not_negative("cost", cost)
    win = contracts * (target * point_value - cost)
    loss = -contracts * (stop * point_value + cost)
    return win, loss


def breakeven_win_rate(stop: float, target: float, point_value: float,
                       cost: float = 0.0) -> float:
    """Win rate (0 to 1) at which average profit is zero. Over 1 means impossible."""
    win, loss = trade_outcomes(stop, target, point_value, 1, cost)
    return -loss / (win - loss)


def expectancy(win_rate: float, win: float, loss: float) -> float:
    """Average dollars per trade."""
    if not 0 <= win_rate <= 1:
        raise ValueError("win_rate must be between 0 and 1")
    return win_rate * win + (1 - win_rate) * loss


@dataclass(frozen=True)
class AccountRules:
    """Rules of an evaluation account, in dollars.

    drawdown:
        "static" - the loss floor never moves.
        "eod"    - the floor follows the highest end-of-day balance.
        "trade"  - the floor follows the highest balance after any closed trade.
    lock_at:
        Profit level at which a trailing floor stops rising. 0 means it stops
        at the starting balance. None means it never stops.
    daily_loss_fails:
        False: reaching the daily limit ends the day. True: it ends the account.
    """

    profit_target: float
    max_loss: float
    drawdown: str = "eod"
    lock_at: Optional[float] = 0.0
    daily_loss: Optional[float] = None
    daily_loss_fails: bool = False
    min_days: int = 0

    def __post_init__(self):
        _positive("profit_target", self.profit_target)
        _positive("max_loss", self.max_loss)
        if self.drawdown not in DRAWDOWN_MODES:
            raise ValueError(f"drawdown must be one of {', '.join(DRAWDOWN_MODES)}")
        if self.daily_loss is not None:
            _positive("daily_loss", self.daily_loss)
        _not_negative("min_days", self.min_days)


@dataclass(frozen=True)
class SimulationResult:
    runs: int
    passed: int
    failed: int
    unfinished: int
    median_days_to_pass: Optional[float]
    median_days_to_fail: Optional[float]

    @property
    def pass_rate(self) -> float:
        return self.passed / self.runs

    @property
    def fail_rate(self) -> float:
        return self.failed / self.runs

    @property
    def margin(self) -> float:
        """Approximate 95% sampling error of the pass rate (Wilson half-width)."""
        n, p, z = self.runs, self.pass_rate, 1.96
        return z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)


def _run_account(rules: AccountRules, draw, trades_per_day: int, max_days: int):
    balance = 0.0  # profit relative to the starting balance
    floor = -rules.max_loss

    def trail(current: float) -> float:
        raised = current - rules.max_loss
        if rules.lock_at is not None:
            raised = min(raised, rules.lock_at)
        return max(floor, raised)

    for day in range(1, max_days + 1):
        day_start = balance
        for _ in range(trades_per_day):
            balance += draw()
            if balance <= floor:
                return "failed", day
            if rules.daily_loss is not None and balance - day_start <= -rules.daily_loss:
                if rules.daily_loss_fails:
                    return "failed", day
                break
            if balance >= rules.profit_target and day >= rules.min_days:
                return "passed", day
            if rules.drawdown == "trade":
                floor = trail(balance)
        if rules.drawdown == "eod":
            floor = trail(balance)
    return "unfinished", max_days


def simulate(rules: AccountRules, *, win_rate: Optional[float] = None,
             win: Optional[float] = None, loss: Optional[float] = None,
             trades: Optional[Sequence[float]] = None, trades_per_day: int = 3,
             max_days: int = 60, runs: int = 10_000,
             seed: Optional[int] = None) -> SimulationResult:
    """Play the account many times and count how often it passes or fails.

    Give either ``win_rate``, ``win`` and ``loss`` (dollars, loss negative), or
    ``trades``: past results in dollars, which are drawn at random with replacement.
    """
    for name, value in (("trades_per_day", trades_per_day), ("max_days", max_days), ("runs", runs)):
        if int(value) != value or value < 1:
            raise ValueError(f"{name} must be a whole number of 1 or more")
    rng = random.Random(seed)

    if trades is not None:
        if win_rate is not None or win is not None or loss is not None:
            raise ValueError("give either trades or win_rate/win/loss, not both")
        pool: List[float] = [float(t) for t in trades]
        if not pool:
            raise ValueError("trades is empty")
        if not all(math.isfinite(t) for t in pool):
            raise ValueError("trades contains a value that is not a number")

        def draw():
            return rng.choice(pool)
    else:
        if win_rate is None or win is None or loss is None:
            raise ValueError("win_rate, win and loss are all needed")
        if not 0 <= win_rate <= 1:
            raise ValueError("win_rate must be between 0 and 1")
        if loss >= 0:
            raise ValueError("loss must be negative")

        def draw():
            return win if rng.random() < win_rate else loss

    days = {"passed": [], "failed": [], "unfinished": []}
    for _ in range(runs):
        outcome, day = _run_account(rules, draw, trades_per_day, max_days)
        days[outcome].append(day)

    def median(values):
        return statistics.median(values) if values else None

    return SimulationResult(
        runs=runs,
        passed=len(days["passed"]),
        failed=len(days["failed"]),
        unfinished=len(days["unfinished"]),
        median_days_to_pass=median(days["passed"]),
        median_days_to_fail=median(days["failed"]),
    )
