"""Is your backtest an edge, or the luckiest of many tries?"""

from .accounts import AccountRules, breakeven_win_rate, expectancy, position_size, simulate
from .files import read_trades, read_versions
from .page import to_html
from .report import check_trades, check_versions
from .resample import max_drawdown, mean_test, outlook
from .sharpe import (best_by_luck, deflated_sharpe, luck_factor, moments, probabilistic_sharpe,
                     trades_needed)
from .versions import backtest_overfitting, reality_check, walk_forward

__version__ = "0.1.0"
__all__ = [
    "AccountRules", "backtest_overfitting", "best_by_luck", "breakeven_win_rate", "check_trades",
    "check_versions", "deflated_sharpe", "expectancy", "luck_factor", "max_drawdown", "mean_test",
    "moments", "outlook", "position_size", "probabilistic_sharpe", "read_trades", "read_versions",
    "reality_check", "simulate", "to_html", "trades_needed", "walk_forward",
]
