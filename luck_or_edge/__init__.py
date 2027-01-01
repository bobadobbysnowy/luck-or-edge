"""Is your backtest an edge, or the luckiest of many tries?"""

from .accounts import AccountRules, breakeven_win_rate, expectancy, position_size, simulate
from .bootstrap import optimal_block
from .files import read_trades, read_versions
from .multiple import (adjust_p_values, haircut_sharpe, haircut_sharpes, romano_wolf,
                       spa_and_stepdown, spa_test)
from .page import to_html
from .purged import purged_cv, purged_splits
from .report import check_trades, check_versions
from .resample import max_drawdown, mean_test, outlook
from .sharpe import (best_by_luck, deflated_sharpe, luck_factor, moments, probabilistic_sharpe,
                     trades_needed)
from .versions import backtest_overfitting, reality_check, walk_forward

__version__ = "0.2.0"
__all__ = [
    "AccountRules", "adjust_p_values", "backtest_overfitting", "best_by_luck", "breakeven_win_rate",
    "check_trades", "check_versions", "deflated_sharpe", "expectancy", "haircut_sharpe",
    "haircut_sharpes", "luck_factor", "max_drawdown", "mean_test", "moments", "optimal_block",
    "outlook", "position_size", "probabilistic_sharpe", "purged_cv", "purged_splits", "read_trades",
    "read_versions", "reality_check", "romano_wolf", "simulate", "spa_and_stepdown", "spa_test",
    "to_html", "trades_needed", "walk_forward",
]
