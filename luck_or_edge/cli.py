"""Command line: luck-or-edge check | compare | haircut | size | breakeven | odds."""

import argparse
import json
import os
import sys

from . import __version__
from .accounts import (DRAWDOWN_MODES, POINT_VALUES, AccountRules, breakeven_win_rate,
                       expectancy, position_size, simulate, trade_outcomes)
from .files import read_trades, read_versions
from .multiple import haircut_sharpe, haircut_sharpes
from .page import to_html
from .report import check_trades, check_versions
from .versions import sharpes


def _block(text):
    """--block: a number of 1 or more, or "auto"."""
    if text.strip().lower() == "auto":
        return "auto"
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError('must be a number of 1 or more, or "auto"') from None
    if not value >= 1:
        raise argparse.ArgumentTypeError('must be a number of 1 or more, or "auto"')
    return value


def _money(value):
    return f"-${-value:,.2f}" if value < 0 else f"${value:,.2f}"


def _point_value(args):
    if args.point_value is not None:
        return args.point_value
    symbol = args.symbol.upper()
    if symbol not in POINT_VALUES:
        raise ValueError(f"unknown symbol {args.symbol}. Known: {', '.join(POINT_VALUES)}. "
                         "Use --point-value for anything else.")
    return POINT_VALUES[symbol]


def _deliver(report, args):
    if args.html:
        with open(args.html, "w", encoding="utf-8") as handle:
            handle.write(to_html(report))
        print(f"Report saved to {args.html}", file=sys.stderr)
    print(json.dumps(report.to_dict(), indent=2) if args.json else report.to_text())


def _cmd_check(args):
    trades = read_trades(args.file, args.column)
    if args.cost < 0:
        raise ValueError("--cost must be 0 or more")
    trades = [t - args.cost for t in trades]
    _deliver(check_trades(trades, args.tried, title=args.title or os.path.basename(args.file),
                          samples=args.samples, block=args.block, seed=args.seed), args)


def _cmd_compare(args):
    names, table, ignored = read_versions(args.file)
    if ignored:
        print(f"Ignored columns without numbers: {', '.join(ignored)}", file=sys.stderr)
    _deliver(check_versions(names, table, title=args.title or os.path.basename(args.file),
                            samples=args.samples, block=args.block, blocks=args.blocks,
                            steps=args.steps, groups=args.groups, test_groups=args.test_groups,
                            horizon=args.horizon, embargo=args.embargo, seed=args.seed), args)


def _cmd_haircut(args):
    if args.file:
        names, table, ignored = read_versions(args.file)
        if ignored:
            print(f"Ignored columns without numbers: {', '.join(ignored)}", file=sys.stderr)
        cuts = haircut_sharpes(sharpes(table), table.shape[0], args.method)
        width = max(7, *(len(str(name)) for name in names))
        print(f"{'Version':<{width}}  Sharpe  After haircut  p-value  Adjusted p  ({args.method}, {len(names)} tests)")
        order = sorted(range(len(names)), key=lambda i: -cuts[i].sharpe)
        for i in order:
            cut = cuts[i]
            print(f"{str(names[i]):<{width}}  {cut.sharpe:6.3f}  {cut.adjusted:13.3f}  {cut.p_value:7.4f}  {cut.adjusted_p:10.4f}")
        return
    if args.sharpe is None or args.periods is None or args.tries is None:
        raise ValueError("give --sharpe, --periods and --tries, or a file with --file")
    method = "bonferroni" if args.method == "bhy" else args.method
    cut = haircut_sharpe(args.sharpe, args.periods, args.tries, method)
    rows = [("Sharpe ratio", f"{cut.sharpe:g} over {args.periods:g} periods, t-statistic {cut.sharpe * args.periods ** 0.5:.2f}"),
            ("p-value, one test", f"{cut.p_value:.4f}"),
            (f"p-value, {args.tries:,} tests", f"{cut.adjusted_p:.4f} ({method})"),
            ("After the haircut", f"{cut.adjusted:.3f}, a cut of {cut.haircut:.0%}")]
    width = max(len(label) for label, _ in rows) + 1
    for label, value in rows:
        print(f"{label + ':':<{width}}  {value}")


def _cmd_size(args):
    value = _point_value(args)
    contracts = position_size(args.risk, args.stop, value, args.cost)
    each = args.stop * value + args.cost
    print(f"Contracts:         {contracts}")
    print(f"Loss per contract: {_money(each)}")
    print(f"Loss if stopped:   {_money(contracts * each)} of {_money(args.risk)} allowed")
    if contracts == 0:
        print("One contract already risks more than you allow. Use a smaller contract or a tighter stop.")


def _cmd_breakeven(args):
    value = _point_value(args)
    rate = breakeven_win_rate(args.stop, args.target, value, args.cost)
    if rate >= 1:
        print("Costs are as large as the target, so this trade cannot make money.")
        return
    print(f"Break-even win rate: {rate:.1%}")
    if args.win_rate is not None:
        win, loss = trade_outcomes(args.stop, args.target, value, 1, args.cost)
        average = expectancy(args.win_rate / 100, win, loss)
        print(f"At a {args.win_rate:g}% win rate: {_money(average)} per contract per trade on average")


def _cmd_odds(args):
    rules = AccountRules(profit_target=args.profit_target, max_loss=args.max_loss, drawdown=args.drawdown,
                         lock_at=None if args.no_lock else args.lock_at, daily_loss=args.daily_loss,
                         daily_loss_fails=args.daily_loss_fails, min_days=args.min_days)
    options = dict(trades_per_day=args.trades_per_day, max_days=args.max_days, runs=args.runs, seed=args.seed)
    if args.trades:
        trades = read_trades(args.trades, args.column)
        result = simulate(rules, trades=trades, **options)
        print(f"Drawing from {len(trades)} past trades, average {_money(sum(trades) / len(trades))}")
    else:
        if args.win_rate is None or args.stop is None or args.target is None:
            raise ValueError("give --win-rate, --stop and --target, or use --trades")
        win, loss = trade_outcomes(args.stop, args.target, _point_value(args), args.contracts, args.cost)
        result = simulate(rules, win_rate=args.win_rate / 100, win=win, loss=loss, **options)
        print(f"Win {_money(win)}, loss {_money(loss)}, "
              f"average {_money(expectancy(args.win_rate / 100, win, loss))} per trade")
    print(f"Passed:     {result.pass_rate:.1%} (+/- {result.margin:.1%} sampling error)")
    print(f"Failed:     {result.fail_rate:.1%}")
    print(f"Unfinished: {result.unfinished / result.runs:.1%} after {args.max_days} trading days")
    if result.median_days_to_pass is not None:
        print(f"Typical days to pass: {result.median_days_to_pass:g}")
    if result.median_days_to_fail is not None:
        print(f"Typical days to fail: {result.median_days_to_fail:g}")


def build_parser():
    parser = argparse.ArgumentParser(
        prog="luck-or-edge", description="Is your backtest an edge, or the luckiest of many tries?")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)

    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("file", help="CSV file, oldest row first")
    shared.add_argument("--title", help="heading for the report, default the file name")
    shared.add_argument("--html", metavar="FILE", help="also save a report with charts")
    shared.add_argument("--json", action="store_true", help="print JSON instead of text")
    shared.add_argument("--samples", type=int, default=5000, help="bootstrap resamples, default 5000")
    shared.add_argument("--block", type=_block,
                        help='average bootstrap block length, or "auto" to choose it from the data. '
                             "Default: cube root of the rows")
    shared.add_argument("--seed", type=int, default=0, help="random seed, default 0")

    check = commands.add_parser("check", parents=[shared], help="check one list of trades")
    check.add_argument("--tried", type=int, required=True,
                       help="how many versions you tested before settling on this one. Count every setting, "
                            "filter, market and timeframe you looked at. When unsure, guess high")
    check.add_argument("--column", default="pnl", help="column with the results, default pnl")
    check.add_argument("--cost", type=float, default=0.0, help="cost to take off every trade, default 0")
    check.set_defaults(run=_cmd_check)

    compare = commands.add_parser("compare", parents=[shared], help="check the best of many versions")
    compare.add_argument("--blocks", type=int, default=16, help="pieces for the overfitting test, default 16")
    compare.add_argument("--steps", type=int, default=5, help="walk-forward steps, default 5")
    compare.add_argument("--groups", type=int, default=6, help="pieces for purged cross-validation, default 6")
    compare.add_argument("--test-groups", type=int, default=2, help="pieces held out in each split, default 2")
    compare.add_argument("--horizon", type=int, default=0,
                         help="rows each result depends on after its own, such as a holding period. "
                              "Training rows this close to held-out rows are purged. Default 0")
    compare.add_argument("--embargo", type=int, default=0,
                         help="further training rows to drop after each held-out piece, default 0")
    compare.set_defaults(run=_cmd_compare)

    cut = commands.add_parser("haircut", help="Sharpe ratio after correcting for many tries")
    cut.add_argument("--sharpe", type=float, help="Sharpe ratio of the version you kept")
    cut.add_argument("--periods", type=float,
                     help="periods behind it: trades or days for a per-trade or daily ratio, years for an annual one")
    cut.add_argument("--tries", type=int, help="versions tested in all")
    cut.add_argument("--file", help="CSV of every version instead, one per column, as for compare")
    cut.add_argument("--method", choices=("bonferroni", "sidak", "holm", "bh", "bhy"), default="bhy",
                     help="correction, default bhy with --file and bonferroni without")
    cut.set_defaults(run=_cmd_haircut)

    market = argparse.ArgumentParser(add_help=False)
    market.add_argument("--symbol", default="MNQ", help="contract, default MNQ")
    market.add_argument("--point-value", type=float, help="dollars per point, overrides --symbol")
    market.add_argument("--cost", type=float, default=0.0,
                        help="round-trip commission, fees and slippage per contract, in dollars")

    size = commands.add_parser("size", parents=[market], help="how many contracts to trade")
    size.add_argument("--risk", type=float, required=True, help="most you want to lose, in dollars")
    size.add_argument("--stop", type=float, required=True, help="stop distance in points")
    size.set_defaults(run=_cmd_size)

    even = commands.add_parser("breakeven", parents=[market], help="win rate needed to break even")
    even.add_argument("--stop", type=float, required=True, help="stop distance in points")
    even.add_argument("--target", type=float, required=True, help="target distance in points")
    even.add_argument("--win-rate", type=float, help="your win rate in percent")
    even.set_defaults(run=_cmd_breakeven)

    odds = commands.add_parser("odds", parents=[market], help="odds of passing a funded-account evaluation")
    odds.add_argument("--profit-target", type=float, required=True)
    odds.add_argument("--max-loss", type=float, required=True, help="maximum drawdown in dollars")
    odds.add_argument("--drawdown", choices=DRAWDOWN_MODES, default="eod",
                      help="how the loss floor moves, default eod")
    odds.add_argument("--lock-at", type=float, default=0.0,
                      help="profit level where a trailing floor stops, default 0")
    odds.add_argument("--no-lock", action="store_true", help="the trailing floor never stops")
    odds.add_argument("--daily-loss", type=float, help="daily loss limit in dollars")
    odds.add_argument("--daily-loss-fails", action="store_true",
                      help="hitting the daily limit fails the account instead of ending the day")
    odds.add_argument("--min-days", type=int, default=0, help="minimum trading days before passing")
    odds.add_argument("--win-rate", type=float, help="percent")
    odds.add_argument("--stop", type=float, help="points")
    odds.add_argument("--target", type=float, help="points")
    odds.add_argument("--contracts", type=int, default=1)
    odds.add_argument("--trades", metavar="FILE", help="draw from past results in a CSV file instead")
    odds.add_argument("--column", default="pnl", help="column with the results, default pnl")
    odds.add_argument("--trades-per-day", type=int, default=3)
    odds.add_argument("--max-days", type=int, default=60)
    odds.add_argument("--runs", type=int, default=10_000)
    odds.add_argument("--seed", type=int, default=0, help="random seed, default 0")
    odds.set_defaults(run=_cmd_odds)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        if getattr(args, "samples", 100) < 100:
            raise ValueError("--samples must be 100 or more")
        args.run(args)
    except (ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0
