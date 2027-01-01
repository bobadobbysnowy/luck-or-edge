# luck-or-edge

Is your backtest an edge, or the luckiest of many tries?

Here is a strategy with a 59% win rate and a 1.44 profit factor over 250 trades. It is a coin flip. I made 200 coin-flip strategies and kept the best one, which is what happens whenever you try settings until something works.

![Report for the best of 200 coin-flip strategies. The verdict is: could easily be luck.](docs/report.png)

Most tests would pass it. `luck-or-edge` asks one more question first: how many versions did you try? It will not run without an answer.

## Install

Python 3.10 or newer. Download or clone this repository, open a terminal in its folder, then run:

```
pip install .
```

It only needs NumPy. Everything runs on your computer and nothing is sent anywhere.

## Check a list of trades

Export your trades to a CSV file, oldest first, with the profit or loss of each in a column named `pnl`.

```
$ luck-or-edge check examples/lucky.csv --tried 200 --html report.html

VERDICT: Could easily be luck
These results are not strong enough to rule out chance.

[PASS] Makes money
       The average trade is 17.84.
[PASS] Better than chance, if this was your only try
       With no edge at all, results this good would turn up under 0.1% of the time. The limit is 5%.
[FAIL] Still good after trying 200 versions
       Confidence after correcting for luck: 53.5%. The bar is 95%. At this quality you would need about 609 trades; you have 250.
...
```

Count every setting, filter, market and timeframe you looked at in `--tried`, including the ones you dropped. When unsure, guess high. Results can be in dollars, points or R. Use `--cost 1.50` to take a cost off every trade.

The report also shows how much of the Sharpe ratio is left after a haircut for every try: 0.18 per trade becomes 0.01 here. If you only have a Sharpe ratio, `haircut` does the same. This is the worked example in Harvey and Liu (2015), an annual Sharpe ratio of 0.75 over 20 years and 200 tests:

```
$ luck-or-edge haircut --sharpe 0.75 --periods 20 --tries 200 --method sidak

Sharpe ratio:        0.75 over 20 periods, t-statistic 3.35
p-value, one test:   0.0008
p-value, 200 tests:  0.1473 (sidak)
After the haircut:   0.324, a cut of 57%
```

## Compare every version

If you kept the results of all your versions, use them. It is a better test, because nobody has to guess. Put one version in each column and one day in each row, with 0 for days without trades.

```
$ luck-or-edge compare examples/versions.csv

VERDICT: Could easily be luck
...
[FAIL] Better than the best of 40 lucky versions
[WARN] Picking the winner works
       The version that wins on half of the data lands in the bottom half on the rest 48% of the time. Under 20% is good, 50% is a coin flip.
[WARN] Survives walk-forward
       Picking on past data only, then trading the next stretch, averages -0.44 per period.
```

When some versions do beat luck, `compare` says which ones. In `examples/mixed.csv`, two of 30 versions have a true 58% win rate, eight lose money and the rest are coin flips:

```
$ luck-or-edge compare examples/mixed.csv

VERDICT: Holds up so far
...
[PASS] Better than the best of 30 lucky versions
       With no edge in any version, the best would look this good under 0.1% of the time. The limit is 5%. Tested one at a time, with the chance of any false pass held to 5%, 2 versions pass: v18, v7.
...
Reality Check p-value                           0.0004
SPA p-value (Hansen)                            0.0004
Versions that beat luck (Romano-Wolf, 5%)       v18, v7
Purged cross-validation, median path Sharpe     0.16
```

Add `--horizon` to `compare` when one result depends on later rows, such as trades held for several days, and `--block auto` to either command to choose the bootstrap block length from the data.

## What it runs

| Question | Method |
|---|---|
| Could one lucky run explain this? | Stationary bootstrap of the average trade |
| Could the best of N tries explain this? | Deflated Sharpe Ratio |
| How much of the Sharpe ratio is left after N tries? | Haircut of Harvey and Liu (Bonferroni, Holm, BHY) |
| Is the best of these versions better than luck? | White's Reality Check |
| Are losing versions hiding a good one? | Hansen's SPA test |
| Which versions are better than luck? | Romano-Wolf stepdown |
| Does picking the past winner work at all? | Probability of backtest overfitting (CSCV) |
| What if I had picked using only the past? | Walk-forward selection, purged cross-validation |
| How long should bootstrap blocks be? | Politis and White, with the Patton correction |
| How bad could the drawdown get? | Monte Carlo redraws |

[docs/METHODS.md](docs/METHODS.md) has the formulas, the assumptions, and where each test can mislead you. [docs/technical-report.md](docs/technical-report.md) has the derivations, the validation and the full simulation results.

## Does it work?

I tested the tool on simulated strategies whose true edge is known: 2,000 searches of 250 trades for each row below. "Shortcut" means trusting the winner's t-statistic, which ignores how many versions were tried.

| Strategies with no edge | Versions tried | Shortcut calls it an edge | `check` calls it an edge |
|---|--:|--:|--:|
| Normal | 1 | 5.6% | 5.0% |
| Normal | 10 | 41.0% | 0.9% |
| Normal | 50 | 92.8% | 0.4% |
| Normal | 200 | 100.0% | 0.2% |
| Rare big losses | 50 | 97.7% | 0.6% |
| Streaky | 50 | 99.3% | 3.9% |

The target is 5% or less. The price of being strict is missing small edges, and every try raises the bar. Here one of the versions tried has a real edge, the rest have none, and the best is kept (2,000 searches per cell):

| True Sharpe per trade | Versions tried | 100 trades | 250 trades | 1,000 trades |
|--:|--:|--:|--:|--:|
| 0.1 | 1 | 22.9% | 46.2% | 93.1% |
| 0.1 | 10 | 2.2% | 6.0% | 46.9% |
| 0.2 | 1 | 61.6% | 92.8% | 100.0% |
| 0.2 | 10 | 12.5% | 46.2% | 100.0% |
| 0.2 | 100 | 1.3% | 13.9% | 98.4% |
| 0.3 | 100 | 11.6% | 70.5% | 100.0% |

So a real edge is found when the record is long enough for the number of tries. With no edge in any version, the same study called it an edge at most 4.8% of the time.

With every version on file, `compare` does better than the Reality Check alone. With one real version among 49 that lose money, Hansen's SPA test finds an edge in 78.5% of 250-day searches, against 52.4% for the Reality Check. The Romano-Wolf stepdown named a version without an edge in at most 5.9% of searches in every case tested.

The weak spot is streaky results, which can go over the target: 5.8% for `check` with one try and 7.3% for `compare` when each result follows the previous one with autocorrelation 0.2, and 7.4% and 10.2% in a second study at 0.4. Choosing the block length from the data (`--block auto`) does not fix this. [studies/RESULTS.md](studies/RESULTS.md) and [studies/POWER.md](studies/POWER.md) have every row, and [studies/calibration.py](studies/calibration.py) and [studies/power.py](studies/power.py) reproduce them.

The Deflated Sharpe Ratio reproduces the worked example in the original paper, and the haircut the worked examples in Harvey and Liu (2015). The overfitting test is checked against a slow, literal version of the published steps, the block length matches Patton's reference code within 1.4e-14, and the p-value adjustments match statsmodels ([studies/CROSSCHECK.md](studies/CROSSCHECK.md)).

## Account tools

Three smaller commands for futures traders on accounts with drawdown rules, such as prop firm evaluations:

```
luck-or-edge size --symbol MNQ --risk 200 --stop 20 --cost 1.50
luck-or-edge breakeven --symbol MNQ --stop 20 --target 20 --cost 1.50 --win-rate 55
luck-or-edge odds --symbol MNQ --contracts 5 --stop 20 --target 20 --cost 1.50 \
    --win-rate 55 --profit-target 3000 --max-loss 2000 --daily-loss 1000
```

`odds` estimates your chance of reaching the target before the maximum loss. Firms change their rules often, so none are built in. Run `luck-or-edge odds --help` for the options.

## Use it from Python

```python
from luck_or_edge import check_trades, read_trades, to_html

report = check_trades(read_trades("trades.csv"), tried=40)
print(report.verdict)
open("report.html", "w", encoding="utf-8").write(to_html(report))
```

With every version in a table, one column each:

```python
from luck_or_edge import purged_cv, read_versions, romano_wolf, spa_test

names, table, _ = read_versions("examples/mixed.csv")
print([names[i] for i in romano_wolf(table, seed=0).real])  # ['v18', 'v7']
print(spa_test(table, seed=0).consistent)                  # Hansen's p-value
print(purged_cv(table, horizon=5).path_sharpes)             # one Sharpe ratio per out-of-sample path
```

## What it cannot see

A pass means chance is an unlikely explanation. It does not mean the strategy will make money. No test here can spot a backtest that used future data, fills you would never get, or a market that has since changed. Only new trades can confirm an edge.

## Contributing

Bug reports and pull requests are welcome. Please add a test for any change to the math. Run the tests with `python -m unittest discover -s tests`.

## License

MIT. Made by Boba Dobby Snowy, with help from Claude. All example data is random. For education only, not financial advice.
