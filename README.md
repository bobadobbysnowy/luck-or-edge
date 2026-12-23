# luck-or-edge

**Is your backtest an edge, or the luckiest of many tries?**

Here is a strategy with a 59% win rate and a 1.44 profit factor over 250 trades. It is a coin flip. I made 200 coin-flip strategies and kept the best one, which is what happens whenever you try settings until something works.

![Report for the best of 200 coin-flip strategies. The verdict is: could easily be luck.](docs/report.png)

Most tests would pass it. `luck-or-edge` asks one more question first: **how many versions did you try?** It will not run without an answer.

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

## What it runs

| Question | Method |
|---|---|
| Could one lucky run explain this? | Stationary bootstrap of the average trade |
| Could the best of N tries explain this? | Deflated Sharpe Ratio |
| Is the best of these versions better than luck? | White's Reality Check |
| Does picking the past winner work at all? | Probability of backtest overfitting (CSCV) |
| What if I had picked using only the past? | Walk-forward selection |
| How bad could the drawdown get? | Monte Carlo redraws |

[docs/METHODS.md](docs/METHODS.md) has the formulas, the assumptions, and where each test can mislead you.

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

The target is 5% or less. The price of being strict is missing small edges: with one try, a true Sharpe ratio of 0.2 per trade is recognized 93% of the time, but 0.1 only 45% of the time.

The weak spot is streaky results, which can go slightly over the target: 5.8% for `check` with one try and 7.3% for `compare`. [studies/RESULTS.md](studies/RESULTS.md) has every row, and [studies/calibration.py](studies/calibration.py) reproduces them.

The Deflated Sharpe Ratio also reproduces the worked example in the original paper, and the overfitting test is checked against a slow, literal version of the published steps.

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

## What it cannot see

A pass means chance is an unlikely explanation. It does not mean the strategy will make money. No test here can spot a backtest that used future data, fills you would never get, or a market that has since changed. Only new trades can confirm an edge.

## Contributing

Bug reports and pull requests are welcome. Please add a test for any change to the math. Run the tests with `python -m unittest discover -s tests`.

## License

MIT. Made by Boba Dobby Snowy, with help from Claude. All example data is random. For education only, not financial advice.
