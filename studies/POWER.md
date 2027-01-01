# How often is a real edge found?

Made by `python studies/power.py 2000`. Each cell is 2,000 simulated searches. Bootstraps use 1,000 redraws. Sampling error is about 1.0% either way near 5% and up to 2.2% near 50%.

## `check`: size and power

One version has the true Sharpe ratio per trade shown; the other versions tried have no edge. Results are normal. The trader keeps the version with the best Sharpe ratio and runs `check` with the true number of tries. Each cell is the share of searches where `check` says "Holds up so far". The first rows, with no edge anywhere, are false alarms and should be 5% or less. The rest is power: higher is better.

| True Sharpe per trade | Trades | 1 try | 10 tries | 100 tries |
| --: | --: | --: | --: | --: |
| 0 | 100 | 4.5% | 0.8% | 0.1% |
| 0 | 250 | 4.2% | 0.4% | 0.3% |
| 0 | 1,000 | 4.8% | 0.7% | 0.1% |
| 0.05 | 100 | 11.4% | 1.2% | 0.3% |
| 0.05 | 250 | 18.2% | 1.7% | 0.1% |
| 0.05 | 1,000 | 45.1% | 5.4% | 0.4% |
| 0.1 | 100 | 22.9% | 2.2% | 0.2% |
| 0.1 | 250 | 46.2% | 6.0% | 0.8% |
| 0.1 | 1,000 | 93.1% | 46.9% | 14.3% |
| 0.2 | 100 | 61.6% | 12.5% | 1.3% |
| 0.2 | 250 | 92.8% | 46.2% | 13.9% |
| 0.2 | 1,000 | 100.0% | 100.0% | 98.4% |
| 0.3 | 100 | 89.6% | 41.4% | 11.6% |
| 0.3 | 250 | 99.9% | 93.1% | 70.5% |
| 0.3 | 1,000 | 100.0% | 100.0% | 100.0% |

Of the passes with an edge present and more than one try, the share that kept the version with the edge (blank where there were fewer than 20 passes):

| True Sharpe per trade | Trades | 10 tries | 100 tries |
| --: | --: | --: | --: |
| 0.05 | 100 | 40% |  |
| 0.05 | 250 | 45% |  |
| 0.05 | 1,000 | 91% |  |
| 0.1 | 100 | 59% |  |
| 0.1 | 250 | 89% |  |
| 0.1 | 1,000 | 99% | 99% |
| 0.2 | 100 | 96% | 88% |
| 0.2 | 250 | 99% | 99% |
| 0.2 | 1,000 | 100% | 100% |
| 0.3 | 100 | 99% | 97% |
| 0.3 | 250 | 100% | 100% |
| 0.3 | 1,000 | 100% | 100% |

## `compare`: which versions are real

50 versions with normal results, all on file. "Reality Check" and "SPA" are the share of searches with a p-value under 5%. "Romano-Wolf finds" is the average share of the versions with an edge that the stepdown names at 5%. "Any false claim" is the share of searches where it names at least one version without an edge, which it holds to 5%. The last column is the median Sharpe ratio of the purged cross-validation paths (6 groups, 2 held out).

| Case | Periods | Reality Check | SPA | Romano-Wolf finds | Any false claim | Median path Sharpe |
| --- | --: | --: | --: | --: | --: | --: |
| No version has an edge | 250 | 5.9% | 6.2% |  | 5.9% | -0.007 |
| No version has an edge | 1,000 | 4.1% | 4.2% |  | 4.1% | -0.005 |
| 1 version with Sharpe 0.2, 49 with none | 250 | 52.8% | 53.1% | 50.9% | 4.3% | 0.114 |
| 1 version with Sharpe 0.2, 49 with none | 1,000 | 100.0% | 100.0% | 100.0% | 4.6% | 0.199 |
| 1 version with Sharpe 0.2, 49 losing (Sharpe -0.2) | 250 | 52.4% | 78.5% | 52.4% | 0.0% | 0.202 |
| 1 version with Sharpe 0.2, 49 losing (Sharpe -0.2) | 1,000 | 100.0% | 100.0% | 100.0% | 0.0% | 0.199 |
| 5 versions with Sharpe 0.2, 45 with none | 250 | 96.9% | 97.0% | 52.4% | 4.3% | 0.190 |
| 5 versions with Sharpe 0.2, 45 with none | 1,000 | 100.0% | 100.0% | 99.9% | 4.6% | 0.196 |

## Streaky results and the block length

No edge anywhere. Each result follows the previous one with the autocorrelation shown. False alarms with the default average block (the cube root of the rows, 6 for 250), with `--block auto` and with `--block 20`. 250 rows. For `check` the rule is the verdict with one try; for `compare` it is the Reality Check on 50 versions. The target is 5% or less.

| Autocorrelation | Versions | Default block | Automatic block | Block 20 | Median automatic block |
| --: | --: | --: | --: | --: | --: |
| 0.2 | 1 | 6.1% | 6.4% | 6.9% | 2.6 |
| 0.2 | 50 | 7.0% | 9.6% | 6.6% | 3.0 |
| 0.4 | 1 | 7.4% | 7.3% | 8.5% | 5.0 |
| 0.4 | 50 | 10.2% | 10.9% | 7.7% | 5.3 |
