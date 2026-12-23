# How often does the tool get it wrong?

Made by `python studies/calibration.py 2000`. Each row is 2,000 simulated searches of 250 trades. Sampling error is about 1.0% either way near 5%, and up to 2.2% near 50%.

## No edge at all: how often is luck called an edge?

"Shortcut" means calling the best version good when its t-statistic is above 1.645, which ignores how many were tried. Lower is better. The target is 5% or less.

| Results | Versions tried | Shortcut fooled | `check` fooled |
| --- | --: | --: | --: |
| Normal | 1 | 5.6% | 5.0% |
| Normal | 10 | 41.0% | 0.9% |
| Normal | 50 | 92.8% | 0.4% |
| Normal | 200 | 100.0% | 0.2% |
| Rare big wins | 1 | 3.9% | 4.0% |
| Rare big wins | 50 | 82.5% | 0.0% |
| Rare big losses | 1 | 8.0% | 4.6% |
| Rare big losses | 50 | 97.7% | 0.6% |
| Versions 0.8 correlated | 50 | 24.6% | 0.1% |
| Streaky (autocorrelation 0.2) | 1 | 9.6% | 5.8% |
| Streaky (autocorrelation 0.2) | 50 | 99.3% | 3.9% |

## A real edge: how often is it recognized?

Every version has the same true Sharpe ratio per trade. Higher is better.

| True Sharpe per trade | Versions tried | `check` says it holds up |
| --: | --: | --: |
| 0.1 | 1 | 45.4% |
| 0.2 | 1 | 92.6% |
| 0.1 | 50 | 38.2% |
| 0.2 | 50 | 100.0% |
| 0.3 | 50 | 100.0% |

## With every version on file

50 versions. In the last rows only one of them has an edge.

| Results | True Sharpe of version 1 | Reality Check passes | Median probability of overfitting |
| --- | --: | --: | --: |
| Normal | 0 | 4.7% | 50% |
| Versions 0.8 correlated | 0 | 5.0% | 50% |
| Rare big wins | 0 | 5.4% | 50% |
| Rare big losses | 0 | 4.2% | 50% |
| Streaky (autocorrelation 0.2) | 0 | 7.3% | 49% |
| Normal | 0.2 | 54.4% | 24% |
| Normal | 0.3 | 95.5% | 5% |
