# Technical report: version 0.2.0

This report describes the methods added in version 0.2.0, how they were checked, and how often the tool finds an edge that is really there. Every number here was produced by code in this repository; the command that produced it is given with it.

## Contents

1. What was added
2. Methods
3. Validation
4. Size and power
5. Limitations
6. Reproducing the results

## 1. What was added

| Question | Method | Where |
|---|---|---|
| How long should bootstrap blocks be? | Politis and White (2004), Patton correction (2009) | `optimal_block`, `--block auto` |
| Are losing versions hiding a good one? | Hansen's SPA test (2005) | `spa_test`, `compare` |
| Which versions beat luck? | Romano and Wolf stepdown (2005, 2016) | `romano_wolf`, `compare` |
| How much Sharpe ratio is left after N tries? | Harvey and Liu (2015), Harvey, Liu and Zhu (2016) | `haircut_sharpe`, `haircut_sharpes`, `adjust_p_values`, `haircut`, `check` |
| How does picking do on unseen data, path by path? | Combinatorial purged cross-validation (López de Prado, 2018) | `purged_cv`, `purged_splits`, `compare` |
| How many trades are needed? | Minimum track record length (Bailey and López de Prado, 2012) | `trades_needed`, now shown in every `check` report |

The Probabilistic Sharpe Ratio and the minimum track record length were already in 0.1.0 as `probabilistic_sharpe` and `trades_needed`; with one try, `trades_needed` is the minimum track record length. No existing function, default or verdict changed. The new tests appear as extra lines and numbers in the reports.

## 2. Methods

Notation: a table `X` with `n` rows (periods) and `k` columns (versions). For column `j`, `m_j` is the average, `s_j` the standard deviation and `t_j = m_j / s_j` the Sharpe ratio per row. Redraws use the stationary bootstrap, all columns together, so the relation between versions is kept.

### 2.1 Automatic block length

The stationary bootstrap draws blocks of random length with average `b`. Politis and White (2004) choose `b` to minimize the mean squared error of the bootstrap variance of the average:

```
b = (2 G^2 / D)^(1/3) * n^(1/3),   G = sum_k lambda(k/M) |k| R(k),   D = 2 g^2,   g = sum_k lambda(k/M) R(k)
```

`R(k)` is the sample autocovariance and `lambda` the flat-top window (1 up to 1/2, then falling linearly to 0 at 1). The constant `D = 2 g^2` is the corrected one from Patton, Politis and White (2009), which replaced the constant given in the 2004 paper. `M` is twice the first lag `m` after which `K_n = max(5, log10 n)` autocorrelations in a row are inside `2 sqrt(log10(n) / n)`, capped at `sqrt(n) + K_n`. The result is kept between 1 and `min(3 sqrt(n), n / 3)`. For a table, the columns' lengths are averaged.

For AR(1) with coefficient `phi` the optimal length is `(2 phi / (1 - phi^2))^(2/3) n^(1/3)`. A unit test checks the estimate against this on a long series.

### 2.2 Hansen's SPA test

The null is that no version has a positive true average. The statistic is `T = max(0, max_j t_j)`, reported as `sqrt(n) T`. In each redraw `b`, with average `m*_jb` and standard deviation `s*_jb`, the null statistic is

```
T*_b = max(0, max_j (m*_jb - c_j) / s*_jb)
```

where the centering `c_j` decides how a version is treated:

- upper: `c_j = m_j`, every version is a possible zero. This is the Reality Check.
- consistent: `c_j = m_j` unless `m_j < -sd*(m_j) sqrt(2 log log n)`, in which case `c_j = 0`. `sd*(m_j)` is the standard deviation of the redrawn averages.
- lower: `c_j = max(m_j, 0)`, every losing version is set aside.

Centering a clearly losing version at 0 instead of at its own average leaves its redrawn statistics below zero, so it cannot produce the maximum. The p-value is `(1 + #{T*_b >= T}) / (B + 1)`, so `p_lower <= p_consistent <= p_upper`.

Hansen studentizes with one long-run variance estimate. Here the spread is measured again in every redraw, as `reality_check` already does, because that handles strategies with rare big losses better (see METHODS.md). With the same seed, the upper p-value is exactly the Reality Check p-value; a unit test checks this.

### 2.3 Romano-Wolf stepdown

Each version has its own null, `true average <= 0`. Sort the versions by `t_j`, largest first, as `t_(1) >= ... >= t_(k)`. For each redraw let `u*_jb = (m*_jb - m_j) / s*_jb`. The raw p-value at step `r` is

```
p_(r) = (1 + #{ max over i >= r of u*_(i)b  >=  t_(r) }) / (B + 1)
```

and the adjusted p-values are their running maximum, `p_adj(r) = max(p_adj(r - 1), p_(r))` (Romano and Wolf, 2016). A version is named when `p_adj <= alpha`. This controls the family-wise error rate, the chance of naming at least one version without an edge, at `alpha` under any dependence between versions, in large samples. The first step is the Reality Check; later steps compare against the maximum over fewer versions, which is what lets a second real version through.

`spa_and_stepdown` computes both tests from one set of redraws. The redrawn sums are formed as a count matrix times the table, so each batch is one matrix product.

### 2.4 Multiple-testing haircuts

Following Harvey and Liu (2015), a Sharpe ratio `SR` over `n` periods has `t = SR sqrt(n)` and two-sided p-value `p = erfc(|t| / sqrt(2))`. The p-value is adjusted and turned back into a Sharpe ratio with the inverse normal. Adjustments, for sorted p-values `p_(1) <= ... <= p_(M)`:

| Method | Adjusted p-value | Controls |
|---|---|---|
| Bonferroni | `M p` | Chance of any false claim |
| Sidak | `1 - (1 - p)^M` | Same, for independent tests |
| Holm | running maximum of `(M - i + 1) p_(i)` | Same, more power |
| BH | running minimum from the end of `M p_(i) / i` | Expected share of false claims |
| BHY | BH times `c(M) = sum_{i=1..M} 1/i` | Same, under any dependence |

When only the winner is known (`check`, or `haircut --sharpe`), only Bonferroni and Sidak apply. With every version (`haircut --file`), BHY is the default, as Harvey, Liu and Zhu recommend. The paper's full method also models the other tests and corrects for autocorrelation; that part is not implemented.

### 2.5 Combinatorial purged cross-validation

The rows are cut into `N` groups in time order. For each of the `C(N, k)` ways to hold out `k` groups, the version with the best Sharpe ratio on the remaining rows is picked and its results on the held-out groups are recorded. Each group is held out in `C(N - 1, k - 1)` splits; its `p`-th appearance goes to path `p`, giving `C(N - 1, k - 1)` full-length out-of-sample paths. The defaults, `N = 6` and `k = 2`, give 15 splits and 5 paths.

Purging: if a result depends on the `h` rows after it (`--horizon h`), a training row within `h` rows of a held-out row, on either side, shares information with it and is removed. Embargo: a further `e` rows after each held-out group are removed (`--embargo e`). Unit tests check the removed windows exactly.

## 3. Validation

### 3.1 Against independent code

From `python studies/crosscheck.py` (needs `arch` and `statsmodels`, which luck-or-edge does not use; results in [studies/CROSSCHECK.md](../studies/CROSSCHECK.md)):

- Block length: on 300 AR(1) series with t(4) shocks, n from 20 to 3,000 and autocorrelation from -0.5 to 0.9, the largest difference from `arch.bootstrap.optimal_block_length` (arch 9.0.0, which follows Patton's reference code) is 1.4e-14.
- p-value adjustment: on 500 random sets of up to 60 p-values and five methods, the largest difference from `statsmodels.stats.multitest.multipletests` (0.15.0) is 2.2e-16.
- SPA: against `arch.bootstrap.SPA`, the p-values agree roughly, not exactly. Both studentize in every redraw, but arch uses a kernel variance and counts p-values without the `+1`. With one version at +0.1 and 19 at -0.2 (500 rows, 5,000 redraws), luck-or-edge gives consistent 0.0212 and upper (Reality Check) 0.2553; arch gives 0.0268 and 0.3588. arch's values were higher in all three cases tried.
- Romano-Wolf: the smallest adjusted p-value equals the Reality Check p-value in 50 of 50 random tables.

### 3.2 Against published numbers

- Harvey and Liu (2015), annual Sharpe ratio 0.75 over 20 years and 200 tests. The paper gives p = 0.0008, 0.15 after the correction and 0.32 after the haircut. `haircut_sharpe(0.75, 20, 200, "sidak")` gives 0.0008, 0.147 and 0.324. The paper's correction is `1 - (1 - p)^M`; Bonferroni gives 0.159 and 0.315.
- Harvey and Liu (2015), six p-values from 0.005 to 0.06. Bonferroni gives 0.0300, 0.0540, 0.0768, 0.0810, 0.2700, 0.3600 and Holm 0.0300, 0.0450, 0.0512, 0.0512, 0.0900, 0.0900, as in the paper. BHY makes 4 discoveries at 5%, Holm 2 and Bonferroni 1, as in the paper.
- The Deflated Sharpe Ratio still reproduces the worked example in Bailey and López de Prado (2014), as in 0.1.0.

### 3.3 Planted effects

Unit tests in `tests/test_extensions.py` plant known effects and check that each method finds them, for example: the stepdown names exactly the three versions given an edge among 20; 49 badly losing versions added to one real version leave the SPA consistent p-value unchanged while the Reality Check rises more than fivefold; purged cross-validation on pure noise gives a median path Sharpe ratio within 0.08 of zero, and with one strong version every split picks it. The test count went from 48 to 74, and the suite runs in under 4 seconds.

## 4. Size and power

All numbers in this section come from `python studies/power.py 2000`; the full tables are in [studies/POWER.md](../studies/POWER.md). Each cell is 2,000 simulated searches, with 1,000 bootstrap redraws per test. Sampling error is about 1.0 percentage point either way near 5% and up to 2.2 near 50%.

### 4.1 `check`: detection by Sharpe ratio, record length and tries

Design: a trader tries `M` versions. One has the true Sharpe ratio per trade shown; the other `M - 1` have no edge. Results are normal. The trader keeps the version with the best Sharpe ratio and runs `check` with `--tried M`. A cell is the share of searches where the verdict is "Holds up so far". The study uses the verdict rule directly (positive average, bootstrap p-value under 5%, Deflated Sharpe Ratio at least 95%) and confirms on the first 20 searches of every cell that `check_trades` gives the same verdict.

| True Sharpe per trade | Trades | 1 try | 10 tries | 100 tries |
|--:|--:|--:|--:|--:|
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

Findings:

- Size. With no edge anywhere, false alarms are 4.2% to 4.8% with one try and at most 0.8% with 10 or 100 tries. The test is conservative when many versions were tried: the Deflated Sharpe Ratio sets its bar at the expected best of the lucky tries plus a 95% margin, which is higher than the level the best of them exceeds only 5% of the time.
- Power. Every try raises the bar. A true Sharpe ratio of 0.2 per trade over 250 trades is recognized 92.8% of the time with one try, 46.2% with 10 and 13.9% with 100. Record length buys it back: with 1,000 trades the same edge is recognized 98.4% of the time after 100 tries.
- Small edges need long records. A Sharpe ratio of 0.05 per trade is recognized 45.1% of the time after 1,000 trades with one try, 5.4% with 10 tries and 0.4% with 100.
- Which version passed. When the edge is small, some passes kept a version without an edge that got lucky. With 10 tries and a Sharpe ratio of 0.05 per trade over 100 trades, 40% of passes kept the real version; at 0.2 over 250 trades, 99% did. POWER.md has the full table.

### 4.2 `compare`: Reality Check, SPA and Romano-Wolf

Design: 50 versions with normal results, all on file. "Finds" is the average share of the versions with an edge that the stepdown names at 5%. "Any false claim" is the share of searches where it names at least one version without an edge. The last column is the median, across searches, of the median path Sharpe ratio from purged cross-validation.

| Case | Periods | Reality Check | SPA | Romano-Wolf finds | Any false claim | Median path Sharpe |
|---|--:|--:|--:|--:|--:|--:|
| No version has an edge | 250 | 5.9% | 6.2% | | 5.9% | -0.007 |
| No version has an edge | 1,000 | 4.1% | 4.2% | | 4.1% | -0.005 |
| 1 version with Sharpe 0.2, 49 with none | 250 | 52.8% | 53.1% | 50.9% | 4.3% | 0.114 |
| 1 version with Sharpe 0.2, 49 with none | 1,000 | 100.0% | 100.0% | 100.0% | 4.6% | 0.199 |
| 1 version with Sharpe 0.2, 49 losing (Sharpe -0.2) | 250 | 52.4% | 78.5% | 52.4% | 0.0% | 0.202 |
| 1 version with Sharpe 0.2, 49 losing (Sharpe -0.2) | 1,000 | 100.0% | 100.0% | 100.0% | 0.0% | 0.199 |
| 5 versions with Sharpe 0.2, 45 with none | 250 | 96.9% | 97.0% | 52.4% | 4.3% | 0.190 |
| 5 versions with Sharpe 0.2, 45 with none | 1,000 | 100.0% | 100.0% | 99.9% | 4.6% | 0.196 |

Findings:

- Size. With no edge anywhere, the Reality Check and SPA pass 5.9% and 6.2% of searches at 250 periods, and 4.1% and 4.2% at 1,000. The 250-period figures are about two standard errors above 5%. The 0.1.0 study measured 4.7% for the Reality Check in the same setting with other random numbers.
- SPA adds power when many versions lose money. With one real version among 49 losing ones, SPA finds an edge in 78.5% of searches at 250 periods, against 52.4% for the Reality Check. When the other versions merely have no edge, the two agree (53.1% and 52.8%).
- Romano-Wolf names the right versions. The chance of naming at least one version without an edge stayed at or below 5.9% in every case, and at or below 4.6% whenever some version had an edge. With five real versions it named 52.4% of them at 250 periods and 99.9% at 1,000.
- Purged cross-validation is centered on zero for noise (median path Sharpe ratio -0.007 and -0.005) and near the true 0.2 when the search finds the real version. At 250 periods with 49 versions without an edge it gives 0.114, because some splits pick a lucky version instead.

### 4.3 Streaky results and the block length

No edge anywhere; each result follows the previous one with the autocorrelation shown; 250 rows. For `check` the rule is the verdict with one try; for `compare` it is the Reality Check on 50 versions.

| Autocorrelation | Versions | Default block (6) | Automatic block | Block 20 | Median automatic block |
|--:|--:|--:|--:|--:|--:|
| 0.2 | 1 | 6.1% | 6.4% | 6.9% | 2.6 |
| 0.2 | 50 | 7.0% | 9.6% | 6.6% | 3.0 |
| 0.4 | 1 | 7.4% | 7.3% | 8.5% | 5.0 |
| 0.4 | 50 | 10.2% | 10.9% | 7.7% | 5.3 |

Findings:

- Streaky results remain the weak spot, and it grows with the streaks: at autocorrelation 0.4, false alarms are 7.4% for `check` and 10.2% for `compare` with the default block.
- The automatic block length does not fix this. At 250 rows it chooses shorter blocks than the default (median 2.6 to 5.3 against 6), and false alarms are the same or higher. The rule minimizes the error of the bootstrap variance estimate; it does not target a 5% false alarm rate.
- Longer blocks help `compare` with strong streaks (10.2% to 7.7% at block 20) but hurt `check` (7.4% to 8.5%), where 250 rows hold only about 12 blocks of 20. No single setting brings every case under 5%.
- The default therefore stays the cube root of the rows. `--block auto` is offered for users who want a data-driven choice, with this caveat documented.

## 5. Limitations

- Streaky results can push false alarms above 5%, to about 10% for `compare` at autocorrelation 0.4 over 250 rows (section 4.3). Neither `--block auto` nor a long block fixes every case.
- The Reality Check and SPA ran slightly above 5% with no edge at 250 periods in this study (5.9% and 6.2%); at 1,000 periods they were under.
- SPA and Romano-Wolf rely on large-sample theory. With few periods, or a few huge outliers, the 5% guarantees are approximate.
- The Harvey and Liu haircut in `check` uses Bonferroni on the winner alone. It ignores how related the tries were and does not apply the paper's correction for autocorrelation, so it is cautious for many similar tries.
- Purged cross-validation with the defaults gives 5 paths, a small sample. The median path Sharpe ratio is a summary, not a test, and it is not used in the verdict.
- The power study uses independent normal versions. Real searches have related versions and fat tails; the 0.1.0 study (studies/RESULTS.md) covers fat tails, rare big losses and related versions for false alarms, but not for power.
- None of these tests can detect look-ahead bias, fills that would not happen, or a market that changes.

## 6. Reproducing the results

| Result | Command | Time on 2 cores |
|---|---|---|
| Unit tests | `python -m unittest discover -s tests` | about 4 seconds |
| [studies/CROSSCHECK.md](../studies/CROSSCHECK.md) | `pip install arch statsmodels`, then `python studies/crosscheck.py` | about 20 seconds |
| [studies/POWER.md](../studies/POWER.md) | `python studies/power.py 2000` | about 12 minutes |
| [studies/RESULTS.md](../studies/RESULTS.md) (from 0.1.0) | `python studies/calibration.py 2000` | about 10 minutes |
| Example outputs in the README | the commands shown there, run from the repository folder | seconds |

## References

- Bailey, D. and López de Prado, M. (2012). The Sharpe Ratio Efficient Frontier. *Journal of Risk*.
- Bailey, D. and López de Prado, M. (2014). The Deflated Sharpe Ratio. *Journal of Portfolio Management*.
- Benjamini, Y. and Yekutieli, D. (2001). The Control of the False Discovery Rate in Multiple Testing under Dependency. *Annals of Statistics*.
- Hansen, P. (2005). A Test for Superior Predictive Ability. *Journal of Business and Economic Statistics*.
- Harvey, C. and Liu, Y. (2015). Backtesting. *Journal of Portfolio Management*.
- Harvey, C., Liu, Y. and Zhu, H. (2016). ... and the Cross-Section of Expected Returns. *Review of Financial Studies*.
- López de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley.
- Patton, A., Politis, D. and White, H. (2009). Correction to "Automatic Block-Length Selection for the Dependent Bootstrap". *Econometric Reviews*.
- Politis, D. and White, H. (2004). Automatic Block-Length Selection for the Dependent Bootstrap. *Econometric Reviews*.
- Romano, J. and Wolf, M. (2005). Stepwise Multiple Testing as Formalized Data Snooping. *Econometrica*.
- Romano, J. and Wolf, M. (2016). Efficient Computation of Adjusted p-Values for Resampling-Based Stepdown Multiple Testing. *Statistics and Probability Letters*.
- White, H. (2000). A Reality Check for Data Snooping. *Econometrica*.
