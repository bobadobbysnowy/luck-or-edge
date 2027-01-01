# Methods

What each test does, what it assumes, and where it can mislead you. All Sharpe ratios are per trade (or per row), not annualized.

## The question

If you test 200 versions of a strategy that has no edge, the best one will still look good. Any test that ignores the other 199 is answering the wrong question. So `check` will not run until you say how many versions you tried.

## `check`: one list of trades

### Better than chance, if this was your only try

A bootstrap test of the average trade. The results are shifted so their average is zero, then drawn again 5,000 times. The p-value is the share of those redraws with an average at least as good as yours.

Trades are drawn in blocks of random length (the stationary bootstrap of Politis and Romano, 1994), so winning and losing streaks survive. The average block length is the cube root of the number of trades unless you set `--block`. `--block auto` chooses it from the data instead (see "Block length" below).

### Still good after trying N versions

The Deflated Sharpe Ratio of Bailey and López de Prado (2014).

The Sharpe ratio you would expect from the best of N strategies with no edge is

```
SR0 = sqrt(V) * [ (1 - g) * z(1 - 1/N) + g * z(1 - 1/(N*e)) ]
```

where `z` is the inverse of the normal distribution, `g` is 0.5772 (the Euler-Mascheroni constant) and `V` is the variance of the Sharpe ratios across the versions. The confidence that luck does not explain your result is then

```
DSR = Phi( (SR - SR0) * sqrt(n - 1) / sqrt(1 - skew*SR + (kurtosis - 1)/4 * SR^2) )
```

This is one minus a p-value. It is **not** the probability that your edge is real, which would also depend on how likely an edge was before you looked.

The bottom part widens the error when returns have fat tails or rare big losses.

Assumptions to know about:

- **V is usually unknown**, because most people keep only the winner. The tool then uses `1/(n - 1)`, the spread that pure noise gives. If your versions differ more than that, the true bar is higher. From Python you can pass the real value as `sharpe_variance`.
- **N counts independent tries.** Fifty small variations on one idea are fewer than fifty independent tries, so entering 50 is strict. That is the safer direction to be wrong in.
- **N must include everything**: markets, timeframes, filters, and ideas you dropped early. This is the easiest place to fool yourself.
- It assumes one trade does not predict the next. The bootstrap test above covers streaks, which is one reason both must pass.

"Trades needed" is the number of trades at which the DSR would reach 95% if future trades look like past ones. The best of many tries usually does worse later, so treat it as a minimum.

### Sharpe ratio after a haircut

The report also shows the Sharpe ratio after the haircut of Harvey and Liu (2015). The t-statistic `SR * sqrt(n)` gives a two-sided p-value, the p-value is multiplied by the number of tries (Bonferroni), and the result is turned back into a Sharpe ratio. It answers a different question from the DSR: how large an edge the data still support once every try is counted. Bonferroni assumes nothing about how the tries relate, so for many similar tries it is cautious.

### Not carried by a few trades

Removes the best 5% of trades and checks the total is still positive. This is a warning and not a failure, because trend-following strategies do earn most of their money from a few trades.

### Works in both halves

Splits the trades in two by time. Also only a warning: a real but modest edge can lose money over half of a short record.

### Drawdowns

The same block redraws give a spread of worst drawdowns. The backtest shows one draw from it, and an optimized backtest usually shows a mild one. These numbers assume the backtest itself is right.

## `compare`: every version on file

One column per version, one row per period, all covering the same periods. This is better than `check`, because the versions' real similarity is in the data and nobody has to guess N.

### Better than the best of N lucky versions

White's Reality Check (2000) on t-statistics. Rows are redrawn in blocks, all versions together. For each redraw, every version's average is shifted to zero edge, and the best t-statistic is recorded. The p-value is the share of redraws whose best beats your best.

The spread is measured again inside every redraw. An earlier draft measured it once, on the original data. For strategies with rare big losses that version called noise an edge about 40% of the time, because the "best" of them was the one that had dodged its losses. The study in [`studies/`](../studies) is what caught it.

### Picking the winner works

The probability of backtest overfitting (PBO) of Bailey, Borwein, López de Prado and Zhu (2017). The rows are cut into 16 blocks. For each of the 12,870 ways to choose 8 of them, the best version on those 8 is ranked on the other 8. PBO is how often that winner lands in the bottom half. With no edge it sits near 50%.

The 20% and 50% limits used here are rules of thumb, not part of the paper.

### Survives walk-forward

The rows are cut into six pieces. Starting from the second, the best version on all earlier rows is chosen, then its results on the next piece are recorded. Only past rows are ever used to choose. A few steps is a small sample, so this is a warning and not a failure.

### Which versions are real

The Reality Check answers whether the best version beats luck. Two further tests run on the same redraws.

Hansen's test for superior predictive ability (SPA, 2005) asks the same question, but first sets aside versions that are clearly worse than zero: those whose average is more than `sqrt(2 log log n)` standard errors below zero. The Reality Check treats every version as if its true average could be zero, so a search with many losing versions makes it too cautious. The report shows Hansen's consistent p-value. With the same redraws, Hansen's upper p-value is exactly the Reality Check.

The stepdown test of Romano and Wolf (2005) names the versions that beat luck, with the chance of naming even one version without an edge held to 5%. Its first step is the Reality Check. Each later step drops the versions already named and tests the rest against a smaller set, so a second real version is not held back by the first. Adjusted p-values follow Romano and Wolf (2016). Like the Reality Check, both tests measure the spread again in every redraw.

### Purged cross-validation

Combinatorial purged cross-validation (López de Prado, 2018). The rows are cut into 6 groups. For each of the 15 ways to hold out 2 of them, the best version on the other 4 is traded on the 2 held out. The held-out results join into 5 complete backtest paths, each covering every row once. The report shows the median Sharpe ratio of the paths and how many lose money.

When one result depends on later rows, such as a trade held for several days, rows near a held-out group share information with it. `--horizon` removes training rows that close to held-out rows, on both sides. `--embargo` removes a further stretch after each held-out group.

### Block length

The bootstrap needs an average block length. Too short and streaks are cut up; too long and there are few distinct redraws. `--block auto` uses the rule of Politis and White (2004) with the correction of Patton, Politis and White (2009): it finds where the autocorrelations stop being significant, then picks the length that balances bias and variance for the average. It is checked against Patton's reference code as implemented in the `arch` package. It targets an accurate spread, not an exact 5% false alarm rate; [technical-report.md](technical-report.md) shows what that means for streaky results.

## `haircut`: correcting a Sharpe ratio for many tries

With `--sharpe`, `--periods` and `--tries`, prints the Bonferroni haircut above, or the Sidak version with `--method sidak`, which assumes independent tries. With `--file`, takes every version and adjusts all of their p-values together: Holm controls the chance of any false claim, and BHY (Benjamini and Yekutieli, 2001) the expected share of false claims among the claims, allowing for versions that are related. Harvey, Liu and Zhu (2016) recommend BHY, which is the default.

## `odds`: passing a funded-account evaluation

Plays the account 10,000 times by drawing trades independently, and counts how often it reaches the target before the loss floor. It does not model open profit, consistency rules, or losing streaks that cluster. For accounts whose floor follows open profit, true odds are worse than shown.

## What none of this can detect

- **A backtest that saw the future**, such as using a bar's close to enter at its open.
- **Fills you would not get**, or commission and slippage left out. Use `--cost` to test how much the edge can absorb.
- **A market that changes.** All of these tests assume the future resembles the past.

A pass means chance is an unlikely explanation. It does not mean the strategy will make money.

## References

- Politis, D. and Romano, J. (1994). The Stationary Bootstrap. *Journal of the American Statistical Association*.
- White, H. (2000). A Reality Check for Data Snooping. *Econometrica*.
- Bailey, D. and López de Prado, M. (2012). The Sharpe Ratio Efficient Frontier. *Journal of Risk*.
- Bailey, D. and López de Prado, M. (2014). [The Deflated Sharpe Ratio](https://papers.ssrn.com/abstract=2460551). *Journal of Portfolio Management*.
- Bailey, D., Borwein, J., López de Prado, M. and Zhu, Q. (2017). [The Probability of Backtest Overfitting](https://papers.ssrn.com/abstract=2326253). *Journal of Computational Finance*.
- Benjamini, Y. and Yekutieli, D. (2001). The Control of the False Discovery Rate in Multiple Testing under Dependency. *Annals of Statistics*.
- Hansen, P. (2005). A Test for Superior Predictive Ability. *Journal of Business and Economic Statistics*.
- Harvey, C. and Liu, Y. (2015). Backtesting. *Journal of Portfolio Management*.
- Harvey, C., Liu, Y. and Zhu, H. (2016). ... and the Cross-Section of Expected Returns. *Review of Financial Studies*.
- Holm, S. (1979). A Simple Sequentially Rejective Multiple Test Procedure. *Scandinavian Journal of Statistics*.
- López de Prado, M. (2018). *Advances in Financial Machine Learning*, chapters 7 and 12. Wiley.
- Patton, A., Politis, D. and White, H. (2009). Correction to "Automatic Block-Length Selection for the Dependent Bootstrap". *Econometric Reviews*.
- Politis, D. and White, H. (2004). Automatic Block-Length Selection for the Dependent Bootstrap. *Econometric Reviews*.
- Romano, J. and Wolf, M. (2005). Stepwise Multiple Testing as Formalized Data Snooping. *Econometrica*.
- Romano, J. and Wolf, M. (2016). Efficient Computation of Adjusted p-Values for Resampling-Based Stepdown Multiple Testing. *Statistics and Probability Letters*.
