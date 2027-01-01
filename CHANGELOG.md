# Changelog

## 0.2.0

- `compare` names which versions beat luck, using the Romano-Wolf stepdown with the chance of any false claim held to 5%.
- `compare` reports Hansen's SPA p-value next to the Reality Check. It sets clearly losing versions aside, so they cannot hide a good one.
- `compare` runs combinatorial purged cross-validation and reports the median Sharpe ratio of the out-of-sample paths. `--horizon` and `--embargo` purge training rows that overlap held-out rows.
- `check` reports the Sharpe ratio after the Harvey and Liu haircut for the number of tries, and the trades needed for 95% confidence.
- New `haircut` command: Bonferroni or Sidak for one Sharpe ratio, or Holm, BH and BHY across every version in a file.
- `--block auto` chooses the bootstrap block length from the data (Politis and White, with the Patton correction). The default is unchanged.
- New Python functions: `spa_test`, `romano_wolf`, `spa_and_stepdown`, `adjust_p_values`, `haircut_sharpe`, `haircut_sharpes`, `purged_cv`, `purged_splits` and `optimal_block`.
- New study, `studies/power.py`, on how often real edges are found. Results in `studies/POWER.md` and [docs/technical-report.md](docs/technical-report.md).
- Existing functions, defaults and verdicts are unchanged.

## 0.1.0

- First release: `check`, `compare`, `size`, `breakeven` and `odds`.
