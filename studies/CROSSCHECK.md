# Cross-checks

Made by `python studies/crosscheck.py` with arch 9.0.0 and statsmodels 0.15.0.

## Block length

300 AR(1) series with t(4) shocks, n from 20 to 3,000 and autocorrelation from -0.5 to 0.9. Largest difference from `arch.bootstrap.optimal_block_length`, after raising its values below 1 to 1 as luck-or-edge does: 1.4e-14.

## p-value adjustment

500 random sets of up to 60 p-values, five methods each. Largest difference from `statsmodels.stats.multitest.multipletests`: 2.2e-16.

## Harvey and Liu (2015), worked examples

Annual Sharpe ratio 0.75 over 20 years, 200 tests. The paper gives p = 0.0008, 0.15 after the correction, and 0.32 after the haircut.

- Sidak: p = 0.0008, 0.147 after the correction, 0.324 after the haircut.
- Bonferroni: p = 0.0008, 0.159 after the correction, 0.315 after the haircut.

Six p-values, 0.005 to 0.06. The paper finds 1 discovery at 5% with Bonferroni, 2 with Holm and 4 with BHY.

- bonferroni: 0.0300, 0.0540, 0.0768, 0.0810, 0.2700, 0.3600; 1 at 5%.
- holm: 0.0300, 0.0450, 0.0512, 0.0512, 0.0900, 0.0900; 2 at 5%.
- bhy: 0.0496, 0.0496, 0.0496, 0.0496, 0.1323, 0.1470; 4 at 5%.

## Hansen's SPA test against arch

Both studentize in every redraw. arch uses a kernel variance that matches the bootstrap; luck-or-edge uses the plain variance of each redraw, as its Reality Check does, and counts p-values as (1 + hits) / (redraws + 1). The redraws differ, so the values agree only roughly. 500 rows, 20 versions, average block 5, 5,000 redraws.

| Case | luck-or-edge lower, consistent, upper | arch lower, consistent, upper | Reality Check |
| --- | --: | --: | --: |
| No edge | 0.1686, 0.3541, 0.3719 | 0.2038, 0.3948, 0.4070 | 0.3719 |
| One version +0.15 | 0.0280, 0.0658, 0.0658 | 0.0384, 0.0758, 0.0758 | 0.0658 |
| One version +0.1, 19 at -0.2 | 0.0212, 0.0212, 0.2553 | 0.0268, 0.0268, 0.3588 | 0.2553 |

## Romano-Wolf first step

With the same redraws, the smallest adjusted p-value equals the Reality Check p-value in 50 of 50 random tables.
