"""Checks the new methods against independent code and published numbers.

Needs two packages that luck-or-edge itself does not use:

    pip install arch statsmodels

Writes CROSSCHECK.md next to this file. Takes about a minute.
"""

from pathlib import Path

import numpy as np

from luck_or_edge.bootstrap import optimal_block
from luck_or_edge.multiple import adjust_p_values, haircut_sharpe, romano_wolf, spa_test
from luck_or_edge.versions import reality_check


def ar_series(rng, n, phi):
    shocks = rng.standard_t(4, size=n)
    out = np.empty(n)
    out[0] = shocks[0]
    for i in range(1, n):
        out[i] = phi * out[i - 1] + shocks[i]
    return out


def main():
    import arch
    import statsmodels
    from arch.bootstrap import SPA, optimal_block_length
    from statsmodels.stats.multitest import multipletests

    lines = ["# Cross-checks", "",
             f"Made by `python studies/crosscheck.py` with arch {arch.__version__} and "
             f"statsmodels {statsmodels.__version__}.", ""]

    # Block length against arch, which follows Patton's reference code.
    rng = np.random.default_rng(11)
    worst, count = 0.0, 0
    for _ in range(300):
        n = int(rng.integers(20, 3000))
        x = ar_series(rng, n, rng.uniform(-0.5, 0.9))
        theirs = float(optimal_block_length(x)["stationary"].iloc[0])
        worst = max(worst, abs(max(theirs, 1.0) - optimal_block(x)))
        count += 1
    lines += ["## Block length", "",
              f"{count} AR(1) series with t(4) shocks, n from 20 to 3,000 and autocorrelation from -0.5 to 0.9. "
              f"Largest difference from `arch.bootstrap.optimal_block_length`, after raising its values below 1 "
              f"to 1 as luck-or-edge does: {worst:.1e}.", ""]

    # p-value adjustment against statsmodels.
    rng = np.random.default_rng(12)
    names = {"bonferroni": "bonferroni", "sidak": "sidak", "holm": "holm", "bh": "fdr_bh", "bhy": "fdr_by"}
    worst = 0.0
    for _ in range(500):
        p = rng.uniform(0, 1, size=int(rng.integers(1, 60))) ** 3
        for ours, theirs in names.items():
            worst = max(worst, float(np.max(np.abs(adjust_p_values(p, ours) - multipletests(p, method=theirs)[1]))))
    lines += ["## p-value adjustment", "",
              f"500 random sets of up to 60 p-values, five methods each. Largest difference from "
              f"`statsmodels.stats.multitest.multipletests`: {worst:.1e}.", ""]

    # Published numbers.
    cut = haircut_sharpe(0.75, 20, 200, "sidak")
    bonferroni = haircut_sharpe(0.75, 20, 200)
    p = [0.005, 0.009, 0.0128, 0.0135, 0.045, 0.06]
    lines += ["## Harvey and Liu (2015), worked examples", "",
              "Annual Sharpe ratio 0.75 over 20 years, 200 tests. The paper gives p = 0.0008, "
              "0.15 after the correction, and 0.32 after the haircut.", "",
              f"- Sidak: p = {cut.p_value:.4f}, {cut.adjusted_p:.3f} after the correction, {cut.adjusted:.3f} after the haircut.",
              f"- Bonferroni: p = {bonferroni.p_value:.4f}, {bonferroni.adjusted_p:.3f} after the correction, "
              f"{bonferroni.adjusted:.3f} after the haircut.", "",
              "Six p-values, 0.005 to 0.06. The paper finds 1 discovery at 5% with Bonferroni, 2 with Holm and 4 with BHY.", ""]
    for method in ("bonferroni", "holm", "bhy"):
        adjusted = adjust_p_values(p, method)
        lines.append(f"- {method}: {', '.join(f'{v:.4f}' for v in adjusted)}; "
                     f"{int(np.sum(adjusted <= 0.05))} at 5%.")
    lines.append("")

    # SPA against arch.
    lines += ["## Hansen's SPA test against arch", "",
              "Both studentize in every redraw. arch uses a kernel variance that matches the bootstrap; "
              "luck-or-edge uses the plain variance of each redraw, as its Reality Check does, and counts "
              "p-values as (1 + hits) / (redraws + 1). The redraws differ, so the values agree only roughly. "
              "500 rows, 20 versions, average block 5, 5,000 redraws.", "",
              "| Case | luck-or-edge lower, consistent, upper | arch lower, consistent, upper | Reality Check |",
              "| --- | --: | --: | --: |"]
    rng = np.random.default_rng(1)
    cases = [("No edge", lambda x: x),
             ("One version +0.15", lambda x: x + np.eye(1, 20, 3) * 0.15),
             ("One version +0.1, 19 at -0.2", lambda x: x + np.r_[-0.2 * np.ones(19), 0.1])]
    for name, shape in cases:
        x = shape(rng.standard_normal((500, 20)))
        ours = spa_test(x, samples=5000, block=5, seed=2)
        rc = reality_check(x, samples=5000, block=5, seed=2)
        theirs = SPA(np.zeros(500), -x, block_size=5, reps=5000, bootstrap="stationary",
                     studentize=True, nested=False, seed=3)
        theirs.compute()
        values = [float(v) for v in theirs.pvalues]
        lines.append(f"| {name} | {ours.lower:.4f}, {ours.consistent:.4f}, {ours.upper:.4f} | "
                     f"{values[0]:.4f}, {values[1]:.4f}, {values[2]:.4f} | {rc:.4f} |")
    lines.append("")

    # Romano-Wolf first step.
    rng = np.random.default_rng(7)
    same = 0
    for i in range(50):
        x = rng.standard_normal((250, 10)) + rng.uniform(-0.1, 0.2, 10)
        same += romano_wolf(x, samples=999, seed=i).p_values.min() == reality_check(x, samples=999, seed=i)
    lines += ["## Romano-Wolf first step", "",
              f"With the same redraws, the smallest adjusted p-value equals the Reality Check p-value in {same} of 50 random tables.", ""]

    Path(__file__).with_name("CROSSCHECK.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
