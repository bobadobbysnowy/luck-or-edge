"""How often does the tool find an edge that is really there?

Three studies, all on simulated strategies whose true edge is known:

1. Size and power of `check`, by true Sharpe ratio, number of trades and number of
   versions tried. One version has the edge, the others have none, and the trader
   keeps whichever looks best.
2. With every version on file: White's Reality Check, Hansen's SPA test and the
   Romano-Wolf stepdown side by side, plus purged cross-validation.
3. Streaky results with the default and the automatic block length.

Writes POWER.md next to this file. Takes about 12 minutes on 2 cores.
"""

import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from luck_or_edge.bootstrap import optimal_block
from luck_or_edge.multiple import spa_and_stepdown
from luck_or_edge.purged import purged_cv
from luck_or_edge.report import HOLDS, check_trades
from luck_or_edge.resample import mean_test
from luck_or_edge.sharpe import deflated_sharpe, moments
from luck_or_edge.versions import sharpes

SAMPLES = 1000
SHARPES = (0.0, 0.05, 0.1, 0.2, 0.3)
LENGTHS = (100, 250, 1000)
TRIES = (1, 10, 100)
CONFIRM = 20  # runs per cell checked against the full check_trades


def holds(x, tried, seed, block=None):
    """The rule behind the verdict "Holds up so far" in check_trades, without the extras.

    The verdict is HOLDS exactly when the average is positive, the bootstrap p-value
    is under 5% and the deflated Sharpe ratio is at least 95%. Warnings never fail.
    """
    if x.mean() <= 0:
        return False
    if mean_test(x, samples=SAMPLES, block=block, seed=seed).p_value >= 0.05:
        return False
    return deflated_sharpe(moments(x), tried) >= 0.95


def power_cell(edge, trades, tried, repeats, seed):
    """Share of searches where check says it holds up, and where the pass kept the real version."""
    rng = np.random.default_rng(seed)
    passed = kept_real = 0
    for i in range(repeats):
        table = rng.normal(0, 1, (trades, tried))
        table[:, 0] += edge
        best = int(sharpes(table).argmax())
        verdict = holds(table[:, best], tried, seed=i)
        if i < CONFIRM:
            full = check_trades(table[:, best], tried, samples=SAMPLES, seed=i).verdict == HOLDS
            assert full == verdict, "the shortcut rule disagrees with check_trades"
        passed += verdict
        kept_real += verdict and best == 0
    return passed / repeats, (kept_real / passed if passed else None)


CASES = {
    "none": "No version has an edge",
    "one": "1 version with Sharpe 0.2, 49 with none",
    "one_bad": "1 version with Sharpe 0.2, 49 losing (Sharpe -0.2)",
    "five": "5 versions with Sharpe 0.2, 45 with none",
}


def versions_cell(case, rows, repeats, seed):
    rng = np.random.default_rng(seed)
    table_edge = {"none": [], "one": [0], "one_bad": [0], "five": [0, 1, 2, 3, 4]}[case]
    rc = spa = any_false = 0
    found, medians = [], []
    for i in range(repeats):
        x = rng.normal(0, 1, (rows, 50))
        if case == "one_bad":
            x[:, 1:] -= 0.2
        x[:, table_edge] += 0.2
        superior, stepdown = spa_and_stepdown(x, samples=SAMPLES, seed=i)
        # With the same redraws the upper SPA p-value is the Reality Check p-value.
        rc += superior.upper < 0.05
        spa += superior.consistent < 0.05
        real = set(stepdown.real)
        any_false += bool(real - set(table_edge))
        if table_edge:
            found.append(len(real & set(table_edge)) / len(table_edge))
        medians.append(purged_cv(x).median_sharpe)
    return (rc / repeats, spa / repeats, float(np.mean(found)) if found else None,
            any_false / repeats, float(np.median(medians)))


def streaky(rng, shape, phi):
    noise = rng.normal(size=shape)
    out = np.empty(shape)
    out[0] = noise[0]
    for i in range(1, shape[0]):
        out[i] = phi * out[i - 1] + math.sqrt(1 - phi ** 2) * noise[i]
    return out


def streak_cell(phi, rows, versions, repeats, seed):
    """False alarms with no edge: default block, automatic block, and a long block of 20."""
    rng = np.random.default_rng(seed)
    alarms = np.zeros(3)
    blocks = []
    for i in range(repeats):
        x = streaky(rng, (rows, versions), phi)
        for j, block in enumerate((None, "auto", 20.0)):
            if versions == 1:
                alarms[j] += holds(x[:, 0], 1, seed=i, block=block)
            else:
                alarms[j] += spa_and_stepdown(x, samples=SAMPLES, seed=i, block=block)[0].upper < 0.05
        blocks.append(optimal_block(x[:, 0] if versions == 1 else x))
    return (*(alarms / repeats), float(np.median(blocks)))


def main(repeats=2000):
    with ProcessPoolExecutor() as pool:
        write(pool, repeats)


def write(pool, repeats):
    lines = ["# How often is a real edge found?", "",
             f"Made by `python studies/power.py {repeats}`. Each cell is {repeats:,} simulated searches. "
             f"Bootstraps use {SAMPLES:,} redraws. Sampling error is about "
             f"{1.96 * math.sqrt(0.05 * 0.95 / repeats):.1%} either way near 5% and up to "
             f"{1.96 * 0.5 / math.sqrt(repeats):.1%} near 50%.", ""]

    def row(*cells):
        lines.append("| " + " | ".join(cells) + " |")
        print(lines[-1], flush=True)

    # 1. check
    lines += ["## `check`: size and power", "",
              "One version has the true Sharpe ratio per trade shown; the other versions tried have "
              "no edge. Results are normal. The trader keeps the version with the best Sharpe ratio "
              "and runs `check` with the true number of tries. Each cell is the share of searches "
              "where `check` says \"Holds up so far\". The first rows, with no edge anywhere, are "
              "false alarms and should be 5% or less. The rest is power: higher is better.", ""]
    row("True Sharpe per trade", "Trades", *[f"{m} {'try' if m == 1 else 'tries'}" for m in TRIES])
    row("--:", "--:", *["--:"] * len(TRIES))
    grid = [(s, n, m) for s in SHARPES for n in LENGTHS for m in TRIES]
    jobs = {key: pool.submit(power_cell, *key, repeats, seed) for seed, key in enumerate(grid, start=300)}
    kept = {}
    for s in SHARPES:
        for n in LENGTHS:
            cells = []
            for m in TRIES:
                rate, real = jobs[(s, n, m)].result()
                cells.append(f"{rate:.1%}")
                kept[(s, n, m)] = real
            row(f"{s:g}", f"{n:,}", *cells)

    lines += ["", "Of the passes with an edge present and more than one try, the share that kept "
              "the version with the edge (blank where there were fewer than 20 passes):", ""]
    row("True Sharpe per trade", "Trades", *[f"{m} tries" for m in TRIES[1:]])
    row("--:", "--:", *["--:"] * (len(TRIES) - 1))
    for s in SHARPES[1:]:
        for n in LENGTHS:
            cells = []
            for m in TRIES[1:]:
                rate, _ = jobs[(s, n, m)].result()
                real = kept[(s, n, m)]
                cells.append("" if real is None or rate * repeats < 20 else f"{real:.0%}")
            row(f"{s:g}", f"{n:,}", *cells)

    # 2. compare
    lines += ["", "## `compare`: which versions are real", "",
              "50 versions with normal results, all on file. \"Reality Check\" and \"SPA\" are the "
              "share of searches with a p-value under 5%. \"Romano-Wolf finds\" is the average share "
              "of the versions with an edge that the stepdown names at 5%. \"Any false claim\" is the "
              "share of searches where it names at least one version without an edge, which it "
              "holds to 5%. The last column is the median Sharpe ratio of the purged "
              "cross-validation paths (6 groups, 2 held out).", ""]
    row("Case", "Periods", "Reality Check", "SPA", "Romano-Wolf finds", "Any false claim", "Median path Sharpe")
    row("---", "--:", "--:", "--:", "--:", "--:", "--:")
    cases = [(case, rows) for case in CASES for rows in (250, 1000)]
    jobs = [pool.submit(versions_cell, case, rows, repeats, seed) for seed, (case, rows) in enumerate(cases, start=500)]
    for (case, rows), job in zip(cases, jobs):
        rc, spa, found, false, median = job.result()
        row(CASES[case], f"{rows:,}", f"{rc:.1%}", f"{spa:.1%}", "" if found is None else f"{found:.1%}",
            f"{false:.1%}", f"{median:.3f}")

    # 3. streaks
    lines += ["", "## Streaky results and the block length", "",
              "No edge anywhere. Each result follows the previous one with the autocorrelation shown. "
              "False alarms with the default average block (the cube root of the rows, 6 for 250), "
              "with `--block auto` and with `--block 20`. 250 rows. For `check` the rule is the verdict "
              "with one try; for `compare` it is the Reality Check on 50 versions. The target is 5% or less.", ""]
    row("Autocorrelation", "Versions", "Default block", "Automatic block", "Block 20", "Median automatic block")
    row("--:", "--:", "--:", "--:", "--:", "--:")
    streaks = [(phi, versions) for phi in (0.2, 0.4) for versions in (1, 50)]
    jobs = [pool.submit(streak_cell, phi, 250, versions, repeats, seed) for seed, (phi, versions) in enumerate(streaks, start=700)]
    for (phi, versions), job in zip(streaks, jobs):
        default, auto, long, block = job.result()
        row(f"{phi:g}", f"{versions}", f"{default:.1%}", f"{auto:.1%}", f"{long:.1%}", f"{block:.1f}")
    Path(__file__).with_name("POWER.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 2000)
