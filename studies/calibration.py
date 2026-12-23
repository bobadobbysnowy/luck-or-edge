"""How often does the tool get it wrong?

Builds strategies whose true edge is known, picks the best version the way a
trader would, and counts the verdicts. Writes RESULTS.md next to this file.
Takes about 10 minutes on 2 cores.
"""

import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from luck_or_edge.report import HOLDS, check_trades
from luck_or_edge.versions import backtest_overfitting, reality_check, sharpes

TRADES = 250
SAMPLES = 1000


def symmetric(rng, shape, edge):
    return rng.normal(edge, 1, shape)


def lottery(rng, shape, edge):
    """Many small losses and rare big wins: strong positive skew."""
    wins = rng.random(shape) < 0.1
    raw = np.where(wins, 9.0, -1.0) + rng.normal(0, 0.3, shape)
    return raw / math.sqrt(9.09) + edge


def penny_picker(rng, shape, edge):
    """Many small wins and rare big losses: strong negative skew."""
    return -lottery(rng, shape, 0) + edge


def alike(rng, shape, edge):
    """Versions that mostly take the same trades (correlation 0.8)."""
    rows, columns = shape
    shared = rng.normal(size=(rows, 1))
    return math.sqrt(0.8) * shared + math.sqrt(0.2) * rng.normal(size=shape) + edge


def streaky(rng, shape, edge):
    """Results that follow the previous result (autocorrelation 0.2)."""
    noise = rng.normal(size=shape)
    out = np.empty(shape)
    out[0] = noise[0]
    for i in range(1, shape[0]):
        out[i] = 0.2 * out[i - 1] + math.sqrt(1 - 0.04) * noise[i]
    return out + edge


def looks_good(x):
    """The usual shortcut: a t-statistic above 1.645 on the version you kept."""
    return x.mean() / x.std(ddof=1) * math.sqrt(x.size) > 1.645


def run(kind, versions, edge, repeats, seed):
    """Share of runs called good, by the shortcut and by the tool."""
    rng = np.random.default_rng(seed)
    shortcut = tool = 0
    for i in range(repeats):
        table = kind(rng, (TRADES, versions), edge)
        kept = table[:, sharpes(table).argmax()]
        shortcut += looks_good(kept)
        tool += check_trades(kept, tried=versions, samples=SAMPLES, seed=i).verdict == HOLDS
    return shortcut / repeats, tool / repeats


def run_table(kind, versions, edge, repeats, seed):
    """Same idea with every version on file: Reality Check and overfitting probability."""
    rng = np.random.default_rng(seed)
    passed, overfit = 0, []
    for i in range(repeats):
        table = kind(rng, (TRADES, versions), 0.0)
        table[:, 0] += edge
        passed += reality_check(table, samples=SAMPLES, seed=i) < 0.05
        overfit.append(backtest_overfitting(table, blocks=10).probability)
    return passed / repeats, float(np.median(overfit))


def main(repeats=2000):
    with ProcessPoolExecutor() as pool:
        write(pool, repeats)


def write(pool, repeats):
    lines = ["# How often does the tool get it wrong?", "",
             f"Made by `python studies/calibration.py {repeats}`. Each row is {repeats:,} simulated searches of "
             f"{TRADES} trades. Sampling error is about {1.96 * math.sqrt(0.05 * 0.95 / repeats):.1%} either way near 5%, "
             f"and up to {1.96 * 0.5 / math.sqrt(repeats):.1%} near 50%.", ""]

    def row(*cells):
        lines.append("| " + " | ".join(cells) + " |")
        print(lines[-1], flush=True)

    lines += ["## No edge at all: how often is luck called an edge?", "",
              "\"Shortcut\" means calling the best version good when its t-statistic is above 1.645, "
              "which ignores how many were tried. Lower is better. The target is 5% or less.", ""]
    row("Results", "Versions tried", "Shortcut fooled", "`check` fooled")
    row("---", "--:", "--:", "--:")
    cases = [("Normal", symmetric, n) for n in (1, 10, 50, 200)]
    cases += [("Rare big wins", lottery, n) for n in (1, 50)]
    cases += [("Rare big losses", penny_picker, n) for n in (1, 50)]
    cases += [("Versions 0.8 correlated", alike, 50)]
    cases += [("Streaky (autocorrelation 0.2)", streaky, n) for n in (1, 50)]
    jobs = [pool.submit(run, kind, versions, 0.0, repeats, seed)
            for seed, (_, kind, versions) in enumerate(cases)]
    for (name, _, versions), job in zip(cases, jobs):
        naive, tool = job.result()
        row(name, f"{versions}", f"{naive:.1%}", f"{tool:.1%}")

    lines += ["", "## A real edge: how often is it recognized?", "",
              "Every version has the same true Sharpe ratio per trade. Higher is better.", ""]
    row("True Sharpe per trade", "Versions tried", "`check` says it holds up")
    row("--:", "--:", "--:")
    edges = [(0.1, 1), (0.2, 1), (0.1, 50), (0.2, 50), (0.3, 50)]
    jobs = [pool.submit(run, symmetric, versions, edge, repeats, seed)
            for seed, (edge, versions) in enumerate(edges, start=100)]
    for (edge, versions), job in zip(edges, jobs):
        row(f"{edge:g}", f"{versions}", f"{job.result()[1]:.1%}")

    lines += ["", "## With every version on file", "",
              "50 versions. In the last rows only one of them has an edge.", ""]
    row("Results", "True Sharpe of version 1", "Reality Check passes", "Median probability of overfitting")
    row("---", "--:", "--:", "--:")
    tables = [("Normal", symmetric, 0.0), ("Versions 0.8 correlated", alike, 0.0), ("Rare big wins", lottery, 0.0),
              ("Rare big losses", penny_picker, 0.0), ("Streaky (autocorrelation 0.2)", streaky, 0.0), ("Normal", symmetric, 0.2), ("Normal", symmetric, 0.3)]
    jobs = [pool.submit(run_table, kind, 50, edge, repeats, seed)
            for seed, (_, kind, edge) in enumerate(tables, start=200)]
    for (name, _, edge), job in zip(tables, jobs):
        passed, overfit = job.result()
        row(name, f"{edge:g}", f"{passed:.1%}", f"{overfit:.0%}")
    Path(__file__).with_name("RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 2000)
