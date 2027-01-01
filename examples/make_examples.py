"""Creates the example files. Every number in them is random; none is a real trade."""

import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent


def save(name, header, rows):
    with open(HERE / name, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def trades(rng, win_rate, shape):
    """Win 100 or lose 100, with some variation around each."""
    side = np.where(rng.random(shape) < win_rate, 100, -100)
    return np.round(side + rng.normal(0, 15, shape), 2)


rng = np.random.default_rng(7)

# 200 strategies that flip a coin. Keep only the best one, as an optimizer would.
coin_flips = trades(rng, 0.5, (250, 200))
lucky = coin_flips[:, coin_flips.sum(axis=0).argmax()]
save("lucky.csv", ["trade", "pnl"], enumerate(lucky, start=1))

# One strategy with a true 58% win rate.
save("edge.csv", ["trade", "pnl"], enumerate(trades(rng, 0.58, 600), start=1))

# 40 coin-flip versions of a strategy over the same 500 days.
days = np.arange("2024-01-01", "2026-12-31", dtype="datetime64[D]")
days = days[np.is_busday(days)][:500]
versions = trades(rng, 0.5, (500, 40))
save("versions.csv", ["date"] + [f"v{i}" for i in range(1, 41)],
     ([str(day), *row] for day, row in zip(days, versions)))

# 30 versions over 750 days: 2 with a true 58% win rate, as in edge.csv, 8 with 45%, the rest coin flips.
days = np.arange("2023-01-02", "2026-12-31", dtype="datetime64[D]")
days = days[np.is_busday(days)][:750]
rates = [0.5] * 30
rates[6], rates[17] = 0.58, 0.58
for i in (2, 9, 12, 20, 23, 25, 27, 29):
    rates[i] = 0.45
mixed = np.column_stack([trades(rng, rate, 750) for rate in rates])
save("mixed.csv", ["date"] + [f"v{i}" for i in range(1, 31)],
     ([str(day), *row] for day, row in zip(days, mixed)))
