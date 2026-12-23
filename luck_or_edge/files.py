"""Reading CSV files."""

import csv
from typing import List, Tuple

import numpy as np


def to_number(text: str) -> float:
    """Parse 12.5, $1,200.50, -5 or ($80)."""
    clean = text.strip().replace("$", "").replace(",", "")
    if clean.startswith("(") and clean.endswith(")"):
        clean = "-" + clean[1:-1]
    value = float(clean)
    if not np.isfinite(value):
        raise ValueError(text)
    return value


def _open(path):
    return open(path, newline="", encoding="utf-8-sig")


def read_trades(path, column: str = "pnl") -> List[float]:
    """Read one column of results, one trade per row, oldest first. Blank cells are skipped."""
    with _open(path) as handle:
        reader = csv.DictReader(handle)
        names = reader.fieldnames or []
        if column not in names:
            raise ValueError(f"{path} has no column named {column!r}. Columns: {', '.join(names) or 'none'}")
        trades = []
        for row in reader:
            text = (row[column] or "").strip()
            if not text:
                continue
            try:
                trades.append(to_number(text))
            except ValueError:
                raise ValueError(f"{path} line {reader.line_num}: {text!r} is not a number") from None
    return trades


def read_versions(path) -> Tuple[List[str], np.ndarray, List[str]]:
    """Read a table with one column per version. Returns names, values and ignored columns.

    Columns with no numbers in them, such as dates, are ignored. Any other gap is an error.
    """
    with _open(path) as handle:
        reader = csv.reader(handle)
        names = next(reader, [])
        rows = [row for row in reader if any(cell.strip() for cell in row)]
    if not rows:
        raise ValueError(f"{path} has no rows")
    kept, ignored, columns = [], [], []
    for position, name in enumerate(names):
        values, bad = [], None
        for line, row in enumerate(rows, start=2):
            text = row[position] if position < len(row) else ""
            try:
                values.append(to_number(text))
            except ValueError:
                bad = bad or (line, text)
        if not values:
            ignored.append(name)
        elif bad:
            raise ValueError(f"{path} column {name!r}, row {bad[0]}: {bad[1]!r} is not a number. "
                             "Use 0 for a period with no trades.")
        else:
            kept.append(name)
            columns.append(values)
    if not kept:
        raise ValueError(f"{path} has no columns of numbers")
    return kept, np.array(columns).T, ignored
