"""Public consistency checks. Run with Python 3.12 and no market data."""

import csv
from math import isclose
from pathlib import Path

root = Path(__file__).resolve().parents[2] / "reports/theta"


def read(file, **filters):
    with (root / (file + ".csv")).open(encoding="utf-8-sig", newline="") as stream:
        rows = [
            row for row in csv.DictReader(stream) if all(row[k] == v for k, v in filters.items())
        ]
    assert rows, (file, filters)
    return rows


def one(file, **filters):
    (row,) = read(file, **filters)
    return row


for group in ["87", "89"]:
    a = one("R005_summary", group=group)
    for keys, target in [
        (["A", "B", "C"], "pnl"),
        (["D", "G", "T", "V", "E"], "pnl"),
        (["pnl", "gap"], "total"),
    ]:
        assert isclose(sum(float(a[k]) for k in keys), float(a[target]), abs_tol=1e-7)
    band = one("R005_ci", sample=group, block="3")
    assert isclose(float(band["diff"]), float(a["diff"]))
for row in read("R006_summary", group="hit"):
    assert sum(int(row[k]) for k in ["no_signal", "delayed", "same", "faster"]) == 89
for scenario, expected in [("original", 115), ("A", 54), ("B", 51)]:
    a = one("R006_iv_check_summary", scenario=scenario)
    assert int(a["first"]) == expected == int(a["strict_first"]) + int(a["ties_first"])
for group, mod, code in [
    ("X", "A", "XXO"),
    ("A", "A", "OXO"),
    ("B", "B", "OXO"),
    ("C", "C", "OXO"),
]:
    a = one("R002_summary", mod=mod, code=code)
    b = one("R007_summary", group=group, strategy="S0")
    for field in ("cagr", "mdd", "sharpe", "sortino"):
        assert isclose(float(a[field]), float(b[field]), abs_tol=1e-7)
for strategy in ("S0", "S1"):
    a = one("R007_summary", group="X", strategy=strategy)
    b = one("R008_summary", mode="base", strategy=strategy, sample="all")
    assert int(a["hits"]) == int(b["n"])
    for row in read("R008_recovery", mode="base", strategy=strategy, sample="miss"):
        assert int(row["n"]) == int(b["miss"])
        assert isclose(float(row["saved"]) / float(row["deficit"]) * 100, float(row["pct"]))
print("PASS: published aggregates agree across R002 and R005-R008.")
