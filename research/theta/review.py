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


# R009-R018. Use the same execution and sizing assumptions for each pair.
def agree(a, b, fields):
    for k in fields.split():
        assert isclose(float(a[k]), float(b[k]), abs_tol=1e-7), (k, a, b)


for strategy in ("S0", "S1"):
    a = one("R009_summary", strategy=strategy, mode="base")
    b = one("R010_buckets", strategy=strategy, bucket="all")
    c = one("R011_summary", strategy=strategy, control="actual", seed="4018")
    assert int(a["hits"]) == int(b["n"]) == float(c["hits"])
    agree(a, c, "cagr mdd sortino")
    assert isclose(float(b["strategy_bp"]) - float(b["expiry_bp"]), float(b["total"]))
raw = one("R012_summary", case="raw", ticks="0", period="full", plan="S1")
agree(raw, one("R011_summary", strategy="S1", control="actual", seed="4018"), "cagr tail")
for tick in ("1", "2"):
    fixed = one("R012_summary", case="main", ticks=tick, period="oos", plan="F8")
    agree(fixed, one("R014_strategies", rule="F8", ticks=tick, period="post"), "cagr mdd tail")
    agree(fixed, one("R015_performance", rule="F8", ticks=tick), "cagr mdd tail")
for rule in ("S1", "D"):
    half = one("R016_performance", rule=rule, mode="prospective", ticks="1")
    annual = one("R017_performance", rule=rule, pair="annual", ticks="1")
    agree(half, one("R018_performance", rule=rule, case="half"), "cagr mdd tail")
    agree(annual, one("R018_performance", rule=rule, case="main"), "cagr mdd tail gamma vega rms")
    if rule == "D":
        gap = one("R015_performance", rule="gap", ticks="1")
        assert isclose(float(gap["tail"]) / 2, float(half["tail"]))
for model in "ABC":
    groups = read("R017_counts", sample="post", model=model)
    score = one("R017_scores", sample="S1", model=model)
    for field in ("n", "events"):
        assert sum(int(x[field]) for x in groups) == int(score[field])
day3 = one("R013_groups", day="3", period="full", feature="total", group="all")
groups = read("R018_recovery_risk", key="day3", period="all")
assert sum(int(x["n"]) for x in groups) == int(day3["n"]) == 65
for group in groups:
    cells = read("R018_interaction", period="all", high=group["high"])
    for field in ("n", "n100", "win", "target"):
        assert sum(int(x[field]) for x in cells) == int(group[field])
mixed = one("R018_performance", rule="M", case="main")
for row in read("R018_performance", case="main"):
    agree(mixed, row, "rms n")
for ref in ("F8", "D"):
    other = one("R018_performance", rule=ref, case="main")
    for field in ("cagr", "mdd", "tail"):
        delta = one("R018_comparison", ref=ref, metric=field)
        assert isclose(float(mixed[field]) - float(other[field]), float(delta["value"]), abs_tol=1e-8)
    result = one("R018_preserved", case="main", rule="M", ref=ref)
    assert isclose(float(result["amount"]) / float(result["potential"]), float(result["share"]))
print("PASS: published aggregates agree across R009-R018.")

# R019. Retain the original entry denominators for both pricing paths.
freq = [one("R019_frequency", goal="S1", sample="all", C=c) for c in ("0", "1")]
assert sum(int(row["n"]) for row in freq) == 133
for row in freq:
    assert float(row["obs"]) == float(row["d1"]) + float(row["d2"])
    assert float(row["total"]) == float(row["obs"]) + float(row["latefirst"])
    assert float(row["obs"]) - float(row["flatIV"]) == float(row["added"]) - float(row["lost"])


def total(field):
    return sum(float(row[field]) for row in freq)


assert total("total") == 82 and total("obs") == 59
assert total("obs") - total("flatIV") == 21
assert total("accelerated") - total("delayed") == 17
assert total("total") - total("hybrid") == 4
gaps = [(float(r["obs"]) - float(r["flatIV"])) / int(r["n"]) for r in freq]
assert isclose(100 * (gaps[0] - gaps[1]), float(one("R019_effects", hyp="H013")["estimate"]))
for sample in ("all", "common"):
    keep, rescan = [
        one("R019_comparison", policy=k, mode="orig", sample=sample) for k in ("keep", "rescan")
    ]
    for row in (keep, rescan):
        assert isclose(float(row["B"]) - float(row["SL"]), float(row["gap"]))
    expected = float(one("R019_effects", hyp="H014")["estimate"]) if sample == "all" else 0
    assert isclose(float(rescan["gap"]) - float(keep["gap"]), expected, abs_tol=1e-9)

# R020. Compare contributions with identical samples and check Holm across six tests.
tests = sorted(read("R020_tests"), key=lambda r: float(r["p"]))
assert len(tests) == 6
adjusted = 0
for i, row in enumerate(tests):
    adjusted = min(1, max(adjusted, (len(tests) - i) * float(row["p"])))
    assert isclose(adjusted, float(row["holm"]))
assert [r["hyp"] for r in tests if float(r["holm"]) < 0.05] == ["H048_iv30"]
for y in ("ab", "iv30"):
    joint = one("R020_granger", series="iv30", sample="all", lags="2", source="dry", y=y)
    result = one("R020_tests", hyp="H048_" + y)
    assert isclose(float(result["p"]), float(joint["p"]))
    assert isclose(float(result["est"]), float(joint["lag1"]))
for h in ("1", "2", "3", "5", "10"):
    rows = read("R020_roll_lp", sample="all", h=h)
    parts = {r["y"]: float(r["est"]) for r in rows}
    assert len({r["n"] for r in rows}) == 1
    assert isclose(parts["delta"], parts["rvchg"] + parts["gapchg"], abs_tol=1e-9)
    assert isclose(parts["diff"], parts["gapchg"] - parts["rvchg"], abs_tol=1e-9)
for series in ("iv30", "vk"):
    full = one("R020_forecast_scores", series=series, period="all")
    years = [r for r in read("R020_forecast_scores", series=series) if r["period"].isdigit()]
    assert sum(int(r["n"]) for r in years) == int(full["n"])
    for metric in ("mae", "baseMAE", "rmse", "baseRMSE"):
        power = 2 if "rmse" in metric.lower() else 1
        pooled = sum(int(r["n"]) * float(r[metric]) ** power for r in years) / int(full["n"])
        assert isclose(pooled, float(full[metric]) ** power)
print("PASS: R019 timing and execution effects, R020 decomposition, Holm and forecast errors.")
