"""Check rebuilt outputs against the fixed-value reference file, never as trading inputs."""

from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

p = Path(__file__).resolve().parents[1]
out = p / "runs/R002"
book = openpyxl.load_workbook(
    p / "outputs/양매도_ABC_조합대조표.xlsx", read_only=True, data_only=True
)


def sheet(s):
    return list(book[s].values)[3:]


def read(s):
    return pd.read_csv(out / (s + ".csv"), float_precision="round_trip")


def number(x):
    return float(x) if x != "—" else np.nan


log = []


def check(name, x, y, tol=1e-9):
    a, b = np.asarray(x, float), np.asarray(y, float)
    assert a.shape == b.shape
    fail = ~np.isclose(a, b, rtol=0, atol=tol, equal_nan=True)
    print(name, a.size, fail.sum(), np.nanmax(abs(a - b)))
    if fail.any():
        print(np.argwhere(fail)[:6], a[fail][:5], b[fail][:5])
    log.append([name, a.size, tol, fail.sum(), np.nanmax(abs(a - b))])


led = read("ledger")
w = sheet("월물자료")
keys = [r[:2] for r in w]
assert len(keys) == len(set(keys)) == 399
l = led.set_index(["mod", "roll", "code"]).sort_index()
assert l.index.is_unique and len(l) == 3192
codes = ["XXX", "OXX", "XOX", "XXO", "OOX", "OXO", "XOO", "OOO"]
for k in codes:
    q = l.xs(k, level=2).loc[keys]
    check(k, q.ret * 100, [r[6 + codes.index(k)] for r in w], 1e-10)
    if k == "XXX":
        check(
            "signals",
            q[["block", "rg", "theta"]],
            [[i if i != "—" else -1 for i in r[2:5]] for r in w],
            0,
        )
        check("CD", q.cd * 100, [r[5] for r in w], 1e-10)
for s, file, n, skip in [
    ("성과표", "summary", 2, 5),
    ("단일효과", "effects", 3, 3),
    ("청산순서", "order", 2, 2),
]:
    a = read(file)
    t = sheet(s)
    ix = [r[:n] for r in t]
    assert len(ix) == len(set(ix)) == len(a)
    check(
        file,
        a.set_index(list(a.columns[:n])).loc[ix],
        [[number(x) for x in r[skip:]] for r in t],
        0 if file == "order" else 1e-8,
    )
leave = read("leave").set_index("mod")
for r in sheet("월물제외"):
    if r[1:3] == ("OXO", "OOO"):
        assert leave.loc[r[0], "roll"] == r[3]
        check("leave_" + r[0], leave.loc[r[0]].iloc[1:], r[4:])
pd.DataFrame(log, columns=["test", "count", "atol", "failed", "max_abs"]).to_csv(
    out / "checks.csv", index=False
)
assert not sum(row[3] for row in log)
