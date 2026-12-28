"""R006 IV consistency check. From P001 pass vol_forecast root."""

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

out = Path(__file__).parent
root = Path(sys.argv[1]) / "data/interim"
paths = [
    out.parent / "paths.csv",
    out.parent / "cycles.csv",
    root / "rates.parquet",
    root / "k200_ohlc.parquet",
]
for f in paths + [Path(__file__)]:
    print(f.name, hashlib.sha256(f.read_bytes()).hexdigest())
p = pd.read_csv(paths[0])
b = p.loc[p.day == 0].set_index("roll")
ref = pd.read_csv(paths[1], index_col="roll")
assert len(b) == 133 and b.index.is_unique and (b[["Cpub", "Ppub"]] > 0).all().all()
cd = (
    pd.read_parquet(paths[2])["CD(91일)"].reindex(pd.read_parquet(paths[3]).index).ffill().shift()
    / 100
)
p["prior"] = cd.loc[pd.to_datetime(p.roll)].values


def pair(source, r, h):
    result = 0
    for cp, k, c in [("C", p.Kc, 1), ("P", p.Kp, -1)]:
        v = p.roll.map(b[cp + source])
        w = v * np.sqrt(h)
        d = (np.log(p.S0 / k) + r * h) / w + w / 2
        result += c * (p.S0 * ndtr(c * d) - k * np.exp(-r * h) * ndtr(c * (d - w)))
    return result


tol = 1e-9


def check(err):
    assert np.isfinite(err).all() and np.max(abs(err)) < tol


for name, iv, r in [("A", "iv0", p.r), ("B", "pub", p.r), ("B_prior", "pub", p.prior)]:
    start = pair(iv, r, p.h0)
    theta = start - pair(iv, r, p.h0 - 1 / 365)
    p[name + "_start"] = start
    p[name + "_theta"] = theta
    p[name + "_margin"] = start - pair(iv, r, p.h) - theta * p.elapsed
    check(p.loc[p.elapsed == 1, name + "_margin"])
check(p.A_start - p.call - p.put)
check(p.B_prior_theta - p.theta)
check(pair("iv0", p.r, p.h) - p.time_only)
p["original_margin"] = p.call + p.put - p.time_only - p.goal
p["mixed_same_rate_margin"] = p.call + p.put - p.time_only - p.B_theta * p.elapsed
p["iv_term"] = (p.A_theta - p.B_theta) * p.elapsed
p["rate_term"] = (p.B_theta - p.theta) * p.elapsed
check(p.original_margin - p.A_margin - p.iv_term - p.rate_term)
q = pd.DataFrame(index=b.index)
first = p[p.day == 1].set_index("roll").copy()
rows = []
for name in ["original", "A", "B", "B_prior", "mixed_same_rate"]:
    val = p[name + "_margin"]

    def event(test):
        return p.loc[p.valid & test].groupby("roll").day.min().reindex(b.index, fill_value=0)

    t = event(val >= -tol)
    strict = event(val > tol)
    q[name] = t
    m = first[name + "_margin"]
    rows.append(
        [
            name,
            (t == 1).sum(),
            t.between(1, 2).sum(),
            (t > 0).sum(),
            (strict == 1).sum(),
            ((abs(m) <= tol) & first.valid).sum(),
            (t[ref.actual.between(1, 2)] <= 2).where(t[ref.actual.between(1, 2)] > 0, False).sum(),
        ]
    )
    first[name + "_hit"] = t == 1
    print(name, "tolerance", [(eps, (event(val >= -eps) == 1).sum()) for eps in [1e-10, 1e-8]])
assert (q.original == ref.time_only).all()
summary = pd.DataFrame(
    rows, columns=["scenario", "first", "early", "all", "strict_first", "ties_first", "kept67"]
)
print(summary.to_string(index=False))
print(
    first[first.valid]
    .groupby("elapsed")[["original_hit", "A_hit", "B_hit", "B_prior_hit"]]
    .agg(["size", "sum"])
    .to_string()
)
for col in ["A", "B", "B_prior", "mixed_same_rate"]:
    print(col, pd.crosstab(q.original == 1, q[col] == 1))
print("components original first 115")
z = first[q.original == 1]
print(pd.crosstab(z.elapsed, np.sign(z.A_margin.where(abs(z.A_margin) > tol, 0))))
print(
    "bp",
    (z[["original_margin", "A_margin", "iv_term", "rate_term"]].div(z.Kp, axis=0) * 10000).agg(
        ["mean", "median"]
    ),
)
print("switches rate", ((q.original == 1) != (q.mixed_same_rate == 1)).sum())
print("transitions", pd.crosstab(q.A == 1, q.B == 1))
print("original signs", pd.crosstab(q.original == 1, [q.A == 1, q.B == 1]))
q.to_csv(out / "cycles.csv")
first.to_csv(out / "first.csv")
summary.to_csv(out / "summary.csv", index=False)

print("rate all day differences", (q.original != q.mixed_same_rate).sum(), (q.B != q.B_prior).sum())
print("68 lost iv term positive", (first.loc[(q.original == 1) & (q.A != 1), "iv_term"] > 0).sum())
print("median day theta ratio", (first.B_theta / first.A_theta).median())
print("A retention timing", q.A[q.original == 1].value_counts())
print("B retention timing", q.B[q.original == 1].value_counts())
