import sys
from pathlib import Path

import pandas as pd

v = Path(sys.argv[1])
sys.path.append(str(v / ".venv/Lib/site-packages"))
import pyarrow.parquet as pq


def pa(n):
    return pq.ParquetFile(
        v
        / (
            (
                "data/interim/"
                if n.startswith("k") or n in ("rates", "strangle_index")
                else "results/v7/"
            )
            + n
            + ".parquet"
        )
    )


from math import erfc, exp, log, sqrt

import numpy as np

d = pa("main_cycles").read().to_pandas()
pr = pa("k200_ohlc").read().to_pandas().close
rate = pa("rates").read().to_pandas()["CD(91일)"].reindex(pr.index).ffill().shift() / 100
rv = np.log(pr).diff().rolling(21).std()
bad = (rv > rv.shift().expanding(252).median()).shift().loc[d.roll].values.astype(bool)
a = (
    pa("k200_options")
    .read(columns=["date", "kind", "cp", "strike", "open", "close", "expiry", "volume"])
    .to_pandas()
)
a = a[a.kind == "monthly"]
b = pa("b0_daily").read().to_pandas()
assert len(d) == 133
assert np.array_equal(pr.loc[d.expiry], d.ST)
assert np.array_equal(pa("k200_ohlc").read().to_pandas().open.loc[d.roll], d.S0)
for cp in ["C", "P"]:
    q = d.merge(
        a[a.cp == cp],
        how="left",
        left_on=["roll", "expiry", "K_" + cp.lower()],
        right_on=["date", "expiry", "strike"],
    )
    assert len(q) == 133 and (q.open == q[cp + "0"]).all() and (q.volume > 0).all()
    z = a[a.cp == cp].merge(
        d.reset_index()[["j", "expiry", "K_" + cp.lower()]],
        left_on=["expiry", "strike"],
        right_on=["expiry", "K_" + cp.lower()],
    )
    z = z.set_index(["j", "date"])
    ii = pd.MultiIndex.from_arrays([b.j, b.index])
    for col in ["volume", "open", "close"]:
        b[cp + col] = z[col].reindex(ii).values


def bs(S, K, t, r, s, c):
    u = s * sqrt(t)
    q = (log(S / K) + r * t) / u + u / 2
    return c * (S * erfc(-c * q / sqrt(2)) - K * exp(-r * t) * erfc(-c * (q - u) / sqrt(2))) / 2


out = []
ex = []
for j, x in d.iterrows():
    m = b[b.j == j]
    r = rate.loc[x.roll]
    D = (x.expiry - x.roll).days
    th = sum(
        bs(x.S0, K, (D - l) / 365, r, s / 100, c) * (-1) ** l
        for K, s, c in [(x.K_c, x.iv_c, 1), (x.K_p, x.iv_p, -1)]
        for l in [0, 1]
    )
    h = (x.prem - m.C - m.P >= th * (m.index - x.roll).days) & (m.Cvolume > 0) & (m.Pvolume > 0)
    hit = np.where(h.values[1:-1])[0]
    ex.append(bool(len(hit)))
    if len(hit):
        row = m.iloc[hit[0] + 2]
        cost = sum(
            next(y for y in [row[k + "open"], row[k + "close"], row[k]] if np.isfinite(y))
            for k in "CP"
        )
        out.append(x.r_cd + (x.prem - cost) / x.K_p)
    else:
        out.append(x.ret)
rc = d.r_cd.values
print(sum(ex), sum(~bad), sum(np.array(ex) & ~bad))
for rr in [np.array(out), np.where(bad, rc, out)]:
    y = rr - rc
    print(
        "CAGR,S,neg",
        np.prod(1 + rr) ** (12 / 133) - 1,
        np.sqrt(12) * y.mean() / np.sqrt(np.mean(np.minimum(y, 0) ** 2)),
        y[y < 0],
    )
from arch.bootstrap import StationaryBootstrap

ix = np.array([a[0][0] for a in StationaryBootstrap(3, np.arange(133), seed=0).bootstrap(2000)])


def so(y):
    yy = y[ix]
    return np.sqrt(12) * yy.mean(1) / np.sqrt(np.mean(np.minimum(yy, 0) ** 2, axis=1))


np.seterr(divide="ignore")
u = so(y) - so(np.array(out) - rc)
print(np.isfinite(u).sum(), np.quantile(u[np.isfinite(u)], [0.05, 0.95]))
base = rc + (d.C0 + d.P0 - (d.ST - d.K_c).clip(lower=0) - (d.K_p - d.ST).clip(lower=0)) / d.K_p
assert np.allclose(base, d.ret, rtol=0, atol=1e-12)
df = pd.DataFrame(
    {"roll": d.roll, "expiry": d.expiry, "XXX": base, "CD": rc, "XXO": out, "A_OXO": rr}
)
print((1 + df.iloc[:, 2:]).prod() ** (12 / 133) - 1)
print((1 + df[df.roll.dt.year < 2026].iloc[:, 2:]).prod() - 1)
df.to_csv(Path(__file__).with_name("cycles.csv"), index=False)
