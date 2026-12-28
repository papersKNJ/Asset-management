"""P001 feasibility audit only. Run from project directory with vol_forecast root."""

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import ndtr

d = Path(sys.argv[1]) / "data/interim"
base = Path("runs/R002")
out = Path(__file__).parent
files = [
    base / "paths.csv",
    base / "ledger.csv",
    d / "k200_ohlc.parquet",
    d / "k200_options.parquet",
    Path(__file__),
]
for f in files:
    with f.open("rb") as h:
        print(f.name, hashlib.file_digest(h, "sha256").hexdigest())
p = pd.read_csv(files[0], parse_dates=["date", "roll"])
l = pd.read_csv(files[1], parse_dates=["roll", "signal", "end"]).query("code=='XXO'")
assert not l.duplicated(["mod", "roll"]).any() and len(l) == 399
assert l.groupby("roll")[["event", "signal", "end", "ret"]].nunique(dropna=False).eq(1).all().all()
l = l.query("mod=='A' and event=='theta'").set_index("roll")
assert len(l) == 89 and not p.duplicated(["roll", "date"]).any()
s = pd.read_parquet(files[2])
o = pd.read_parquet(files[3]).query("kind=='monthly'").set_index(["date", "expiry", "cp", "strike"])
assert o.index.is_unique and s.index.is_unique
rows = []
for t, g in p.groupby("roll"):
    if t not in l.index:
        continue
    g = g.reset_index(drop=True)
    b = g.iloc[0]
    e = g.date.iloc[-1]
    a = l.loc[t]
    j = g.index[g.date == a.signal][0]
    assert g.date[j + 1] == a.end
    assert abs((b.call + b.put - g.fill[j + 1]) / b.Kp - (a.ret - a.cd)) < 1e-10
    r = np.log1p(b.cd) * 365 / (e - t).days
    for i, stage in (
        [(0, "entry")]
        + [(k, "close" if k < j else "signal") for k in range(j + 1)]
        + [(j + 1, "exit")]
    ):
        day = g.date[i]
        field = "open" if stage in ("entry", "exit") else "close"
        spot = s.loc[day, field]
        h = (e - day).days / 365
        ref = {"entry": b.call + b.put, "exit": g.fill[j + 1]}.get(stage, g.mark[i])
        for cp, K, c in [("C", b.Kc, 1), ("P", b.Kp, -1)]:
            z = o.loc[(day, e, cp, K), :]
            price = z[field]

            def error(vol, h=h, spot=spot, K=K, r=r, c=c, price=price):
                v = vol * np.sqrt(h)
                x = (np.log(spot / K) + r * h) / v + v / 2
                return c * (spot * ndtr(c * x) - K * np.exp(-r * h) * ndtr(c * (x - v))) - price

            iv = np.nan
            if h > 0 and price > 0 and error(1e-5) < 0 < error(6):
                iv = brentq(error, 1e-5, 6)
                assert abs(error(iv)) < 1e-8
            rows.append(
                [t, day, e, stage, cp, K, spot, price, ref, z.volume, z.iv, z.iv_ok, iv, a.alt]
            )
x = pd.DataFrame(
    rows,
    columns=[
        "roll",
        "date",
        "expiry",
        "stage",
        "cp",
        "K",
        "spot",
        "price",
        "pair_ref",
        "volume",
        "daily_iv",
        "iv_ok",
        "model_iv",
        "exit_alt",
    ],
)
x["priced"] = x.price.gt(0)
x["active"] = x.volume.gt(0)
x["solved"] = x.model_iv.notna()
x["clean"] = x.active & x.solved
x["match"] = (
    x.groupby(["roll", "stage", "date"]).price.transform("sum", min_count=2) - x.pair_ref
).abs() < 1e-8
x.to_csv(out / "coverage.csv", index=False)
cols = ["priced", "active", "iv_ok", "solved", "clean", "match"]
print(x.groupby("stage")[cols].sum().assign(n=x.groupby("stage").size()))
for part in [x, x[x.stage != "exit"], x[x.stage != "close"]]:
    print(part.groupby("roll")[cols].all().sum().to_dict())
print(
    "alt",
    l.alt.value_counts().to_dict(),
    "expiry exits",
    x.query("stage=='exit' and date==expiry").roll.nunique(),
)
print(x[~x.solved | ~x.match].head(5).to_string(index=False))


# R003 endpoint bridge, with the spot/IV order reversed as a diagnostic.
def value(z, S, h, vol, r):
    c = 1 if z.cp == "C" else -1
    w = vol * np.sqrt(h)
    d1 = (np.log(S / z.K) + r * h) / w + w / 2
    return c * (S * ndtr(c * d1) - z.K * np.exp(-r * h) * ndtr(c * (d1 - w)))


result = []
for t, g in x.groupby("roll"):
    b = p[p.roll == t].iloc[0]
    a = l.loc[t]
    e = g.expiry.iloc[0]
    r = np.log1p(b.cd) * 365 / (e - t).days
    h = (e - a.signal).days / 365
    parts = np.zeros(4)
    for _, leg in g.groupby("cp"):
        u = leg.iloc[0]
        z = leg.iloc[-2]
        assert z.stage == "signal"
        f = value(z, u.spot, h, u.model_iv, r)
        m = value(z, z.spot, h, u.model_iv, r)
        v = value(z, u.spot, h, z.model_iv, r)
        parts += [u.price - f, f - m, m - z.price, f - v]
    gap = z.pair_ref - leg.iloc[-1].pair_ref
    bp = 1e4 / b.Kp
    total = (a.ret - a.cd) * 1e4
    assert abs((sum(parts[:3]) + gap) * bp - total) < 1e-6
    result.append([t, a.signal, a.end, a.alt, *(parts * bp), gap * bp, total])
q = pd.DataFrame(
    result,
    columns=[
        "roll",
        "signal",
        "end",
        "alt",
        "time",
        "spot",
        "iv_last",
        "iv_before_spot",
        "gap",
        "pnl",
    ],
)
q.to_csv(out / "bridge_bp.csv", index=False)
print(q.iloc[:, 4:].mean())
print(q.groupby("alt").mean(numeric_only=True).to_string())
print("alt share", q.loc[q.alt > 0, "pnl"].sum() / q.pnl.sum())
print("missing exits", x.loc[(x.stage == "exit") & ~x.solved, ["roll", "date", "cp", "K"]])
print("signal day", l.theta.value_counts().to_dict())
