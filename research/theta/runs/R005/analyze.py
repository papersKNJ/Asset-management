"""H015. Run in P001, argument vol_forecast root."""

import hashlib
import sys
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

out = Path(__file__).parent
rates = Path(sys.argv[1]) / "data/interim/rates.parquet"
files = [
    Path("runs/" + f)
    for f in ["R004/coverage.csv", "R004/bridge_bp.csv", "R002/ledger.csv", "R002/paths.csv"]
]
for f in files + [rates, Path(__file__)]:
    print(f.name, hashlib.sha256(f.read_bytes()).hexdigest())
x, b, l, p = map(pd.read_csv, files)
b = b.set_index("roll")
l = l.query("mod=='A' and code=='XXO'").set_index("roll").sort_index()
p = p.drop_duplicates("roll").set_index("roll")
assert len(l) == 133 and len(b) == 89 and l.index.is_unique
cd = pd.read_parquet(rates)["CD(91일)"].dropna() / 100


def prev(d):
    return cd.iloc[cd.index.searchsorted(pd.to_datetime(d)) - 1].to_numpy()


def tick(px):
    return np.where(px < 10, 0.01, 0.05)


x["bp"] = 1e4 / x.roll.map(p.Kp)
x["h"] = (pd.to_datetime(x.expiry) - pd.to_datetime(x.date)).dt.days / 365
x["r"] = np.log1p(x.roll.map(l.cd)) / x.groupby("roll").h.transform("max")
x["obs"] = x.groupby(["roll", "cp"]).cumcount()
x["use"] = x.groupby(["roll", "stage", "date"]).clean.transform("all")
x.loc[~x.use].to_csv(out / "excluded.csv", index=False)
x = x[x.use].reset_index(drop=True)
assert x.query("stage=='exit'").shape[0] == 174


def calc(mode):
    u = x.copy()
    op = u.stage.isin(["entry", "exit"])
    if mode == "clock":
        u.h += op * 0.25 / 365
    if mode in ["fixedCD", "rollingCD"]:
        u.r = prev(u.roll if mode == "fixedCD" else u.date)
    if mode in ["up", "down", "wide", "tight"]:
        sign = 1 if mode in ["up", "wide"] else -1
        u.price += (
            sign
            * tick(u.price)
            * np.where((u.stage == "entry") & (mode in ["wide", "tight"]), -1, 1)
        )
    c = np.where(u.cp == "C", 1, -1)
    k = u.K.values

    def bs(h, s, v, r, k=k, c=c):
        w = v * np.sqrt(h)
        d = (np.log(s / k) + r * h) / w + w / 2
        return c * (s * ndtr(c * d) - k * np.exp(-r * h) * ndtr(c * (d - w)))

    lo, hi = np.full(len(u), 1e-5), np.full(len(u), 6.0)
    h, s, r, px = u[["h", "spot", "r", "price"]].values.T
    valid = (bs(h, s, lo, r) < px) & (bs(h, s, hi, r) > px)
    for _ in range(55):
        v = (lo + hi) / 2
        small = bs(h, s, v, r) < px
        lo, hi = np.where(small, v, lo), np.where(small, hi, v)
    assert np.max(abs(bs(h, s, v, r) - px)[valid]) < 1e-8
    if mode == "base":
        assert np.max(abs(v - u.model_iv)) < 1e-7
    if mode == "published":
        v = np.where(op, v, u.daily_iv / 100)
    u["iv"] = v
    u["ok"] = valid | (u.stage == "exit")
    u = u[u.groupby("roll").ok.transform("all")]
    if mode in ["endpoint", "ordered"]:
        u = u[u.stage.isin(["entry", "signal"])]
    y = u.groupby(["roll", "cp"]).shift()
    mask = y.date.notna()
    z = u[mask].copy()
    y = y[mask]
    c = np.where(z.cp == "C", 1, -1)
    k = z.K.values
    scale = z.bp.values
    cols = ["h", "spot", "iv", "r"]
    a = y[cols].values.T
    end = z[cols].values.T
    h, s, v, r = a
    dt, ds, dv, _dr = end - a
    w = v * np.sqrt(h)
    d = (np.log(s / k) + r * h) / w + w / 2
    phi = np.exp(-d * d / 2) / np.sqrt(2 * np.pi)
    delta = c * ndtr(c * d)
    gamma = phi / (s * w)
    theta = -s * phi * v / (2 * np.sqrt(h)) - c * r * k * np.exp(-r * h) * ndtr(c * (d - w))
    vega = s * phi * np.sqrt(h)
    z["skip"] = z.obs - y.obs - 1
    for col in ["date", "stage", "price"] + cols:
        z["start_" + col] = y[col]
    for col, val in {"delta": delta, "gamma": gamma, "theta": theta, "vega": vega}.items():
        z[col] = val
    actual = (y.price - z.price).values
    z["pnl"] = actual * scale
    z["D"] = -delta * ds * scale
    z["G"] = -0.5 * gamma * ds**2 * scale
    z["T"] = theta * dt * scale
    z["V"] = -vega * dv * scale
    z["E"] = z.pnl - z[["D", "G", "T", "V"]].sum(axis=1)
    z["vanna"] = phi * (d - w) / v * ds * dv * scale
    z["volga"] = -0.5 * vega * d * (d - w) / v * dv**2 * scale
    n = 4 if mode == "rollingCD" else 3
    vals = {i: bs(*[end[j] if i & (1 << j) else a[j] for j in range(4)], k, c) for i in range(2**n)}
    if mode == "base":
        z["time_spot_cross"] = (vals[1] + vals[2] - vals[3] - vals[0]) * scale
        z["time_iv_cross"] = (vals[1] + vals[4] - vals[5] - vals[0]) * scale

        # Centered price differences independent of analytic Greeks.
        def price(H=h, S=s, V=v):
            return bs(H, S, V, r, k, c)

        eps = s * 1e-5
        assert np.allclose(delta, (price(S=s + eps) - price(S=s - eps)) / (2 * eps), atol=1e-6)
        assert np.allclose(
            gamma, (price(S=s + eps) - 2 * price() + price(S=s - eps)) / eps**2, atol=1e-6
        )
        assert np.allclose(theta, (price(H=h - 1e-6) - price(H=h + 1e-6)) / 2e-6, atol=1e-5)
        assert np.allclose(vega, (price(V=v + 1e-6) - price(V=v - 1e-6)) / 2e-6, atol=1e-5)
    orders = list(permutations(range(n)))
    if mode == "ordered":
        orders = orders[:1]
    contr = np.zeros_like(a)
    for order in orders:
        i = 0
        for j in order:
            m = i | (1 << j)
            contr[j] += vals[i] - vals[m]
            i = m
    for col, val in zip(["A", "B", "C", "R"], contr):
        z[col] = val * scale / len(orders)
    z["error"] = z.pnl - z[["A", "B", "C", "R"]].sum(axis=1)
    if mode != "published":
        assert z.error.abs().max() < 1e-6
    return z


cols = ["A", "B", "C", "R", "D", "G", "T", "V", "E", "pnl", "error", "vanna", "volga"]


def totals(z):
    q = z.groupby("roll")[cols].sum()
    q["diff"] = q.A - q.C
    q["alt"] = b.alt
    return q


sens = []
for mode in [
    "base",
    "clock",
    "fixedCD",
    "rollingCD",
    "published",
    "up",
    "down",
    "wide",
    "tight",
    "endpoint",
    "ordered",
]:
    z = calc(mode)
    pre = z[z.stage != "exit"]
    q = totals(pre)
    if mode == "ordered":
        assert (
            np.max(
                abs(q[["A", "B", "C"]].values - b.loc[q.index, ["time", "spot", "iv_last"]].values)
            )
            < 1e-6
        )
    if mode == "base":
        z.to_csv(out / "intervals.csv", index=False)
        main = q.copy()
        legs = pre.copy()
        gap = totals(z[z.stage == "exit"])
        assert (gap.pnl - b.gap.loc[gap.index]).abs().max() < 1e-6
    for label, w in [("87", q[q.alt == 0]), ("89", q)]:
        sens.append(
            dict(
                mode=mode,
                sample=label,
                n=len(w),
                **w[["A", "B", "C", "R", "diff", "error"]].mean(),
                mae=w.error.abs().mean(),
            )
        )
pd.DataFrame(sens).to_csv(out / "sensitivity.csv", index=False)
q = main
q["day"] = l.theta
q["tick"] = (tick(p.call) + tick(p.put)) * 1e4 / p.Kp
q["gap"] = b.gap
q["total"] = (l.ret - l.cd) * 1e4
q["target"] = p.theta * (pd.to_datetime(b.signal) - pd.to_datetime(b.index)).dt.days * 1e4 / p.Kp
q["miss"] = q.total < q.target
assert q.miss.sum() == 9 and len(q) == 89 and len(gap) == 87
err = (q.A + q.B + q.C + q.gap - q.total).abs().max()
print("max ledger error", err)
assert err < 1e-6
pos = q[["A", "B", "C"]].clip(lower=0)
assert (pos.sum(axis=1) > 0).all()
q["majority"] = 2 * pos.A > pos.sum(axis=1)
q["win"] = q.A > q.C
q.to_csv(out / "cycles.csv")
gap.drop(columns="alt").reindex(q.index).join(q[["gap", "miss", "alt"]]).to_csv(
    out / "overnight.csv"
)
stats = []


def describe(name, w):
    stats.append(
        dict(
            group=name,
            n=len(w),
            **w.mean(numeric_only=True).to_dict(),
            **{"med_" + j: w[j].median() for j in ["A", "B", "C", "diff", "T", "V"]},
        )
    )


ci = []
for label, w in [("87", q[q.alt == 0]), ("89", q)]:
    describe(label, w)
    g = legs[legs.roll.isin(w.index)]
    print(
        label,
        "intervals",
        len(g),
        "abs E ratio",
        g.E.abs().sum() / g.pnl.abs().sum(),
        "win majority",
        w.win.sum(),
        w.majority.sum(),
    )
    print(
        w[["A", "B", "C", "diff", "T", "V", "D", "G", "E", "pnl", "gap", "total", "tick"]]
        .mean()
        .round(4)
        .to_string()
    )
    for cp, f in g.groupby("cp"):
        describe(label + cp, totals(f))
    for day, f in w.groupby(w.day.clip(upper=3)):
        describe(label + " day" + str(day), f)
    for count in [1, 3]:
        describe(label + " drop" + str(count), w.drop(w["diff"].abs().nlargest(count).index))
    for block in [3, 2, 6]:
        rng = np.random.default_rng(4015)
        idx = rng.integers(133, size=(10000, 133))
        for i in range(1, 133):
            idx[:, i] = np.where(
                rng.random(10000) < 1 / block, idx[:, i], (idx[:, i - 1] + 1) % 133
            )
        means = np.nanmean(w["diff"].reindex(l.index).values[idx], axis=1)
        low, high = np.nanpercentile(means, [2.5, 97.5])
        ci.append(
            [
                label,
                block,
                np.isfinite(means).sum(),
                w["diff"].mean(),
                low,
                high,
                w.tick.mean(),
                2 * w.tick.mean(),
            ]
        )
describe("alt", q[q.alt > 0])
pd.DataFrame(stats).to_csv(out / "summary.csv", index=False)
interval = pd.DataFrame(
    ci, columns=["sample", "block", "valid", "diff", "low", "high", "tick", "two_ticks"]
)
interval.to_csv(out / "ci.csv", index=False)
print(interval.to_string(index=False))
print(q.loc[q.alt > 0, ["A", "B", "C", "T", "V", "E", "gap"]])

early = q[q.day == 1]
print(
    "first day count, wins, excluding largest IV",
    len(early),
    early.win.sum(),
    early.drop(early.C.idxmax())["diff"].mean(),
)
print("all alt diff share", q[q.alt == 1]["diff"].sum() / q["diff"].sum())
print("first two days", q[q.day <= 2][["A", "C", "diff"]].mean())
print("extreme residual")
print(
    legs.loc[
        legs.E.abs().nlargest(3).index,
        ["roll", "date", "cp", "E", "vanna", "volga", "time_iv_cross", "time_spot_cross"],
    ].to_string(index=False)
)
