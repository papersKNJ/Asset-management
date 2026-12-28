"""H016. Run from P001 with vol_forecast root as argument."""

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

out = Path(__file__).parent
d = Path(sys.argv[1]) / "data/interim"
files = [
    Path("runs/R002/paths.csv"),
    Path("runs/R002/ledger.csv"),
    d / "k200_ohlc.parquet",
    d / "k200_options.parquet",
]
for f in files + [Path(__file__)]:
    with f.open("rb") as stream:
        print(f.name, hashlib.file_digest(stream, "sha256").hexdigest())
p = pd.read_csv(files[0], parse_dates=["roll", "date"])
l = (
    pd.read_csv(files[1], parse_dates=["roll", "signal"])
    .query("mod=='A' and code=='XXO'")
    .set_index("roll")
    .sort_index()
)
s = pd.read_parquet(files[2])
o = (
    pd.read_parquet(
        files[3],
        columns=[
            "date",
            "kind",
            "expiry",
            "cp",
            "strike",
            "open",
            "close",
            "volume",
            "iv",
            "iv_ok",
        ],
    )
    .query("kind=='monthly'")
    .set_index(["date", "expiry", "cp", "strike"])
)
assert o.index.is_unique and len(l) == 133 and l.index.is_unique
g = p.groupby("roll")
p["day"] = g.cumcount()
p["expiry"] = g.date.transform("max")
p["elapsed"] = (p.date - p.roll).dt.days
p["goal"] = p.theta * p.elapsed
p["budget"] = p.call + p.put - p.goal
p["valid"] = (p.day > 0) & (p.date < p.expiry) & (p.skip == 0)


def first(ok):
    return p.day[p.valid & ok].groupby(p.roll).min().reindex(l.index, fill_value=0).astype(int)


actual = first(p.call + p.put - p.mark >= p.goal)
assert (
    (actual == l.theta.clip(lower=0)).all()
    and (actual > 0).sum() == 89
    and actual.between(1, 2).sum() == 67
)
assert p.loc[p.valid & p.day.eq(p.roll.map(actual)), "date"].tolist() == l.signal.dropna().tolist()
p = p.loc[p.date < p.expiry].copy().reset_index(drop=True)
p["S0"] = p.roll.map(s.open)
p["S"] = p.date.map(s.close)
p["h"] = (p.expiry - p.date).dt.days / 365
p["h0"] = (p.expiry - p.roll).dt.days / 365
p["r"] = np.log1p(p.cd) / p.h0


def price(S, K, h, r, v, c):
    w = v * np.sqrt(h)
    x = (np.log(S / K) + r * h) / w + w / 2
    return c * (S * ndtr(c * x) - K * np.exp(-r * h) * ndtr(c * (x - w)))


def invert(S, K, h, r, px, c):
    lo = np.full(len(p), 1e-5)
    hi = np.full(len(p), 6.0)
    ok = (price(S, K, h, r, lo, c) < px) & (price(S, K, h, r, hi, c) > px)
    for _ in range(52):
        mid = (lo + hi) / 2
        less = price(S, K, h, r, mid, c) < px
        lo, hi = np.where(less, mid, lo), np.where(less, hi, mid)
    assert (abs(price(S, K, h, r, mid, c) - px)[ok] < 1e-8).all()
    return np.where(ok, mid, np.nan)


for cp, c, K, entry in [("C", 1, p.Kc, p.call), ("P", -1, p.Kp, p.put)]:
    z = o.reindex(pd.MultiIndex.from_arrays([p.date, p.expiry, [cp] * len(p), K])).reset_index(
        drop=True
    )
    assert np.allclose(z.open[p.day == 0], entry[p.day == 0])
    p[cp + "px"] = z.close
    p[cp + "vol"] = z.volume
    p[cp + "iv0"] = invert(p.S0, K, p.h0, p.r, entry, c)
    p[cp + "iv"] = invert(p.S, K, p.h, p.r, z.close, c)
    p[cp + "pub"] = z.iv.where(z.iv_ok) / 100
    assert p[cp + "iv0"].notna().all()
mismatch = p.valid & ~np.isclose(p.Cpx + p.Ppx, p.mark)
print(
    "mismatch",
    mismatch.sum(),
    p.loc[mismatch, ["roll", "date", "day", "expiry", "Cpx", "Ppx", "mark", "budget"]].head(),
)
assert (p.valid == ((p.day > 0) & (p.Cvol > 0) & (p.Pvol > 0))).all()
unknown = p.valid & (p.Civ.isna() | p.Piv.isna())
print("valid skipped unknown", p.valid.sum(), ((p.day > 0) & ~p.valid).sum(), unknown.sum())


assert (p.budget[mismatch] < 0).all()


def scenarios(clock=0, public=False):
    fixed_iv = fixed_spot = time_only = lower = 0
    for cp, c, K, entry in [("C", 1, p.Kc, p.call), ("P", -1, p.Kp, p.put)]:
        v0 = invert(p.S0, K, p.h0 + clock / 365, p.r, entry, c)
        v = p[cp + ("pub" if public else "iv")]
        fixed_iv += price(p.S, K, p.h, p.r, v0, c)
        time_only += price(p.S0, K, p.h, p.r, v0, c)
        val = price(p.S0, K, p.h, p.r, v, c)
        fixed_spot += val
        lower += val.fillna(np.maximum(c * (p.S0 - K * np.exp(-p.r * p.h)), 0))
    return {
        "iv_fixed": fixed_iv,
        "spot_fixed": fixed_spot,
        "time_only": time_only,
        "spot_possible": lower,
    }


q = pd.DataFrame({"actual": actual})
for name, val in scenarios().items():
    p[name] = val
    q[name] = first(p.call + p.put - val >= p.goal)
p["uncertain"] = unknown & (p.spot_possible <= p.budget)
print(
    "possible unknown",
    p.uncertain.sum(),
    p.loc[p.uncertain, ["roll", "day", "budget", "spot_possible"]],
)
print(q[q.spot_fixed != q.spot_possible])


def tab(q):
    rows = []
    for group, m in [
        ("all", q.actual >= 0),
        ("hit", q.actual > 0),
        ("early", q.actual.between(1, 2)),
        ("later", q.actual > 2),
        ("none", q.actual == 0),
    ]:
        a = q.actual[m]
        for k in q.columns[1:]:
            t = q[k][m]
            delay = t[t > a] - a[t > a]
            rows.append(
                [
                    group,
                    k,
                    len(t),
                    (t > 0).sum(),
                    t.between(1, 2).sum(),
                    (t == 0).sum(),
                    ((t > a) & (a > 0)).sum(),
                    ((t == a) & (a > 0)).sum(),
                    ((t < a) & (t > 0)).sum(),
                    delay.median() if (a > 0).all() else np.nan,
                ]
            )
    return pd.DataFrame(
        rows,
        columns=[
            "group",
            "scenario",
            "n",
            "hits",
            "early",
            "no_signal",
            "delayed",
            "same",
            "faster",
            "median_delay",
        ],
    )


early = actual.between(1, 2)
f = q.apply(lambda t: t.between(1, 2))
print(f[early].value_counts())
print("diff pp", (f.spot_fixed[early].sum() - f.iv_fixed[early].sum()) * 100 / 133)

assert q.spot_fixed.equals(q.spot_possible)
q = q.drop(columns="spot_possible")
names = ["iv_fixed", "spot_fixed", "time_only"]
assert not (unknown & (p.day <= 2)).any()
tab(q).to_csv(out / "summary.csv", index=False)
# Verify the first event by scanning each contract; store dates as well.
audit = q.copy()
for k in q:
    cond = p.valid & ((p.call + p.put - (p.mark if k == "actual" else p[k])) >= p.goal)
    dates = p.loc[cond].drop_duplicates("roll").set_index("roll")
    assert q[k].equals(dates.day.reindex(q.index, fill_value=0).astype(int))
    audit[k + "_date"] = dates.date
audit.to_csv(out / "cycles.csv")
p.to_csv(out / "paths.csv", index=False)
sig = p.loc[p.day.eq(p.roll.map(actual)) & p.day.gt(0)].set_index("roll")
sig = sig.loc[early[early].index].copy()
sig["iv_gain"] = sig.iv_fixed - sig.mark
sig["spot_gain"] = sig.spot_fixed - sig.mark
sig["spot_loss_at_entry_iv"] = sig.iv_fixed - sig.time_only
sig["time_margin"] = sig.budget - sig.time_only
sig["lost_iv"] = ~f.iv_fixed
sig["lost_spot"] = ~f.spot_fixed
sig["both_iv_down"] = (sig.Civ < sig.Civ0) & (sig.Piv < sig.Piv0)
sig.to_csv(out / "early.csv")
lost = sig[sig.lost_iv]
print(
    "lost iv n,positive iv gain,spot loss,both iv down,time sufficient on signal",
    len(lost),
    (lost.iv_gain > 0).sum(),
    (lost.spot_loss_at_entry_iv > 0).sum(),
    lost.both_iv_down.sum(),
    (lost.time_margin >= 0).sum(),
)
print("actual early iv positive", (sig.iv_gain > 0).sum())
print("lost counts by day", sig.groupby("day")[["lost_iv", "lost_spot"]].sum())
print(
    "lost iv price effects med bp",
    (lost[["iv_gain", "spot_loss_at_entry_iv", "time_margin"]].div(lost.Kp, axis=0) * 1e4).median(),
)
# Post-design precision checks
sens = []


def compare(name, sc, goal):
    z = pd.DataFrame({k: first(p.call + p.put - sc[k] >= goal) for k in names})
    possible = first(p.call + p.put - sc["spot_possible"] >= goal)
    assert (possible.between(1, 2) == z.spot_fixed.between(1, 2)).all()
    e = z.apply(lambda r: r.between(1, 2))
    missed = (~e[early]).sum()
    sens.append([name, *e.sum(), *missed, (missed.iv_fixed - missed.spot_fixed) * 100 / 133])


compare("base", p, p.goal)
compare("open+0.25d", scenarios(0.25), p.goal)
compare("published_close", scenarios(public=True), p.goal)
for factor in [0.95, 1.05]:
    compare("scenario_target_x" + str(factor), p, p.goal * factor)
sens = pd.DataFrame(
    sens,
    columns=["test"] + ["early_" + k for k in names] + ["lost_" + k for k in names] + ["diff_pp"],
)
print(sens.to_string(index=False))
sens.to_csv(out / "sensitivity.csv", index=False)
contrast = (early.astype(int) * (f.spot_fixed.astype(int) - f.iv_fixed.astype(int))).values
for length in (3, 2, 6):
    rng = np.random.default_rng(4016)
    idx = rng.integers(133, size=(10000, 133))
    for i in range(1, 133):
        idx[:, i] = np.where(rng.random(10000) < 1 / length, idx[:, i], (idx[:, i - 1] + 1) % 133)
    print("block", length, np.percentile(contrast[idx].mean(axis=1) * 100, [2.5, 97.5]))
print("time_only first day", q.time_only.eq(1).sum(), "early first", q.time_only[early].eq(1).sum())
print(
    "44 valid and unknown",
    p.loc[p.roll.map(actual).eq(0), "valid"].sum(),
    (unknown & p.roll.map(actual).eq(0)).sum(),
)
