"""Run from P001. Argument is vol_forecast root."""

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

out = Path(__file__).parent
root = Path(sys.argv[1]) / "data"
files = [
    Path("runs/" + f)
    for f in [
        "R002/paths.csv",
        "R002/ledger.csv",
        "R002/summary.csv",
        "R006/paths.csv",
        "R006/iv_check/first.csv",
    ]
] + [root / "interim/k200_options.parquet"]
for file in files + [Path(__file__)]:
    with file.open("rb") as h:
        print(file.name, hashlib.file_digest(h, "sha256").hexdigest())
p, l, old, x, f = map(pd.read_csv, files[:5])
b = x[x.day == 0].set_index("roll").sort_index()
b["r0"] = f.set_index("roll").prior
assert len(b) == 133 and b.index.is_unique


def price(s, k, h, r, v, c):
    w = v * np.sqrt(h)
    d = (np.log(s / k) + r * h) / w + w / 2
    return c * (s * ndtr(c * d) - k * np.exp(-r * h) * ndtr(c * (d - w)))


def solve(s, k, h, r, px, c):
    lo = np.full(len(px), 1e-5)
    hi = np.full(len(px), 6.0)
    ok = (price(s, k, h, r, lo, c) < px) & (price(s, k, h, r, hi, c) > px)
    for _ in range(50):
        v = (lo + hi) / 2
        test = price(s, k, h, r, v, c) < px
        lo, hi = np.where(test, v, lo), np.where(test, hi, v)
    assert abs(price(s, k, h, r, v, c) - px)[ok].max() < 1e-8
    return np.where(ok, v, np.nan)


r = x.roll.map(b.r0)
x["gamma"] = x["vega"] = 0.0
x["imputed"] = 0
b["S1"] = b["repro"] = 0.0
b["spot0"] = b.S0
b["S0"] = b.theta
for cp, K, px, c in [("C", "Kc", "call", 1), ("P", "Kp", "put", -1)]:
    v = solve(b.spot0, b[K], b.h0, b.r0, b[px], c)
    assert np.isfinite(v).all()
    b[cp + "open"] = v
    for key, vol in [("S1", v), ("repro", b[cp + "pub"])]:
        b[key] += price(b.spot0, b[K], b.h0, b.r0, vol, c) - price(
            b.spot0, b[K], b.h0 - 1 / 365, b.r0, vol, c
        )
    close = solve(x.S, x[K], x.h, r, x[cp + "px"], c)
    x[cp + "close"] = close
    x["imputed"] += np.isnan(close)
    iv = x[cp + "close"].groupby(x.roll).ffill().fillna(x.roll.map(b[cp + "open"]))
    w = iv * np.sqrt(x.h)
    d = (np.log(x.S / x[K]) + r * x.h) / w + w / 2
    phi = np.exp(-d * d / 2) / np.sqrt(2 * np.pi)
    x.gamma += 0.5 * phi * x.S / (w * x.Kp)
    x.vega += 100 * x.S * phi * np.sqrt(x.h) / x.Kp
assert abs(b.repro - b.theta).max() < 1e-9 and b.S1.min() > 0
b["ratio"] = b.theta / b.S1
b["scale"] = b.ratio.shift().expanding().median().fillna(1.0)
for i in range(1, len(b)):
    assert abs(b.scale.iloc[i] - np.median(b.ratio.iloc[:i])) < 1e-12
b["S2"] = b.S1 * 0.913
b["S3"] = b.S1 * b.scale
targets = ["S0", "S1", "S2", "S3"]
b[targets + ["ratio", "scale", "r0", "Copen", "Popen", "Cpub", "Ppub", "repro"]].to_csv(
    out / "targets.csv"
)
x[["roll", "date", "day", "gamma", "vega", "imputed", "Cclose", "Pclose"]].to_csv(
    out / "risk.csv", index=False
)
print("ratio", b.ratio.median(), "scale last", b.scale.iloc[-1])


# Entry mask and observed prices remain common.
def ref(mod, code):
    return l[(l["mod"] == mod) & (l.code == code)].set_index("roll").loc[b.index]


def run(group):
    mod = "A" if group == "X" else group
    code = "XXO" if group == "X" else "OXO"
    prev = ref(mod, code)
    base = code[:2] + "X"
    never = ref(mod, base)
    rows = []
    for roll, g in p.groupby("roll"):
        g = g.reset_index(drop=True)
        a = b.loc[roll]
        e = len(g) - 1
        z = x[x.roll == roll]
        assert len(z) == e and (z.date.values == g.date.values[:-1]).all()
        active = bool(prev.loc[roll, "entered"])
        for name in targets + [base]:
            days = 0
            if active and name != base:
                hits = z.loc[z.valid & (a.call + a.put - z.mark >= a[name] * z.elapsed), "day"]
                days = int(hits.iloc[0]) if len(hits) else 0
            end = days + 1 if days else e
            cost = g["fill"][end] if days else a.pay
            opt = (a.call + a.put - cost) / a.Kp if active else 0.0
            risk = z.iloc[: end if active else 0]
            rows.append(
                [
                    group,
                    name,
                    roll,
                    int(active),
                    days,
                    g.date[days] if days else "",
                    g.date[end] if active else "",
                    end if active else 0,
                    (pd.Timestamp(g.date[end]) - pd.Timestamp(roll)).days if active else 0,
                    int(g.alt[end]) if days else 0,
                    a.cd,
                    opt * 1e4,
                    a.cd + opt,
                    risk.gamma.sum(),
                    risk.vega.sum(),
                    risk.imputed.sum(),
                ]
            )
    result = pd.DataFrame(
        rows,
        columns=[
            "group",
            "strategy",
            "roll",
            "entered",
            "day",
            "signal",
            "end",
            "sessions",
            "calendar",
            "alt",
            "cd",
            "bp",
            "ret",
            "gamma",
            "vega",
            "imputed",
        ],
    )
    for key, orig in [("S0", prev), (base, never)]:
        z = result[result.strategy == key].set_index("roll")
        assert (z.signal == orig.signal.fillna("")).all() and (z.end == orig.end.fillna("")).all()
        assert abs(z.ret - orig.ret).max() < 1e-10 and (z.alt == orig.alt).all()
    return result


def metrics(t):
    r = t.ret.to_numpy()
    y = t.bp.to_numpy() / 1e4
    nav = np.cumprod(1 + r)
    dn = np.sqrt(np.mean(np.minimum(y, 0) ** 2))
    return {
        "cagr": (nav[-1] ** (12 / len(r)) - 1) * 100,
        "mdd": (nav / np.maximum(1, np.maximum.accumulate(nav)) - 1).min() * 100,
        "sharpe": np.sqrt(12) * y.mean() / y.std(ddof=1),
        "sortino": np.sqrt(12) * y.mean() / dn if dn > 0 else np.nan,
        "mean_bp": y.mean() * 1e4,
    }


def summary(t):
    a = t[t.entered == 1]
    h = a[a.day > 0]
    return dict(
        n=len(a),
        hits=len(h),
        early=h.day.le(2).sum(),
        first=h.day.eq(1).sum(),
        signal_avg=h.day.mean(),
        held=a.sessions.mean(),
        calendar=a.calendar.mean(),
        gamma=a.gamma.sum(),
        vega=a.vega.sum(),
        imputed=a.imputed.sum(),
        alt=a.alt.sum(),
        **metrics(t),
        worst5=a.bp.nsmallest(5).mean(),
        worst5sum=a.bp.nsmallest(5).sum(),
        total_pct=(np.prod(1 + t.ret) - 1) * 100,
    )


main = run("X")
u = main[main.strategy == "S0"]
v = main[main.strategy == "S1"]
m, n = metrics(u), metrics(v)
extend = (u.day.values != v.day.values).sum() >= 5 or any(
    abs(m[k] - n[k]) >= d for k, d in zip(["cagr", "mdd", "sortino"], [0.1, 1, 0.05])
)
ledger = pd.concat([main] + ([run(k) for k in "ABC"] if extend else []), ignore_index=True)
ledger.to_csv(out / "ledger.csv", index=False)
summ = []
tails = []
changes = []
sensitivity = []
for (group, key), t in ledger.groupby(["group", "strategy"], sort=False):
    stats = summary(t)
    summ.append(dict(group=group, strategy=key, **stats))
    if key == "S0":
        orig = old[
            (old["mod"] == ("A" if group == "X" else group))
            & (old.code == ("XXO" if group == "X" else "OXO"))
        ].iloc[0]
        assert max(abs(stats[k] - orig[k]) for k in m) < 1e-7
    tails.append(t[t.entered == 1].nsmallest(5, "bp"))
    a = ledger[(ledger.group == group) & (ledger.strategy == "S0")].set_index("roll")
    w = t.set_index("roll")
    if key in targets[1:]:
        d = w.bp - a.bp
        changes.append(
            [
                group,
                key,
                ((a.day > 0) & (w.day == 0)).sum(),
                ((a.day == 0) & (w.day > 0)).sum(),
                ((a.day > 0) & (w.day > a.day)).sum(),
                ((w.day > 0) & (w.day < a.day)).sum(),
                ((a.day == w.day) & (w.day > 0)).sum(),
                (w.day != a.day).sum(),
                d.abs().idxmax(),
                d.loc[d.abs().idxmax()],
            ]
        )
        for test, remove in [
            ("full", []),
            ("no_alt", a.index[(a.alt + w.alt) > 0]),
            ("drop1", d.abs().nlargest(1).index),
            ("drop3", d.abs().nlargest(3).index),
            ("no_first", a.index[:1]),
        ]:
            a0 = metrics(a.drop(remove))
            w0 = metrics(w.drop(remove))
            sensitivity.append(
                dict(
                    group=group,
                    strategy=key,
                    test=test,
                    removed=len(remove),
                    **{k: w0[k] - a0[k] for k in m},
                )
            )
pd.concat(tails).to_csv(out / "worst5.csv", index=False)
ss = pd.DataFrame(summ)
ss.to_csv(out / "summary.csv", index=False)
cc = pd.DataFrame(
    changes,
    columns=[
        "group",
        "strategy",
        "lost",
        "new",
        "delayed",
        "faster",
        "same",
        "changed",
        "max_roll",
        "max_diff_bp",
    ],
)
cc.to_csv(out / "changes.csv", index=False)
pd.DataFrame(sensitivity).to_csv(out / "sensitivity.csv", index=False)
print(ss.round(3).to_string(index=False))
print(cc.round(2).to_string(index=False))
