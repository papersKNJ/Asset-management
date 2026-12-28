"""R008 H017. Run from P001 with vol_forecast as argument."""

import hashlib
import sys
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

out = Path(__file__).parent
d = Path(sys.argv[1]) / "data/interim"
files = [
    Path("runs/" + f)
    for f in ["R007/ledger.csv", "R007/targets.csv", "R006/paths.csv", "R005/overnight.csv"]
] + [d / "k200_options.parquet", d / "k200_ohlc.parquet"]
for f in files + [Path(__file__)]:
    with f.open("rb") as h:
        print(f.name, hashlib.file_digest(h, "sha256").hexdigest())
l, t, p, prior = map(pd.read_csv, files[:4])
l = l[(l.group == "X") & l.strategy.isin(["S0", "S1"]) & (l.day > 0)]
z = l.merge(
    p.drop(columns=["alt", "cd"]),
    left_on=["roll", "signal", "day"],
    right_on=["roll", "date", "day"],
    validate="m:1",
).merge(t[["roll", "S1", "r0"]], on="roll", validate="m:1")
assert len(z) == 171 and z.valid.all() and not z.duplicated(["strategy", "roll"]).any()
z["scale"] = 1e4 / z.Kp
z["target"] = np.where(z.strategy == "S0", z.theta, z.S1) * z.elapsed * z.scale
z["profit"] = (z.call + z.put - z.mark) * z.scale
z["buffer"] = z.profit - z.target
ends = p.set_index(["roll", "date"]).loc[list(zip(z.roll, z.end))]
assert (ends.day.values == z.day + 1).all()
z["gap"] = (z.mark - ends["fill"].values) * z.scale
z["margin"] = z.bp - z.target
z["shortfall"] = (-z.margin).clip(lower=0)
z["miss"] = z.margin < 0
assert z.buffer.min() >= -1e-8 and abs(z.profit + z.gap - z.bp).max() < 1e-7
z["days"] = (pd.to_datetime(z.end) - pd.to_datetime(z.signal)).dt.days
z["tau"] = ends.h.values
s = pd.read_parquet(files[5])
z["nextS"] = s.open.loc[pd.to_datetime(z.end)].values
o = (
    pd.read_parquet(
        files[4],
        columns=["kind", "date", "expiry", "cp", "strike", "open", "volume", "close", "iv"],
    )
    .query("kind=='monthly'")
    .set_index(["date", "expiry", "cp", "strike"])
)
assert o.index.is_unique
for cp, k in [("C", z.Kc), ("P", z.Kp)]:
    nextrow = o.reindex(
        pd.MultiIndex.from_arrays(
            [pd.to_datetime(z.end), pd.to_datetime(z.expiry), [cp] * len(k), k]
        )
    )
    z[cp + "next"] = nextrow.open.values
    z[cp + "nextVol"] = nextrow.volume.values
assert ((z.Cnext.isna() | z.Pnext.isna()) == (z.alt > 0)).all()
z["thin"] = z[["Cvol", "Pvol", "CnextVol", "PnextVol"]].min(axis=1) <= 1
valid = z[z.alt == 0].copy()
assert (abs(valid.Cpx + valid.Ppx - valid.mark) < 1e-9).all()


def attribution(mode, cp, c):
    a = valid
    k = a["K" + cp.lower()].values
    s = a.S.values
    u = a.nextS.values
    h = a.h.values
    j = a.tau.values + (0.25 / 365 if mode == "clock" else 0)
    r = (a.r0 if mode == "cd" else a.r).values

    def price(h, s, v):
        w = v * np.sqrt(h)
        d = (np.log(s / k) + r * h) / w + w / 2
        return c * (s * ndtr(c * d) - k * np.exp(-r * h) * ndtr(c * (d - w)))

    def solve(h, s, px):
        lo = np.full(len(h), 1e-5)
        hi = np.full(len(h), 6.0)
        for _ in range(55):
            mid = (lo + hi) / 2
            less = price(h, s, mid) < px
            lo, hi = np.where(less, mid, lo), np.where(less, hi, mid)
        assert abs(price(h, s, mid) - px).max() < 1e-8
        return mid

    start = a[cp + "px"].values
    end = a[cp + "next"].values
    v = solve(h, s, start)
    y = solve(j, u, end)
    w = v * np.sqrt(h)
    d = (np.log(s / k) + r * h) / w + w / 2
    phi = np.exp(-d * d / 2) / np.sqrt(2 * np.pi)
    delta = c * ndtr(c * d)
    gamma = phi / (s * w)
    theta = -s * phi * v / (2 * np.sqrt(h)) - c * r * k * np.exp(-r * h) * ndtr(c * (d - w))
    vega = s * phi * np.sqrt(h)
    f = a[["strategy", "roll", "signal", "end", "S", "nextS"]].copy()
    for col, val in {
        "cp": cp,
        "K": k,
        "start": start,
        "end_px": end,
        "iv0": v,
        "iv1": y,
        "delta": delta,
        "gamma": gamma,
        "theta": theta,
        "vega": vega,
    }.items():
        f[col] = val
    for col, val in {
        "D": -delta * (u - s),
        "G": -0.5 * gamma * (u - s) ** 2,
        "T": theta * (j - h),
        "V": -vega * (y - v),
        "net": start - end,
    }.items():
        f[col] = val * a.scale
    f["E"] = f.net - f[["D", "G", "T", "V"]].sum(axis=1)
    states = [[h, j], [s, u], [v, y]]
    costs = {i: price(*[pair[(i >> b) & 1] for b, pair in enumerate(states)]) for i in range(8)}
    for col in ["time", "spot", "iv"]:
        f[col] = 0.0
    for order in permutations(range(3)):
        i = 0
        for bit in order:
            m = i | (1 << bit)
            f[["time", "spot", "iv"][bit]] += (costs[i] - costs[m]) * a.scale / 6
            i = m
    f["nonlinear"] = f.spot - f.D
    f["iv_first"] = (costs[0] - costs[4]) * a.scale
    f["iv_last"] = (costs[3] - costs[7]) * a.scale
    return f


channels = ["D", "G", "V", "nonlinear", "iv", "iv_first", "iv_last"]
cols = ["D", "G", "T", "V", "E", "net", "time", "spot", "iv", "nonlinear", "iv_first", "iv_last"]
rows = []
stats = []
for mode in ["base", "clock", "cd"]:
    legs = pd.concat([attribution(mode, "C", 1), attribution(mode, "P", -1)])
    q = z.join(legs.groupby(level=0)[cols].sum())
    assert (q.net - q.gap).abs().max() < 1e-6 and (
        q.time + q.spot + q.iv - q.gap
    ).abs().max() < 1e-6
    q["defer"] = q.miss & (q.E.abs() > q.shortfall)
    for k in channels:
        q["save_" + k] = (-q[k]).clip(lower=0).clip(upper=q.shortfall)
        q["recover_" + k] = q.miss & (q["save_" + k] >= q.shortfall - 1e-8)
    for key, g in q.groupby("strategy"):
        a = g[g.alt == 0]
        for label, m in [
            ("all", g),
            ("observed", a),
            ("miss", a[a.miss]),
            ("resolved", a[a.miss & ~a.defer]),
            ("no_single", a[a.miss & ~a.thin]),
            ("no_july", a[a.miss & (a.roll != "2026-07-10")]),
        ]:
            stats.append(
                dict(
                    eligible=len(m[m.alt == 0]),
                    mode=mode,
                    strategy=key,
                    sample=label,
                    n=len(m),
                    miss=m.miss.sum(),
                    loss=(m.bp < 0).sum(),
                    **m[["target", "profit", "buffer", "gap", "bp", "shortfall"] + cols]
                    .mean()
                    .to_dict(),
                )
            )
            if label in ("all", "observed"):
                continue
            for k in channels:
                rows.append(
                    {
                        "mode": mode,
                        "strategy": key,
                        "sample": label,
                        "n": len(m),
                        "channel": k,
                        "recovered": m["recover_" + k].sum(),
                        "saved": m["save_" + k].sum(),
                        "deficit": m.shortfall.sum(),
                        "pct": m["save_" + k].sum() / m.shortfall.sum() * 100,
                    }
                )
    if mode == "base":
        comp = (
            q.query("strategy=='S0'")
            .set_index("roll")
            .join(prior.set_index("roll"), suffixes=("", "_old"))
        )
        for key, old in zip(
            ["gap", "D", "G", "T", "V", "E", "time", "spot", "iv"],
            ["gap_old", "D_old", "G_old", "T_old", "V_old", "E_old", "A", "B", "C"],
        ):
            assert (comp[key] - comp[old]).abs().max() < 1e-6
        assert comp.miss.sum() == 9 and (comp.miss == comp.miss_old).all()
        legs.to_csv(out / "legs.csv", index=False)
        report = q[
            [
                "strategy",
                "roll",
                "signal",
                "end",
                "days",
                "alt",
                "Cvol",
                "Pvol",
                "CnextVol",
                "PnextVol",
                "thin",
                "target",
                "profit",
                "buffer",
                "gap",
                "bp",
                "margin",
                "shortfall",
                "miss",
                "defer",
                "S",
                "nextS",
            ]
            + cols
            + [k for k in q if k.startswith(("recover_", "save_"))]
        ]
        report.to_csv(out / "cycles.csv", index=False)
        report[report.miss].to_csv(out / "misses.csv", index=False)
        print(report[report.miss][["strategy", "roll", "Cvol", "Pvol", "CnextVol", "PnextVol"]])
        same = report.query("strategy=='S1'").merge(
            report.query("strategy=='S0'"), on=["roll", "signal"]
        )
        print("paired", len(same), pd.crosstab(same.miss_x, same.miss_y))
        for key, g in report.groupby("strategy"):
            print(
                key,
                "median gap",
                g.gap.median(),
                "top3 share",
                g.shortfall.nlargest(3).sum() / g.shortfall.sum(),
            )
        print(o.loc[(pd.Timestamp("2026-07-13"), pd.Timestamp("2026-08-13"), "P", 1155.0), :])
pd.DataFrame(rows).to_csv(out / "recovery.csv", index=False)
pd.DataFrame(stats).to_csv(out / "summary.csv", index=False)
print(
    pd.DataFrame(rows).query("mode=='base' and sample=='no_july'").round(2).to_string(index=False)
)
