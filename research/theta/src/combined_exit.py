"""Paired 2x2x2 reproduction. The reference workbook is read only by compare.py."""

import sys
from pathlib import Path

sys.path.append(str(Path(sys.argv[1]) / ".venv/Lib/site-packages"))
import numpy as np
import pandas as pd
from arch.bootstrap import StationaryBootstrap

out = Path(__file__).resolve().parents[1] / "runs/R002"
paths = pd.read_csv(out / "paths.csv", parse_dates=["date"], float_precision="round_trip")
states = pd.read_csv(out / "states.csv")
codes = ["XXX", "OXX", "XOX", "XXO", "OOX", "OXO", "XOO", "OOO"]
groups = list(paths.groupby("roll", sort=True))
N = len(groups)
assert N == 133
cd = np.array([g.cd.iloc[0] for _, g in groups])
idx = np.array([x[0][0] for x in StationaryBootstrap(3, np.arange(N), seed=0).bootstrap(2000)])
ks = np.random.default_rng(0).choice(np.arange(21, len(states) - 21), 1000, replace=False)


def metrics(r, c):
    x = r - c
    dn = np.sqrt(np.mean(np.minimum(x, 0) ** 2, axis=-1))
    mu = x.mean(axis=-1)
    nav = np.cumprod(1 + r, axis=-1)
    dd = (nav / np.maximum(1, np.maximum.accumulate(nav, axis=-1)) - 1).min(axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.where(dn > 1e-15, mu * np.sqrt(12) / dn, np.where(abs(mu) < 1e-15, 0, np.inf))
        sh = mu * np.sqrt(12) / x.std(axis=-1, ddof=1)
    return np.array(
        [(nav[..., -1] ** (12 / r.shape[-1]) - 1) * 100, dd * 100, sh, s, mu * 1e4, dn * 1e4]
    )


def ci(x):
    f = x[np.isfinite(x)]
    return [*np.quantile(f, [0.05, 0.95]), len(f)]


def prob(x):
    z = x[1:]
    z = z[~np.isnan(z)]
    return (1 + (z >= x[0] - 1e-12).sum()) / (1 + len(z))


led = []
summ = []
pairs = []
orders = []
leave = []
cross = {}
for mod in "ABC":
    z = states[mod].to_numpy()
    Z = np.vstack([z, z[(np.arange(len(z))[None, :] - ks[:, None]) % len(z)]])
    returns = {k: [] for k in codes}
    order = {"XOO": np.zeros(4, int), "OOO": np.zeros(4, int)}
    for j, (roll, g) in enumerate(groups):
        g = g.reset_index(drop=True)
        b = g.iloc[0]
        e = len(g) - 1
        start = int(b.pos)
        assert (
            states.date.iloc[start : start + e + 1].values == g.date.dt.strftime("%Y-%m-%d").values
        ).all()
        block = Z[:, start - 1] == 1
        flips = np.diff(Z[:, start - 1 : start + e], axis=1) == 1
        rg = np.where(flips.any(1), flips.argmax(1), e)
        gain = b.call + b.put - g.mark
        hit = np.flatnonzero(
            (gain >= b.theta * (g.date - b.date).dt.days)
            & (g.skip == 0)
            & (g.index > 0)
            & (g.index < e)
        )
        th = hit[0] if len(hit) else e
        prices = np.r_[g.fill.values[1:], b.pay]
        for k in codes:
            rest = block & (k[0] == "O")
            day = np.minimum(rg if k[1] == "O" else np.full_like(rg, e), th if k[2] == "O" else e)
            r = np.where(rest, b.cd, b.cd + (b.call + b.put - prices[day]) / b.Kp)
            returns[k].append(r)
            t = day[0]
            event = (
                "cash"
                if rest[0]
                else "expiry"
                if t == e
                else "both"
                if k in order and t == rg[0] == th
                else "regime"
                if t == rg[0] and k[1] == "O"
                else "theta"
            )
            if k in order and not rest[0]:
                order[k][["regime", "theta", "both", "expiry"].index(event)] += 1
            exit_i = min(t + 1, e)
            led.append(
                [
                    mod,
                    k,
                    roll,
                    int(block[0]),
                    rg[0] if rg[0] < e else -1,
                    th if th < e else -1,
                    int(not rest[0]),
                    event,
                    "" if rest[0] or t == e else g.date[t].date(),
                    "" if rest[0] else g.date[exit_i].date(),
                    0 if rest[0] or t == e else int(g.alt[exit_i]),
                    b.cd,
                    r[0],
                ]
            )
    for k, o in order.items():
        orders.append([mod, k, sum(o), *o])
    R = {k: np.array(a).T for k, a in returns.items()}
    M = {k: metrics(r, cd) for k, r in R.items()}
    B = {k: metrics(r[0, idx], cd[idx]) for k, r in R.items()}
    cross[mod] = (M, B)
    for k in codes:
        y = R[k][0] - cd
        summ.append(
            [
                mod,
                k,
                sum(row[6] for row in led if row[:2] == [mod, k]),
                *M[k][:, 0],
                prob(M[k][3]) if "O" in k[:2] else np.nan,
                *ci(B[k][3] - B["XXX"][3]),
                sum(y < 0),
                100 * y.min(),
            ]
        )
        for l in codes:
            if sum(a != b for a, b in zip(k, l)) != 1 or k.count("O") >= l.count("O"):
                continue
            delta = M[l] - M[k]
            with np.errstate(invalid="ignore"):
                boot = B[l] - B[k]
            pairs.append(
                [
                    mod,
                    k,
                    l,
                    *delta[:, 0],
                    *ci(boot[3]),
                    *ci(boot[0])[:2],
                    *ci(boot[1])[:2],
                    prob(delta[3]) if "O" in l[:2] else np.nan,
                ]
            )
            if (k, l) == ("OXO", "OOO"):
                dr = (R[l][0] - R[k][0]) * 100
                i = np.argmax(abs(dr))
                keep = np.arange(N) != i
                sub = metrics(R[l][0, keep], cd[keep]) - metrics(R[k][0, keep], cd[keep])
                leave.append([mod, groups[i][0], dr[i], dr.sum(), dr[keep].sum(), *sub[:4]])


def save(name, rows, cols):
    df = pd.DataFrame(rows, columns=cols.split())
    df.to_csv(out / (name + ".csv"), index=False)
    return df


ledger = save("ledger", led, "mod code roll block rg theta entered event signal end alt cd ret")
for k in ["XXX", "XXO"]:
    for col in ["entered", "event", "signal", "end", "alt", "ret"]:
        assert ledger[ledger.code == k].groupby("roll")[col].nunique(dropna=False).eq(1).all()
save("summary", summ, "mod code n cagr mdd sharpe sortino mean_bp down_bp p lo hi finite neg worst")
save(
    "effects",
    pairs,
    "mod src dest cagr mdd sharpe sortino mean_bp down_bp lo hi finite c_lo c_hi m_lo m_hi p",
)
save("order", orders, "mod code n regime theta both expiry")
print(save("leave", leave, "mod roll diff total remain cagr mdd sharpe sortino"))


def effect(key):
    m, b = cross[key]
    return m["OOX"][3, 0] - m["XOX"][3, 0], b["OOX"][3] - b["XOX"][3]


x, y = effect("B")
a, b = effect("C")
print("B-C", x - a, ci(y - b))
