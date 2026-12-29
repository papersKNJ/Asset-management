"""R009 v2 | H051 magnitude/hedge decomposition, H052–053 via R009_A, H054–055.
Use python R009_v2.py RUNS NEW_OUTPUT [--chain k200_options.parquet].
"""

import argparse
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
import R009_A
from scipy.optimize import linprog
from scipy.special import ndtr, ndtri

Z = ndtri(0.99)
NAMES = ["magnitude", "sign", "hedge", "context"]


def matched(df, comparator="ITM", volume=False):
    """One control per deep date, with replacement. No conditioning on realized losses."""
    d = df.copy()
    d["term"] = pd.cut(d.dte, [0, 1, 5, 10, np.inf], labels=False)
    d["volbin"] = (
        pd.qcut(d.sigma, 3, labels=False, duplicates="drop")
        if d.sigma.nunique() > 1
        else 0
    )
    d["volume_bin"] = pd.cut(d.min_volume, [0, 10, 100, np.inf], labels=False)
    keys = ["term", "roll", "volbin"] + (["proxy", "volume_bin"] if volume else [])
    base = d[d.money == comparator]
    rows = []
    for t, x in d[d.deep].iterrows():
        donors = base[base[keys].eq(x[keys], axis=1).all(axis=1)].sort_index()
        if donors.empty:
            continue
        dist = (
            np.abs(np.log(donors.spot / x.spot))
            + np.abs(np.log(donors.sigma / x.sigma))
            + np.abs(np.log(donors.dte / x.dte))
            + abs((donors.index - t).days) / 3650
        )
        rows.append((t, dist.idxmin(), dist.min()))
    return pd.DataFrame(rows, columns=["deep_date", "control_date", "distance"])


def switch(mag, sign, hedge, context, severity=False):
    q, h, ref_loss = context
    delta, gamma = hedge
    v = q * h * np.hypot(delta, gamma * h / np.sqrt(2))
    loss = ref_loss + sign * mag
    if severity:
        return np.maximum(loss - v, 0.0) - np.maximum(ref_loss - v, 0.0)
    return (loss > v).astype(float) - (ref_loss > v).astype(float)


def attribute(ctrl, deep, alt=False, severity=False, fixed_q=False):
    """Decompose the paired difference in signed mark-induced hit changes or tail excess."""

    def factors(x):
        m = x["alt_m" if alt else "m"].to_numpy()
        q = Z if fixed_q else x.q.to_numpy()
        return [
            abs(m),
            np.sign(m),
            (x.net_delta.to_numpy(), x.gamma_unit.to_numpy()),
            (q, x.h.to_numpy(), x.loss_pt.to_numpy() - m),
        ]

    a, b = factors(ctrl), factors(deep)

    def f(y):
        return switch(*y, severity=severity)

    parts = np.zeros((len(deep), 4))
    for order in permutations(range(4)):
        state = a.copy()
        old = f(state)
        for j in order:
            state[j] = b[j]
            new = f(state)
            parts[:, j] += (new - old) / 24
            old = new
    ans = pd.DataFrame(parts, columns=NAMES)
    ans["control_switch"], ans["deep_switch"] = f(a), f(b)
    ans["diff"] = f(b) - f(a)
    np.testing.assert_allclose(parts.sum(axis=1), ans["diff"], atol=1e-10)
    return ans


def interval(held, anchors, disc, tol=0.0):
    """Held strikes, map {strike: close}, discount. Joint bounds for mean call."""
    left, right = sorted(held)
    if not (0 < left < right and disc > 0 and tol >= 0):
        raise ValueError("invalid strikes, discount or tolerance")
    good = {
        k: c
        for k, c in anchors.items()
        if k > 0 and c > 0 and np.isfinite(k + c) and k != left and k != right
    }
    lo = sorted(k for k in good if k < left)[-2:]
    hi = sorted(k for k in good if k > right)[:2]
    if len(lo) < 2 or len(hi) < 2:
        return "missing", np.nan, np.nan
    ks = np.array(lo + [left, right] + hi)
    bounds = [
        (0, None) if k in held else (max(0, good[k] - tol), good[k] + tol) for k in ks
    ]
    slopes = np.diff(np.eye(len(ks)), axis=0) / np.diff(ks)[:, None]
    A = np.vstack([slopes, -slopes, -np.diff(slopes, axis=0)])
    b = np.r_[np.zeros(5), np.full(5, disc), np.zeros(4)]
    c = np.array([0.0, 0.0, 0.5, 0.5, 0.0, 0.0])
    res = [
        linprog(
            s * c,
            A_ub=A,
            b_ub=b,
            bounds=bounds,
            method="highs",
            options={"primal_feasibility_tolerance": 1e-9},
        )
        for s in (1, -1)
    ]
    if any(r.status == 2 for r in res):
        return "infeasible", np.nan, np.nan
    if not all(r.success for r in res):
        raise ArithmeticError([r.message for r in res])
    return "ok", res[0].fun, -res[1].fun


def bound_loss(loss, v, obs0, obs1, bounds0, bounds1):
    a, b = bounds0
    c, d = bounds1
    low = loss + (c - obs1) - (b - obs0)
    high = loss + (d - obs1) - (a - obs0)
    if not np.isfinite([low, high]).all():
        return np.nan, np.nan, "unknown"
    if high < low - 1e-8:
        raise ArithmeticError("reversed bounds")
    return (
        low,
        high,
        "always_hit"
        if low > v + 1e-8
        else ("never_hit" if high <= v + 1e-8 else "mixed"),
    )


def h054(df, book, chain):
    """Only use traded same-expiry pairs. No extrapolation of a missing target put."""
    ch = pd.read_parquet(
        chain,
        filters=[("kind", "=", "monthly"), ("cp", "in", ["C", "P"])],
        columns=["date", "expiry", "strike", "cp", "close", "volume"],
    )
    ch = ch[(ch.volume > 0) & (ch.close > 0)].copy()
    for key in ("date", "expiry"):
        ch[key] = pd.to_datetime(ch[key])
    if ch.duplicated(["date", "expiry", "strike", "cp"]).any():
        raise ValueError("duplicate chain key")
    groups = {k: g for k, g in ch.groupby(["date", "expiry"])}

    def at(day, x):
        cc = groups.get((day, x.expiry))
        if cc is None:
            return [0, 0, False, np.nan, np.nan, np.nan, np.nan]
        c = cc[cc.cp == "C"].set_index("strike")
        p = cc[cc.cp == "P"].set_index("strike")
        held = [x.k1, x.k2]
        ok = all(k in p.index for k in held)
        a = c[["close", "volume"]].merge(
            p[["close", "volume"]],
            left_index=True,
            right_index=True,
            how="inner",
            suffixes=("_c", "_p"),
        )
        a["dist"] = abs(a.index / x.spot - 1)
        a["minvol"] = a[["volume_c", "volume_p"]].min(axis=1)
        a = (
            a[(a.dist <= 0.03) & ~a.index.isin(held)]
            .sort_values(["dist", "minvol", "strike"], ascending=[True, False, True])
            .head(5)
        )
        if len(a) < 3:
            return [len(p), len(a), ok, np.nan, np.nan, np.nan, np.nan]
        tau = x.dte / 365
        D = np.exp(-x.rate * tau)
        pre = a.close_c - a.close_p + D * a.index
        A = pre.median()
        mad = abs(pre - A).median()
        if A <= 0:
            return [len(p), len(a), ok, A, mad, np.nan, np.nan]
        K = np.array(held)
        w = np.array([x.iv1, x.iv2]) * np.sqrt(tau)
        d1 = np.log(A / (D * K)) / w + w / 2
        black = (A * ndtr(d1) - D * K * ndtr(d1 - w)).mean()
        parity = (p.loc[held, "close"].mean() + A - D * K.mean()) if ok else np.nan
        return [len(p), len(a), ok, A, mad, x.op / x.n - black, x.op / x.n - parity]

    vals = []
    for t, x in df[df.money.isin(["deepITM", "ITM", "ATM"])].iterrows():
        first = at(t, book.loc[t])
        last = (
            [np.nan, np.nan, np.nan, np.nan, np.nan, 0.0, 0.0]
            if x.roll
            else at(x.next_date, book.loc[x.next_date])
        )
        vals.append(
            [
                t,
                x.next_date,
                x.money,
                x.hit,
                x.roll,
                x.v,
                x.loss_pt,
                *first,
                *last,
                x.loss_pt + first[-2] - last[-2],
                x.loss_pt + first[-1] - last[-1],
            ]
        )
    keys = [
        k + "_" + suffix
        for suffix in ("t", "u")
        for k in ["puts", "pairs", "put_ok", "A", "mad", "black_gap", "parity_gap"]
    ]
    return pd.DataFrame(
        vals,
        columns=[
            "date",
            "next_date",
            "money",
            "hit",
            "roll",
            "v",
            "loss_pt",
            *keys,
            "black_loss",
            "parity_loss",
        ],
    )


def h055(df, book, chain):
    ch = pd.read_parquet(
        chain,
        filters=[("kind", "=", "monthly"), ("cp", "=", "C")],
        columns=["date", "expiry", "strike", "close", "volume"],
    )
    ch = ch[(ch.close > 0) & (ch.volume > 0)].copy()
    for key in ["date", "expiry"]:
        ch[key] = pd.to_datetime(ch[key])
    if ch.duplicated(["date", "expiry", "strike"]).any():
        raise ValueError("duplicate chain key")
    lookup = {
        k: dict(zip(g.strike, g.close)) for k, g in ch.groupby(["date", "expiry"])
    }
    rows = []
    for t, x in df[df.money.isin(["deepITM", "ITM", "ATM"])].iterrows():
        u = x.next_date
        p, q = book.loc[t], book.loc[u]
        held = (p.k1, p.k2)
        o0 = p.op / p.n
        o1 = q.settlement / p.n if x.roll else q.op / p.n
        for tol in [0, 0.01, 0.05]:

            def at(day, y, obs, held=held, tol=tol, p=p):
                nodes = lookup.get((day, p.expiry), {})
                if all(k in nodes for k in held):
                    np.testing.assert_allclose(
                        np.mean([nodes[k] for k in held]), obs, atol=1e-7
                    )
                else:
                    raise ValueError(
                        f"held call absent on valid day {day}, check chain version"
                    )
                return interval(held, nodes, np.exp(-y.rate * y.dte / 365), tol)

            st, a, b = at(t, p, o0)
            en, c, d = ("expiry", o1, o1) if x.roll else at(u, q, o1)
            low, high, label = bound_loss(x.loss_pt, x.v, o0, o1, (a, b), (c, d))
            rows.append(
                [
                    t,
                    u,
                    x.money,
                    x.roll,
                    x.hit,
                    tol,
                    st,
                    en,
                    o0,
                    a,
                    b,
                    o1,
                    c,
                    d,
                    x.v,
                    x.loss_pt,
                    low,
                    high,
                    label,
                ]
            )
    result = pd.DataFrame(
        rows,
        columns=[
            "date",
            "next_date",
            "money",
            "roll",
            "hit",
            "tol",
            "status_t",
            "status_u",
            "obs_t",
            "lower_t",
            "upper_t",
            "obs_u",
            "lower_u",
            "upper_u",
            "v",
            "loss_pt",
            "loss_min",
            "loss_max",
            "result",
        ],
    )

    result["min_start_adjustment"] = np.maximum(
        0, np.maximum(result.lower_t - result.obs_t, result.obs_t - result.upper_t)
    )
    result["min_loss_adjustment"] = np.maximum(
        0,
        np.maximum(result.loss_min - result.loss_pt, result.loss_pt - result.loss_max),
    )
    result["loss_width"] = result.loss_max - result.loss_min
    return result


def panel(root, out, official=True):
    R009_A.run(root, out, official=official)
    d = pd.read_csv(
        out / "daily.csv", parse_dates=["date", "next_date", "expiry"], index_col="date"
    )
    b = pd.read_csv(
        root / "R004/daily.csv", parse_dates=["date", "expiry"], index_col="date"
    )
    f = pd.read_csv(root / "R004/forecasts.csv", parse_dates=["date"]).set_index("date")
    f = f[f.valid & (f.method == "EWMA")].sort_index()
    pd.testing.assert_index_equal(d.index, f.index)
    x = b.loc[d.index]
    scale = 10000 * x.n / x.nav
    d["spot"], d["sigma"] = x.spot, f.sigma
    d["money"] = pd.cut(
        d.moneyness,
        [-np.inf, -0.05, -0.01, 0.01, 0.05, np.inf],
        labels=["deepOTM", "OTM", "ATM", "ITM", "deepITM"],
    )
    d["h"] = x.spot * f.sigma
    d["gamma_unit"] = x.gamma / x.n
    np.testing.assert_allclose(d.net_delta, x.delta / x.n, atol=1e-10)
    d["hedge"] = np.hypot(x.delta / x.n, x.gamma / x.n * d.h / np.sqrt(2))
    d["sd"] = d.h * d.hedge
    d["v"] = d["var"] / scale
    d["q"] = d.v / d.sd
    d["loss_pt"] = d.loss / scale
    d["m"], d["alt_m"] = -d.basis / scale, -d.alt_basis / scale
    d["g_t"], d["g_u"] = d.start_bp / scale, d.end_bp / scale
    d["ref_loss"] = d.loss_pt - d.m
    d["room"] = d.v - d.ref_loss
    d["abs_g"], d["abs_m"], d["abs_alt_m"] = d.g_t.abs(), d.m.abs(), d.alt_m.abs()
    d["positive_m"] = d.m.clip(lower=0)
    d["abs_m_spot_bp"] = d.abs_m / d.spot * 1e4
    d["switch"] = d.hit.astype(int) - (d.ref_loss > d.v).astype(int)
    for shock in [0.01, 0.05, 0.10, 0.20, 0.50]:
        d[f"fragile_{round(shock * 100):03d}"] = (d.room >= 0) & (d.room < shock)
    d["small_scale"] = d.sd < 0.01
    d["excess_net_pt"] = (d.loss_pt - d.v).clip(lower=0) - (-d.room).clip(lower=0)
    if (
        not np.isfinite(d[["q", "h", "hedge", "m", "alt_m", "loss_pt"]]).all().all()
        or (d.sd <= 0).any()
    ):
        raise ValueError(
            "nonpositive or undefined risk scale, review flagged dates before decomposing"
        )
    np.testing.assert_allclose(d.sd, f.partial_symmetric / Z / x.n, atol=1e-8)
    np.testing.assert_allclose(d.v, f.cornish_fisher / x.n, atol=1e-8)
    np.testing.assert_allclose(d.m, d.g_u - d.g_t, atol=1e-8)
    np.testing.assert_array_equal(d.loss_pt > d.v, d.hit)
    np.testing.assert_array_equal(d.ref_loss > d.v, d.both_over)
    return d, b


def run(root, out, chain=None, official=True):
    d, book = panel(root, out, official=official)
    d.to_csv(out / "mechanism.csv")
    fields = [
        "abs_g",
        "abs_m",
        "abs_alt_m",
        "positive_m",
        "abs_m_spot_bp",
        "h",
        "hedge",
        "sd",
        "q",
        "v",
        "room",
    ]
    stats = d.groupby("money", observed=True)[fields].quantile([0.5, 0.9])
    stats.to_csv(out / "distribution.csv")
    counts = d.groupby("money", observed=True)[
        [
            "hit",
            "both_over",
            "switch",
            "fragile_001",
            "fragile_005",
            "fragile_010",
            "fragile_020",
            "fragile_050",
            "small_scale",
        ]
    ].sum()
    counts["n"] = d.groupby("money", observed=True).size()
    counts.to_csv(out / "counts_by_money.csv")
    summaries = []
    for label, key, vol in [
        ("main", "ITM", False),
        ("atm", "ATM", False),
        ("liquidity", "ITM", True),
    ]:
        pairs = matched(d, key, vol)
        if pairs.empty:
            summaries.append({"sample": label, "n": 0})
            continue
        a = d.loc[pairs.control_date]
        b = d.loc[pairs.deep_date]
        pairs["expiry"] = b.expiry.to_numpy()
        pairs["control_expiry"] = a.expiry.to_numpy()
        pairs["B_fixed_h"] = np.hypot(
            b.net_delta.to_numpy(),
            b.gamma_unit.to_numpy() * b.h.to_numpy() / np.sqrt(2),
        ) - np.hypot(
            a.net_delta.to_numpy(),
            a.gamma_unit.to_numpy() * b.h.to_numpy() / np.sqrt(2),
        )
        # Same h, CF multiple, reference loss and adverse shock, different limit greeks only.
        for group, source in [("own", b), ("control", a)]:
            v = (
                b.q.to_numpy()
                * b.h.to_numpy()
                * np.hypot(
                    source.net_delta.to_numpy(),
                    source.gamma_unit.to_numpy() * b.h.to_numpy() / np.sqrt(2),
                )
            )
            pairs["v_" + group] = v
            room = v - b.ref_loss.to_numpy()
            for shock in [0.01, 0.05, 0.10, 0.20, 0.50]:
                pairs[f"flip_{group}_{round(shock * 100):03d}"] = (
                    (room >= 0) & (room < shock)
                ).astype(int)
        pairs["A_size"] = b.abs_m.to_numpy() - a.abs_m.to_numpy()
        pairs["A_level"] = b.abs_g.to_numpy() - a.abs_g.to_numpy()
        for k in fields + [
            "spot",
            "sigma",
            "dte",
            "net_delta",
            "gamma_unit",
            "min_volume",
            "proxy",
            "m",
            "ref_loss",
            "switch",
        ]:
            for grp, frame in [("deep", b), ("control", a)]:
                pairs[grp + "_" + k] = frame[k].to_numpy()
        for measure, alt, sev, fixed in [
            ("hit", False, False, False),
            ("alt", True, False, False),
            ("excess", False, True, False),
            ("normal_q", False, False, True),
        ]:
            parts = attribute(a, b, alt, sev, fixed)
            if measure == "hit":
                np.testing.assert_array_equal(
                    parts["diff"], b.switch.to_numpy() - a.switch.to_numpy()
                )
            for k in parts:
                pairs[measure + "_" + k] = parts[k]
            summaries.append(
                dict(
                    sample=label,
                    measure=measure,
                    n=len(pairs),
                    controls=a.index.nunique(),
                    expiries=b.expiry.nunique(),
                    **parts.mean().to_dict(),
                )
            )
        diff_cols = [
            "A_size",
            "A_level",
            "B_fixed_h",
            "hit_magnitude",
            "hit_sign",
            "hit_hedge",
            "hit_context",
        ]
        impact = []
        for e in sorted(set(pairs.expiry) | set(pairs.control_expiry)):
            ex = pairs[(pairs.expiry != e) & (pairs.control_expiry != e)]
            impact.append(
                dict(excluded=e, remaining=len(ex), **ex[diff_cols].mean().to_dict())
            )
        pd.DataFrame(impact).to_csv(out / f"leave_out_{label}.csv", index=False)
        pairs.to_csv(out / f"pairs_{label}.csv", index=False)
    pd.DataFrame(summaries).to_csv(out / "decomposition.csv", index=False)
    if chain:
        h054(d, book, chain).to_csv(out / "parity.csv", index=False)
        h055(d, book, chain).to_csv(out / "bounds.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--chain", type=Path)
    args = p.parse_args()
    run(args.runs, args.output, args.chain)
