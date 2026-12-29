"""R009 A. R004 / R007의 기존 일별 CSV를 읽고 별도의 새 디렉터리에만 기록한다.
python R009_A.py runs runs/R009_A
python R009_A.py --self-test
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def spread(c1, c2, k1, k2, disc):
    width = disc * (k2 - k1)
    diff = c1 - c2
    return np.maximum(0.0, np.maximum(-diff, diff - width))


def classify(loss, var, start, end):
    # Positive start/end mean the corresponding call market mark exceeds the reference.
    hit = loss > var
    a = loss + start <= var
    b = loss - end <= var
    c = loss + start - end <= var
    return np.select(
        [~hit & ~c, ~hit & c, hit & ~c, a & b, a, b],
        ["added", "no_hit", "remains", "either", "start_only", "end_only"],
        default="joint",
    )


def selftest():
    v = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    L = np.array([2.0, 2.0, 2.0, 2.0, 2.0, 0.0, 0.0])
    start = np.array([-1.0, 0.0, -1.0, -0.6, 0.0, 2.0, 0.0])
    end = np.array([0.0, 1.0, 1.0, 0.4, 0.0, 0.0, 0.0])
    assert list(classify(L, v, start, end)) == [
        "start_only",
        "end_only",
        "either",
        "joint",
        "remains",
        "added",
        "no_hit",
    ]
    np.testing.assert_allclose(
        spread(np.array([10.0, 8.0, 13.0]), 9.0, 100.0, 102.0, 1.0), [0, 1, 2]
    )
    print("OK: threshold equality, seven cases, spread bounds")


def run(root, out, official=True):
    a = pd.read_csv(root / "R004/legs.csv", parse_dates=["date", "expiry"])
    b = pd.read_csv(
        root / "R004/daily.csv", parse_dates=["date", "expiry"], index_col="date"
    )
    z = pd.read_csv(
        root / "R007/daily.csv", parse_dates=["date", "next_date"], index_col="date"
    )
    assert b.index.is_unique and b.index.is_monotonic_increasing and z.index.is_unique
    assert z.index.isin(b.index).all()
    assert (b.index.to_series().shift(-1).loc[z.index] == z.next_date).all()
    assert (
        a.groupby("date").size().eq(2).all()
        and not a.duplicated(["date", "strike"]).any()
    )
    a = a.sort_values(["date", "strike"])
    pair = [a.iloc[i::2].set_index("date").loc[b.index] for i in range(2)]
    for i, g in enumerate(pair):
        assert g.expiry.equals(b.expiry)
        np.testing.assert_allclose(g.strike, b["k" + str(i + 1)])
        np.testing.assert_allclose(g.quantity, -b.n / 2)
    assert (b.k1 < b.k2).all()
    disc = np.exp(-b.rate * b.dte / 365)
    raw = (pair[0].mark + pair[1].mark) / 2
    ref = (pair[0].theory + pair[1].theory) / 2
    v = spread(pair[0].mark, pair[1].mark, b.k1, b.k2, disc)
    scale = 10000 * b.n.loc[z.index] / b.nav.loc[z.index]
    roll = z.next_date.eq(b.expiry.loc[z.index])
    assert roll.equals(z.roll.astype(bool))
    assert ((b.expiry.shift(-1).loc[z.index] == b.expiry.loc[z.index]) | roll).all()
    for g in pair:
        assert ((g.code == g.code.shift(-1)).loc[z.index] | roll).all()
    start = (raw - ref).loc[z.index] * scale
    end = (raw - ref).shift(-1).loc[z.index].mask(roll, 0.0) * scale
    assert np.isfinite(start).all() and np.isfinite(end).all()
    np.testing.assert_allclose(start - end, z.basis, atol=1e-7, rtol=1e-10)
    np.testing.assert_allclose(
        z.loss, (-b.pnl.shift(-1) * 10000 / b.nav).loc[z.index], atol=1e-7
    )
    deep = z.moneyness > 0.05
    hit = z.loss > z["var"]
    assert (hit == z.hit).all()
    cf = z.loss + start - end
    np.testing.assert_array_equal(cf > z["var"], z.model_hit)
    assert (
        z.both_removed == (hit & (cf <= z["var"]) & (z.loss + z.alt_basis <= z["var"]))
    ).all()
    if official:
        assert (
            len(z),
            hit.sum(),
            deep.sum(),
            (deep & hit).sum(),
            (deep & z.both_removed).sum(),
        ) == (2426, 40, 56, 13, 11)
        assert (deep & ~hit & (cf > z["var"])).sum() == 1
    d = z[
        [
            "next_date",
            "loss",
            "var",
            "hit",
            "both_removed",
            "proxy",
            "end_proxy",
            "min_volume",
            "roll",
            "dte",
            "moneyness",
            "net_delta",
            "basis",
            "alt_basis",
        ]
    ].copy()
    d["expiry"] = b.expiry
    d["deep"] = deep
    d["start_bp"] = start
    d["end_bp"] = end
    d["loss_replace_start"] = z.loss + start
    d["loss_replace_end"] = z.loss - end
    d["loss_replace_both"] = cf
    d["group"] = classify(z.loss, z["var"], start, end)
    d["both_over"] = cf > z["var"]
    d["only_close_hit"] = hit & ~d.both_over
    d["only_ref_hit"] = ~hit & d.both_over
    d["spread_t_pt"] = v
    d["spread_t1_pt"] = v.shift(-1).loc[z.index].mask(roll)
    d["spread_t_flag"] = d.spread_t_pt > 1e-8
    d["excess_bp"] = (z.loss - z["var"]).clip(lower=0)
    d["ref_excess_bp"] = (cf - z["var"]).clip(lower=0)
    d["avg_call_shift_needed_pt"] = d.excess_bp / scale
    # Do not shift within the filtered R007 dates. Compare the same calls only.
    for n in (1, 2, 5):
        future = b.index.to_series().shift(-1 - n).loc[z.index]
        ok = future.lt(d.expiry)
        g = (raw - ref).shift(-1 - n).loc[z.index].where(ok) * scale
        d[f"gap_after_{n}_bp"] = g
        d[f"reversal_after_{n}_bp"] = (end - g).where(~roll)
    assert not (roll & z.both_removed & (start >= 0)).any()
    s = d[deep]
    keys = [
        "hit",
        "only_close_hit",
        "only_ref_hit",
        "both_removed",
        "both_over",
        "spread_t_flag",
        "excess_bp",
        "ref_excess_bp",
    ]
    by = s.groupby("expiry")[keys].sum()
    by["n"] = s.groupby("expiry").size()
    by["pf_without_cycle"] = (s.hit.sum() - by.hit) / (len(s) - by.n).replace(0, np.nan)
    by["removed_without_cycle"] = s.both_removed.sum() - by.both_removed
    cross = (
        s.groupby(["roll", "proxy", "end_proxy", "group"], observed=True)
        .size()
        .rename("n")
    )
    out.mkdir(parents=True, exist_ok=False)
    for name, table in [
        ("daily", d),
        ("deep", s),
        ("events", s[s.hit]),
        ("cycle", by),
        ("counts", cross),
    ]:
        table.to_csv(out / (name + ".csv"))
    print("Deep ITM totals")
    print(s[keys].sum())
    print("Deep ITM, both R007 references remove exception")
    print(s[s.both_removed].groupby(["roll", "group"]).size())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="?", type=Path)
    p.add_argument("out", nargs="?", type=Path)
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        selftest()
    elif args.runs and args.out:
        run(args.runs, args.out)
    else:
        p.error("Provide runs and a new output path, or --self-test")
