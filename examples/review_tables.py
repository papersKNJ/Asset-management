"""Build the public aggregate tables from two local replication runs."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from strangle.metrics import PPY, metric_matrix


def summarize(returns: pd.Series, cash: pd.Series) -> dict:
    """Use cycle IDs to align cash before calculating downside deviation."""
    if returns.index.has_duplicates or not returns.index.equals(cash.index):
        raise ValueError("Return and cash cycles do not match")
    excess = (returns - cash).to_numpy(float)
    if not np.isfinite(excess).all():
        raise ValueError("Incomplete cycle returns")
    m = metric_matrix(returns, cash)
    return {
        "월물 수": len(excess),
        "현금 하회": int((excess < 0).sum()),
        "CAGR": m["cagr"][0],
        "현금 CAGR": metric_matrix(cash, cash)["cagr"][0],
        "평균 초과수익(연)": excess.mean() * PPY,
        "하방편차(연)": np.sqrt(np.mean(np.minimum(excess, 0) ** 2) * PPY),
        "MDD(주기 말)": m["mdd"][0],
        "Sharpe": m["sharpe"][0],
        "Sortino": m["sortino"][0],
    }


def regime_summary(regime: Path) -> pd.DataFrame:
    data = pd.read_csv(regime / "paths/cost_0.csv", index_col="j")
    cash = pd.read_csv(regime / "paths/months.csv", index_col="j").r_cd
    rows = []
    for (name, rule), d in data.groupby(["regime", "rule"], sort=False):
        rows.append(
            {
                "국면": name,
                "규칙": rule,
                "진입": int((~d.rest).sum()),
                "청산": int(d.exit.sum()),
                **summarize(d.ret, cash),
            }
        )
    return pd.DataFrame(rows)


def vkospi_summary(vkospi: Path) -> pd.DataFrame:
    paths = vkospi / "paths"
    pre = pd.read_csv(paths / "preopen.csv", index_col="j")
    rows = []
    for width, subset in pre.groupby("portfolio", sort=False):
        hold = pd.read_csv(paths / f"portfolio_{width}.csv", index_col="j")
        diff = pd.read_csv(paths / f"entry_{width}.csv", index_col="j")
        for name, ret in [
            ("항상 매도", hold.ret),
            ("DIFF", diff.loc[diff.model == "Ridge", "ret"]),
        ]:
            rows.append({"폭": width, "규칙": name, **summarize(ret, hold.r_cd)})
        chosen = subset.loc[(subset.model == "Ridge") & (subset.q == 0.95)]
        for name, d in chosen.groupby("variant", sort=False):
            rows.append({"폭": width, "규칙": "PRE " + name, **summarize(d.ret, hold.r_cd)})
    return pd.DataFrame(rows)


def build(runs: Path, dest: Path) -> None:
    # Only listed aggregate tables may leave the private run directory.
    selected = {
        "regime": {
            "07": "unwind",
            "23": "theta",
            "43": "costs",
            "58": "widths",
            "60": "attribution",
        },
        "vkospi": {"08": "monthly", "13": "preopen", "20": "reversal_posthoc"},
    }
    for study, choices in selected.items():
        folder = dest / study
        folder.mkdir(exist_ok=True, parents=True)
        run = runs / study
        summary = regime_summary(run) if study == "regime" else vkospi_summary(run)
        summary.to_csv(folder / "summary.csv", index=False, float_format="%.9g")
        for number, name in choices.items():
            (source,) = (run / "tables").glob(f"tab_*_{number}_*.csv")
            frame = pd.read_csv(source).rename(
                columns={"Unnamed: 0": "포트폴리오", "Unnamed: 1": "규칙"}
            )
            frame.to_csv(folder / f"{name}.csv", index=False, float_format="%.9g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build(args.runs, args.out)
