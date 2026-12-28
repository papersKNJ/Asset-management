"""두 다리의 호가 단위에 따른 진입·청산 비용과 손익분기점. 신호는 비용 차감 전 판단한다."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..metrics import PPY, metric_matrix


def tick_size(date, price, tick_table):
    """기간별 호가단위 표(config.cost.tick_table)에서 그 날짜·가격의 호가단위(pt)."""
    row = None
    for r in tick_table:  # start 오름차순
        if pd.Timestamp(r["start"]) <= date:
            row = r
    if row is None:
        return np.nan
    return row["above"] if price >= row["threshold"] else row["below"]


def leg_ticks(tab: pd.DataFrame, panel: dict, cyc: list, tick_table: list) -> dict:
    """주기마다 두 다리의 호가단위 합(pt). e = 진입(롤일 시가의 C0, P0), x[i] = i일에 되살 때(다리마다 시가 → 종가 → 평가가격의 값으로 정한다)."""

    out = {}
    for c in cyc:
        p, d = tab.loc[c["j"]], panel[c["j"]]
        e = tick_size(c["days"][0], float(p["C0"]), tick_table) + tick_size(
            c["days"][0], float(p["P0"]), tick_table
        )
        x = np.full(c["n"], np.nan)
        for i in range(1, c["n"]):
            tot = 0.0
            for o, cl, m in (("Co", "Cc", "Cm"), ("Po", "Pc", "Pm")):
                a, b = d[o].iloc[i], d[cl].iloc[i]
                tot += tick_size(
                    c["days"][i],
                    float(a if np.isfinite(a) else (b if np.isfinite(b) else d[m].iloc[i])),
                    tick_table,
                )
            x[i] = tot
        out[c["j"]] = {"e": float(e), "x": x}
    return out


def cost_cycles(cyc: list, lt: dict, ticks: float) -> list:
    """다리마다 편도 ticks틱의 호가 비용을 넣은 주기 배열.

    팔 때는 ticks틱 낮게 받으므로 프리미엄이 줄고, 되살 때는 ticks틱 높게 주므로 청산가가 는다. 만기 정산(pay)에는 비용이 없다.
    prem_trig = 비용을 넣지 않은 프리미엄(세타 청산의 조건 판정용). 쉰 주기는 prem을 쓰지 않으므로 비용이 0이다."""
    return [
        c
        | {
            "prem": c["prem"] - ticks * lt[c["j"]]["e"],
            "xfill": c["xfill"] + ticks * lt[c["j"]]["x"],
            "prem_trig": c["prem"],
            "ticks": ticks,
        }
        for c in cyc
    ]


def hold_returns(cyc: list) -> np.ndarray:
    """(가) 항상 매도·만기 보유의 주기 수익률(주기 배열의 프리미엄 기준)."""
    return np.array([c["r_cd"] + (c["prem"] - c["pay"]) / c["Kp"] for c in cyc])


def cost_of(det: pd.DataFrame, cyc: list, lt: dict) -> pd.DataFrame:
    """주기별 1틱 비용(수익률 단위). entry = 판 주기의 진입 비용, exit = 되산 주기의 청산 비용. n틱의 수익률 = 0틱 수익률 − n × (entry + exit)."""
    rows = {}
    for c in cyc:
        r = det.loc[c["j"]]
        sold, ex = not bool(r["rest"]), bool(r["exit"])
        rows[c["j"]] = {
            "entry": lt[c["j"]]["e"] / c["Kp"] if sold else 0.0,
            "exit": lt[c["j"]]["x"][int(r["i_exit"])] / c["Kp"] if ex else 0.0,
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def cost_sweep(r0, cost1, rc, ticks: list) -> pd.DataFrame:
    """틱 수별 점추정(CAGR·Sortino·Sharpe·MDD). r0 = 0틱 주기 수익률, cost1 = 주기별 1틱 비용(수익률 단위). 판단이 비용에 따라 바뀌지 않을 때만 맞다."""
    r0, cost1, rc = np.asarray(r0, float), np.asarray(cost1, float), np.asarray(rc, float)
    rows = {}
    for n in ticks:
        m = metric_matrix(r0 - n * cost1, rc)
        rows[n] = {
            "CAGR": float(m["cagr"][0]),
            "Sortino": float(m["sortino"][0]),
            "Sharpe": float(m["sharpe"][0]),
            "MDD(주기 말)": float(m["mdd"][0]),
        }
    return pd.DataFrame(rows).T.rename_axis("틱")


def breakeven_ticks(r0, cost1, target: float, hi=50.0) -> float:
    """CAGR이 target과 같아지는 틱 수. 0틱에서 이미 target 이하면 0, hi틱에서도 넘으면 inf, 비용이 없는 칸(전부 쉼)이면 NaN."""
    from scipy.optimize import brentq

    r0, cost1 = np.asarray(r0, float), np.asarray(cost1, float)
    f = lambda n: float(np.prod(1.0 + r0 - n * cost1) ** (PPY / len(r0)) - 1.0) - float(target)
    if not (cost1 > 0).any():
        return np.nan
    if f(0.0) <= 0:
        return 0.0
    if f(hi) > 0:
        return np.inf
    return float(brentq(f, 0.0, hi, xtol=1e-6))
