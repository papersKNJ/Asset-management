"""비교용 손절 및 만기까지의 누적 시간가치 감소 규칙. 고정 세타 기준은 theta 모듈에 있다."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..pricing import bs_price


def theta_decay(p: pd.Series, days: pd.DatetimeIndex, r: float, q=0.0) -> np.ndarray:
    """D_t = Σ_다리 [BS(S0, K, τ_0, σ) − BS(S0, K, τ_t, σ)]. 지수 S0와 다리별 진입 IV(σ)를 고정한다. τ = 달력일수/365."""
    tau = np.maximum((p["expiry"] - days).days.to_numpy(float), 0.0) / 365.0
    S0, ivc, ivp = float(p["S0"]), float(p["iv_c"]) / 100.0, float(p["iv_p"]) / 100.0
    V = bs_price(S0, p["K_c"], tau, r, q, ivc, 1) + bs_price(S0, p["K_p"], tau, r, q, ivp, -1)
    return V[0] - V


def exit_fill(d: pd.DataFrame, i: int) -> tuple:
    """i일 청산가(두 다리 합)와 대체한 다리 수. 다리마다 시가 → 그날 종가 → 그날 평가가격."""
    tot, alt = 0.0, 0
    for o, c, m in (("Co", "Cc", "Cm"), ("Po", "Pc", "Pm")):
        a, b = d[o].iloc[i], d[c].iloc[i]
        if np.isfinite(a):
            tot += a
        else:
            alt += 1
            tot += b if np.isfinite(b) else d[m].iloc[i]
    return tot, alt


def run_exit(p: pd.Series, d: pd.DataFrame, rule: dict, r_cd_rate: float = 0.0) -> dict:
    """한 주기에 중도 규칙 하나를 적용한다.

    rule: {"kind": "SL"|"SLb"|"TH", "k"|"m": 배수, "same_close": bool, "last10": bool, "wait": 5}
    반환: exit(청산했나), i_check(걸린 확인일, 진입일 = 0), i_exit(청산일), exit_value(두 다리 청산가 합),
          pnl(청산 손익, 청산하지 않으면 만기 손익), pnl_hold(만기 손익), skipped(거래량 0이라 건너뛴 확인일 수), alt(대체한 다리 수)"""
    prem = float(p["C0"] + p["P0"])
    n = len(d)
    e = n - 1
    V = (d["Cm"] + d["Pm"]).to_numpy(float)
    vol0 = ~((d["Cv"].fillna(0).to_numpy() > 0) & (d["Pv"].fillna(0).to_numpy() > 0))
    S = d["S"].to_numpy(float)
    pnl_hold = float(prem - V[e])
    kind = rule["kind"]
    D = theta_decay(p, d.index, r_cd_rate) if kind == "TH" else None
    start = int(rule.get("wait", 5)) if kind == "TH" else 0
    skipped = 0
    for t in range(start, e):  # 만기일(e)에는 확인하지 않는다
        if kind == "TH" and rule.get("last10") and (e - t) > 10:
            continue
        if vol0[t]:
            skipped += 1
            continue
        if kind == "SL":
            hit = V[t] - prem >= float(rule["k"]) * prem
        elif kind == "SLb":
            hit = (S[t] >= p["K_c"]) or (S[t] <= p["K_p"])
        else:
            hit = prem - V[t] >= float(rule["m"]) * D[t]
        if hit:
            if rule.get("same_close"):
                val, alt, ie = float(V[t]), 0, t
            else:
                val, alt = exit_fill(d, t + 1)
                ie = t + 1
            return {
                "exit": True,
                "i_check": t,
                "i_exit": ie,
                "exit_value": val,
                "pnl": prem - val,
                "pnl_hold": pnl_hold,
                "skipped": skipped,
                "alt": alt,
            }
    return {
        "exit": False,
        "i_check": np.nan,
        "i_exit": e,
        "exit_value": float(V[e]),
        "pnl": pnl_hold,
        "pnl_hold": pnl_hold,
        "skipped": skipped,
        "alt": 0,
    }


def apply_rule(tab: pd.DataFrame, panel: dict, rule: dict, cd_rate: dict) -> pd.DataFrame:
    """모든 주기에 규칙을 적용한 표. ret = pnl/K_p + r_CD, foregone = (만기 손익 − 청산 손익)/K_p."""
    rows = {}
    for j, p in tab.iterrows():
        o = run_exit(p, panel[j], rule, cd_rate.get(j, 0.0))
        o["ret"] = o["pnl"] / p["K_p"] + p["r_cd"]
        o["foregone"] = (o["pnl_hold"] - o["pnl"]) / p["K_p"]
        o["hold_days"] = int(o["i_exit"])
        o["cal_days_left"] = int((p["expiry"] - panel[j].index[o["i_exit"]]).days)
        rows[j] = o
    return pd.DataFrame.from_dict(rows, orient="index")


REFERENCE_RULES = {
    "SL-2 (기준)": {"kind": "SL", "k": 2},
    "SL-b": {"kind": "SLb"},
    "TH-1 (기준)": {"kind": "TH", "m": 1.0, "wait": 5},
}
