"""실제 경로와 원형 이동 경로에 같은 의사결정 시점과 체결 규칙을 적용한다."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .reference import exit_fill

CELLS = {"나": (False, True), "다": (True, False), "라": (True, True)}  # 칸 → (진입 필터, 언와인드)
CELL_NAMES = {
    "가": "(가) 항상 매도·만기",
    "나": "(나) 언와인드만",
    "다": "(다) 진입 필터만",
    "라": "(라) 둘 다",
}


def prep_cycles(tab: pd.DataFrame, panel: dict, cal: pd.DatetimeIndex) -> list:
    """주기마다 시뮬레이션에 쓸 배열.

    mark[i] = i일 종가의 두 다리 평가가격 합(만기일은 내재가치). xfill[i] = i일 시가에 되살 때의 값(다리마다 시가 → 종가 → 평가가격),
    xalt[i] = 시가가 없어 대체한 다리 수."""
    out = []
    for j, p in tab.iterrows():
        d = panel[j]
        n = len(d)
        xfill, xalt = np.full(n, np.nan), np.zeros(n, int)
        for i in range(1, n):
            xfill[i], xalt[i] = exit_fill(d, i)
        i0 = int(cal.get_loc(d.index[0]))
        out.append(
            {
                "j": j,
                "i0": i0,
                "n": n,
                "days": d.index,
                "expiry": p["expiry"],
                "prem": float(p["C0"] + p["P0"]),
                "pay": float(p["pay_c"] + p["pay_p"]),
                "Kp": float(p["K_p"]),
                "r_cd": float(p["r_cd"]),
                "mark": (d["Cm"] + d["Pm"]).to_numpy(float),
                "xfill": xfill,
                "xalt": xalt,
                "vol0": ~((d["Cv"].fillna(0).to_numpy() > 0) & (d["Pv"].fillna(0).to_numpy() > 0)),
            }
        )
    return out


def span(cyc: list) -> tuple:
    """국면 행렬이 덮는 달력 구간 [off, hi]. off = 첫 롤일의 전날."""
    return min(c["i0"] for c in cyc) - 1, max(c["i0"] + c["n"] - 1 for c in cyc)


def first_trigger(prev0, Bc, e: int, confirm=1) -> np.ndarray:
    """확인일 t ∈ [0, e−1] 가운데 처음 발동한 날(없으면 −1). 행마다 하나의 국면 경로.

    prev0: (R,) 진입 전날의 국면. Bc: (R, n) 진입일부터의 국면. 발동 = 진입 뒤에 시작된(직전이 0인) 나쁜 국면이 confirm일 이어진 날."""
    Bc = np.atleast_2d(np.asarray(Bc))
    prev = np.atleast_1d(np.asarray(prev0)) == 1
    run = np.zeros(len(prev), int)
    out = np.full(len(prev), -1)
    for t in range(int(e)):
        cur = Bc[:, t] == 1
        run = np.where(cur, np.where(~prev, 1, np.where(run > 0, run + 1, 0)), 0)
        hit = (run >= int(confirm)) & (out < 0)
        out[hit] = t
        prev = cur
    return out


def cell_matrix(
    cyc: list, Z, off: int, entry: bool, unwind: bool, confirm=1, same_close=False
) -> dict:
    """국면 경로 행렬 Z(R × L, 열 0 = 달력 위치 off)에 한 칸의 규칙을 적용한다. 반환: ret, rest, t_check (R × 주기 수)."""
    Z = np.atleast_2d(np.asarray(Z, float))
    first, last = span(cyc)
    if off < 0 or off > first or off + Z.shape[1] <= last:
        raise ValueError("Regime history must cover the previous close through expiry")
    if confirm < 1:
        raise ValueError("At least one confirmation day is required")
    R, M = Z.shape[0], len(cyc)
    ret, rest, tchk = np.empty((R, M)), np.zeros((R, M), bool), np.full((R, M), -1)
    for m, c in enumerate(cyc):
        k0 = c["i0"] - off
        prev0, Bc = Z[:, k0 - 1], Z[:, k0 : k0 + c["n"]]
        pnl = np.full(R, c["prem"] - c["pay"])
        if unwind:
            t = first_trigger(prev0, Bc, c["n"] - 1, confirm)
            hit = t >= 0
            xv = (
                c["mark"][np.where(hit, t, 0)]
                if same_close
                else c["xfill"][np.where(hit, t + 1, 1)]
            )
            pnl = np.where(hit, c["prem"] - xv, pnl)
            tchk[:, m] = t
        if entry:
            rest[:, m] = prev0 == 1
        ret[:, m] = c["r_cd"] + np.where(rest[:, m], 0.0, pnl / c["Kp"])
        tchk[rest[:, m], m] = -1
    return {"ret": ret, "rest": rest, "t_check": tchk}


def cell_detail(
    cyc: list, B, off: int, entry: bool, unwind: bool, confirm=1, same_close=False
) -> pd.DataFrame:
    """관측 국면으로 한 칸을 돌린 주기별 표. foregone = (만기 손익 − 실현 손익)/K_p(되산 주기만 0이 아니다)."""
    L = span(cyc)[1] - off + 1
    o = cell_matrix(
        cyc, np.asarray(B, float)[off : off + L], off, entry, unwind, confirm, same_close
    )
    rows = {}
    for m, c in enumerate(cyc):
        t, z = int(o["t_check"][0, m]), bool(o["rest"][0, m])
        ex = t >= 0
        ie = (t if same_close else t + 1) if ex else c["n"] - 1
        hold = c["prem"] - c["pay"]
        pnl = (
            0.0
            if z
            else ((c["prem"] - (c["mark"][t] if same_close else c["xfill"][t + 1])) if ex else hold)
        )
        rows[c["j"]] = {
            "ret": float(o["ret"][0, m]),
            "rest": z,
            "exit": ex,
            "i_check": t if ex else np.nan,
            "i_exit": ie,
            "pnl": pnl,
            "pnl_hold": hold,
            "foregone": (hold - pnl) / c["Kp"] if ex else 0.0,
            "alt": int(0 if (same_close or not ex) else c["xalt"][t + 1]),
            "hold_days": 0 if z else ie,
            "days": c["n"] - 1,
            "cal_days_left": int((c["expiry"] - c["days"][ie]).days) if ex else 0,
            "legs": 0 if z else (4 if ex else 2),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def daily_series(cyc: list, det: pd.DataFrame, cash: pd.Series, cal: pd.DatetimeIndex) -> pd.Series:
    """한 칸의 일별 평가 NAV 수익률. V_t = G_t + (프리미엄 − X_t)/K_p, X_t = 평가가격(되산 뒤에는 청산가), 쉰 주기는 V_t = G_t."""
    cr = cash.reindex(cal).to_numpy(float)
    out = np.full(len(cal), np.nan)
    for c in cyc:
        r = det.loc[c["j"]]
        s, n = c["i0"], c["n"]
        G = np.cumprod(1.0 + cr[s : s + n])
        if r["rest"]:
            V = G
        else:
            X = c["mark"].copy()
            if r["exit"]:
                X[int(r["i_exit"]) :] = c["prem"] - r["pnl"]
            V = G + (c["prem"] - X) / c["Kp"]
        out[s : s + n] = V / np.r_[1.0, V[:-1]] - 1.0
    return pd.Series(out, index=cal)


def placebo_matrix(B, off: int, L: int, reps=1000, seed=0) -> np.ndarray:
    """평가 구간의 국면 수열을 원형 이동시킨 행렬(reps × L). 이동 폭은 21 ~ L−21 가운데 무작위(겹치지 않게)."""
    if L <= 42 or reps < 1:
        raise ValueError("Circular shift needs at least 43 days and one draw")
    seg = np.asarray(B, float)[off : off + L]
    rng = np.random.default_rng(seed)
    ks = rng.choice(np.arange(21, L - 21), size=min(int(reps), L - 42), replace=False)
    return seg[(np.arange(L)[None, :] - ks[:, None]) % L]
