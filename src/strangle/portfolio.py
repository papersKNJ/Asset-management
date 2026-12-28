"""월물의 행사가, 만기 손익, 일별 평가 및 다리별 시세 패널. 시가는 결측 시에만 종가로 대체한다."""

from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-9


def pick_strike(listed, target: float, side: str, step: float = 2.5) -> dict:
    """target에 가장 가까운 격자 행사가(같은 거리면 바깥쪽). 미상장이면 바깥쪽 다음 상장 행사가.

    side: "C"(바깥쪽 = 위) 또는 "P"(바깥쪽 = 아래).
    반환: strike, ideal(격자상 대상), tie(같은 거리), exact(target이 격자와 같음), moved("" | "outer" | "inner")."""
    listed = np.sort(np.asarray(listed, float))
    if not len(listed):
        return {"strike": np.nan, "ideal": np.nan, "tie": False, "exact": False, "moved": "none"}
    lo = np.floor(target / step + EPS) * step
    up = lo + step
    d_lo, d_up = target - lo, up - target
    exact = abs(d_lo) < 1e-7
    tie = (not exact) and abs(d_lo - d_up) < 1e-7
    if exact:
        ideal = lo
    elif tie:
        ideal = up if side == "C" else lo
    else:
        ideal = lo if d_lo < d_up else up
    if np.isclose(listed, ideal, atol=1e-7).any():
        return {
            "strike": float(ideal),
            "ideal": float(ideal),
            "tie": tie,
            "exact": exact,
            "moved": "",
        }
    outer = listed[listed > ideal] if side == "C" else listed[listed < ideal]
    if len(outer):
        k = outer.min() if side == "C" else outer.max()
        return {
            "strike": float(k),
            "ideal": float(ideal),
            "tie": tie,
            "exact": exact,
            "moved": "outer",
        }
    k = listed[np.argmin(np.abs(listed - ideal))]
    return {"strike": float(k), "ideal": float(ideal), "tie": tie, "exact": exact, "moved": "inner"}


def payoff(ST: float, Kc: float, Kp: float) -> tuple:
    return max(ST - Kc, 0.0), max(Kp - ST, 0.0)


def strangle_pnl(C0: float, P0: float, ST: float, Kc: float, Kp: float) -> float:
    """Π = (C_0 + P_0) − max(S_T − K_c, 0) − max(K_p − S_T, 0)."""
    a, b = payoff(ST, Kc, Kp)
    return C0 + P0 - a - b


def _leg_series(g: pd.DataFrame, cp: str, K: float, days: pd.DatetimeIndex) -> pd.DataFrame:
    s = g[(g["cp"] == cp) & np.isclose(g["strike"], K, atol=1e-7)].set_index("date")
    return s[["open", "close", "next_base", "volume", "iv"]].reindex(days)


def _marks(leg: pd.DataFrame, entry: float):
    """일별 평가가격과 그 출처(0 종가, 1 익일 기준가, 2 직전 값). 첫날의 직전 값은 체결가다."""
    out, src = [], []
    last = entry
    for c, b in zip(leg["close"].to_numpy(float), leg["next_base"].to_numpy(float)):
        if np.isfinite(c):
            last, k = c, 0
        elif np.isfinite(b):
            last, k = b, 1
        else:
            k = 2
        src.append(k)
        out.append(last)
    return np.array(out, float), np.array(src, int)


def build_b0(
    opt: pd.DataFrame, px: pd.DataFrame, cash: pd.Series, cycles: pd.DataFrame, bcfg: dict
):
    """실제 KRX 시세로 B0를 만든다. 옵션 시세가 있는 롤일부터, 만기일이 자료 안에 있는 주기만 값을 채운다.

    opt: 월물 옵션(열 date, cp, expiry_code, strike, open, close, next_base, volume, iv)
    반환: (주기 표, 일별 표[r_kp, r_s0, V_kp, C, P, j, n_alt]).
      주기 표 status: ok / incomplete(만기일이 자료 끝 뒤) / no_chain(롤일에 그 결제월 시세가 없음) / no_strike /
                      no_trade(한 다리라도 종일 무거래 → 제외)
      ret = Π/K_p + r_CD (SPEC), ret_s0 = Π/S_0 + r_CD (대조), ret_nav = 일별 NAV를 곱해 얻은 값(항등식 점검용).
      일별 표 n_alt = 그날 종가가 없어 다른 값으로 평가한 다리 수(0~2). 제외·미완성 주기의 날은 NaN이다."""
    k, step = float(bcfg["otm_pct"]), float(bcfg["strike_step"])
    cal = px.index
    O, H, L, Cl = (px[c].to_numpy(float) for c in ["open", "high", "low", "close"])
    cr = cash.reindex(cal).to_numpy(float)
    first = opt["date"].min()
    by_code = {c: g for c, g in opt.groupby("expiry_code")}
    day = {c: np.full(len(cal), np.nan) for c in ["r_kp", "r_s0", "V_kp", "C", "P", "j", "n_alt"]}
    rows = {}
    for j, p in cycles.iterrows():
        T, code = p["roll"], p["code"]
        if T < first:
            continue
        s = int(p["i_roll"])
        S0 = O[s]
        base = {"code": code, "roll": T, "expiry": p["expiry"], "h": p["h"], "S0": S0}
        if not p["complete"]:
            rows[j] = base | {"status": "incomplete"}
            continue
        e = int(p["i_exp"])
        g = by_code.get(code)
        g = g[(g["date"] >= T) & (g["date"] <= cal[e])] if g is not None else None
        g0 = g[g["date"] == T] if g is not None else None
        if g0 is None or not len(g0):
            rows[j] = base | {"status": "no_chain"}
            continue
        pc = pick_strike(g0.loc[g0["cp"] == "C", "strike"].to_numpy(), S0 * (1 + k), "C", step)
        pp = pick_strike(g0.loc[g0["cp"] == "P", "strike"].to_numpy(), S0 * (1 - k), "P", step)
        Kc, Kp = pc["strike"], pp["strike"]
        base |= {
            "K_c": Kc,
            "K_p": Kp,
            "target_c": S0 * (1 + k),
            "target_p": S0 * (1 - k),
            "tie_c": pc["tie"],
            "tie_p": pp["tie"],
            "exact_c": pc["exact"],
            "exact_p": pp["exact"],
            "moved_c": pc["moved"],
            "moved_p": pp["moved"],
        }
        if not (np.isfinite(Kc) and np.isfinite(Kp)):
            rows[j] = base | {"status": "no_strike"}
            continue
        days = cal[s : e + 1]
        lc, lp = _leg_series(g, "C", Kc, days), _leg_series(g, "P", Kp, days)
        ent = {}
        for name, leg in (("C", lc), ("P", lp)):
            o, c = float(leg["open"].iloc[0]), float(leg["close"].iloc[0])
            ent[name] = (
                (o, "open")
                if np.isfinite(o)
                else ((c, "close") if np.isfinite(c) else (np.nan, "none"))
            )
        base |= {
            "C0": ent["C"][0],
            "P0": ent["P"][0],
            "src_c": ent["C"][1],
            "src_p": ent["P"][1],
            "C0_close": float(lc["close"].iloc[0]),
            "P0_close": float(lp["close"].iloc[0]),
            "iv_c": float(lc["iv"].iloc[0]),
            "iv_p": float(lp["iv"].iloc[0]),
        }
        if "none" in (ent["C"][1], ent["P"][1]):
            rows[j] = base | {"status": "no_trade"}
            continue
        C0, P0 = ent["C"][0], ent["P"][0]
        prem = C0 + P0
        ST = Cl[e]
        pay_c, pay_p = payoff(ST, Kc, Kp)
        mc, sc = _marks(lc, C0)
        mp, sp = _marks(lp, P0)
        mc[-1], mp[-1] = pay_c, pay_p  # 만기일은 내재가치로 정산
        sc[-1] = sp[-1] = 0
        G = np.cumprod(1 + cr[s : e + 1])
        V = {tag: G + (prem - (mc + mp)) / D for tag, D in (("kp", Kp), ("s0", S0))}
        for tag, nav in V.items():
            day[f"r_{tag}"][s : e + 1] = nav / np.r_[1.0, nav[:-1]] - 1
        day["V_kp"][s : e + 1] = V["kp"]
        day["C"][s : e + 1], day["P"][s : e + 1], day["j"][s : e + 1] = mc, mp, j
        day["n_alt"][s : e + 1] = (sc > 0).astype(int) + (sp > 0).astype(int)
        n_in = len(days) - 1  # 만기일(정산)을 뺀 평가일 수
        pnl = strangle_pnl(C0, P0, ST, Kc, Kp)
        r_cd = float(G[-1] - 1)
        hi, lo = H[s : e + 1].max(), L[s : e + 1].min()
        vol0 = (lc["volume"].fillna(0) == 0) | (lp["volume"].fillna(0) == 0)
        rows[j] = base | {
            "status": "ok",
            "prem": prem,
            "ST": ST,
            "pay_c": pay_c,
            "pay_p": pay_p,
            "pnl": pnl,
            "r_cd": r_cd,
            "ret": pnl / Kp + r_cd,
            "ret_s0": pnl / S0 + r_cd,
            "ret_nav": float(V["kp"][-1] - 1),
            "mark_close": int((sc[:n_in] == 0).sum() + (sp[:n_in] == 0).sum()),
            "mark_base": int((sc[:n_in] == 1).sum() + (sp[:n_in] == 1).sum()),
            "mark_ffill": int((sc[:n_in] == 2).sum() + (sp[:n_in] == 2).sum()),
            "vol0_days": int(vol0.iloc[:n_in].sum()),
            "Y_exp": float((ST < Kp - prem) or (ST > Kc + prem)),
            "Y_path": float((hi > Kc) or (lo < Kp)),
            "Y_range": float((hi - lo) / S0),
        }
    tab = pd.DataFrame.from_dict(rows, orient="index").rename_axis("j")
    daily = pd.DataFrame(day, index=cal)
    return tab, daily


def leg_panel(opt: pd.DataFrame, px: pd.DataFrame, tab: pd.DataFrame, cycles: pd.DataFrame) -> dict:
    """주기 j → 일별 표(색인 = 진입일 ~ 만기일). 열: S(지수 종가), Co, Cc, Cm(평가가격), Cv(거래량), Po, Pc, Pm, Pv.

    평가가격은 엔진(_marks)과 같다: 종가 → 그날 익일 기준가 → 직전 값. 만기일 평가가격은 내재가치."""
    cal = px.index
    by_code = {c: g for c, g in opt.groupby("expiry_code")}
    out = {}
    for j, p in tab.iterrows():
        cy = cycles.loc[j]
        s, e = int(cy["i_roll"]), int(cy["i_exp"])
        days = cal[s : e + 1]
        g = by_code[p["code"]]
        g = g[(g["date"] >= days[0]) & (g["date"] <= days[-1])]
        lc, lp = _leg_series(g, "C", p["K_c"], days), _leg_series(g, "P", p["K_p"], days)
        mc, _ = _marks(lc, p["C0"])
        mp, _ = _marks(lp, p["P0"])
        mc[-1], mp[-1] = p["pay_c"], p["pay_p"]
        out[j] = pd.DataFrame(
            {
                "S": px["close"].to_numpy(float)[s : e + 1],
                "Co": lc["open"].to_numpy(float),
                "Cc": lc["close"].to_numpy(float),
                "Cm": mc,
                "Cv": lc["volume"].to_numpy(float),
                "Po": lp["open"].to_numpy(float),
                "Pc": lp["close"].to_numpy(float),
                "Pm": mp,
                "Pv": lp["volume"].to_numpy(float),
            },
            index=days,
        )
    return out
