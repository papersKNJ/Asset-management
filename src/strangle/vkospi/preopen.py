"""개장 전 발동, 체결 이연, 재진입과 원형 이동 대조군."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import inference
from ..metrics import metric_matrix


def prep_cycles(tab: pd.DataFrame, panel: dict) -> list:
    """주기마다 시뮬레이션에 쓸 배열. fill = 그날 두 다리를 거래하는 값(다리마다 시가 → 종가), can = 두 다리 모두 그날 체결이 있다."""
    out = []
    for j, p in tab.iterrows():
        d = panel[j]
        legs = [
            np.where(np.isfinite(d[o].to_numpy(float)), d[o].to_numpy(float), d[c].to_numpy(float))
            for o, c in (("Co", "Cc"), ("Po", "Pc"))
        ]
        can = np.isfinite(legs[0]) & np.isfinite(legs[1])
        out.append(
            {
                "j": j,
                "fill": np.where(can, legs[0] + legs[1], np.nan),
                "can": can,
                "prem": float(p["C0"] + p["P0"]),
                "pay": float(p["pay_c"] + p["pay_p"]),
                "Kp": float(p["K_p"]),
                "r_cd": float(p["r_cd"]),
                "i0": int(p["i_roll"]),
                "n": len(d),
            }
        )
    return out


def sim_cycle(c: dict, fire: np.ndarray, reenter: bool) -> tuple:
    """한 주기. fire[i] = 진입일을 0으로 센 i일 개장 전의 발동. 반환: (손익 pt, 되산 횟수, 다시 판 횟수, 거래한 다리 수, 비운 날 수, 미룬 날 수, 첫 청산일)."""
    e, fill, can = c["n"] - 1, c["fill"], c["can"]
    pos = not fire[0]
    pnl = c["prem"] if pos else 0.0
    legs, n_exit, n_re, deferred, pending = (2 if pos else 0), 0, 0, 0, False
    out_days, first = (0 if pos else 1), (-1 if pos else 0)
    for i in range(1, e + 1):
        if pos:
            if fire[i] or pending:
                if can[i]:
                    pnl -= fill[i]
                    pos, pending = False, False
                    n_exit += 1
                    legs += 2
                    first = i if first < 0 else first
                else:
                    pending = True
                    deferred += 1
        elif reenter and i < e and not fire[i] and can[i]:
            pnl += fill[i]
            pos = True
            n_re += 1
            legs += 2
        if not pos:
            out_days += 1
    if pos:
        pnl -= c["pay"]
    return pnl, n_exit, n_re, legs, out_days, deferred, first


def apply_preopen(cyc: list, fire_cal: np.ndarray, reenter: bool) -> pd.DataFrame:
    """모든 주기에 규칙 1을 적용한 표. fire_cal = 달력 전체의 결정일 발동 배열. ret = 손익/K_p + r_CD."""
    rows = {}
    for c in cyc:
        f = fire_cal[c["i0"] : c["i0"] + c["n"]]
        pnl, n_exit, n_re, legs, out_days, deferred, first = sim_cycle(c, f, reenter)
        hold = c["prem"] - c["pay"]
        rows[c["j"]] = {
            "ret": pnl / c["Kp"] + c["r_cd"],
            "pnl": pnl,
            "pnl_hold": hold,
            "foregone": (hold - pnl) / c["Kp"],
            "skip_entry": bool(f[0]),
            "n_exit": n_exit,
            "n_reenter": n_re,
            "legs": legs,
            "extra_legs": legs - 2,
            "out_days": out_days,
            "days": c["n"],
            "deferred": deferred,
            "first_exit": first,
            "fire_days": int(f.sum()),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def placebo_preopen(
    cyc: list, fire_cal: np.ndarray, reenter: bool, rc: np.ndarray, reps=1000, seed=0
) -> dict:
    """발동일 수열을 평가 구간 안에서 원형 이동시킨 귀무(발동 비율·군집 유지). 반환: 지표별 귀무 배열."""
    a, b = min(c["i0"] for c in cyc), max(c["i0"] + c["n"] for c in cyc)
    seg = fire_cal[a:b]
    if not 1 <= reps <= len(seg) - 42:
        raise ValueError("For unique circular shifts use 1 <= reps <= number of days - 42")
    rng = np.random.default_rng(seed)
    ks = rng.choice(np.arange(21, len(seg) - 21), size=reps, replace=False)
    R = np.empty((reps, len(cyc)))
    for r, k in enumerate(ks):
        f = np.roll(seg, int(k))
        for m, c in enumerate(cyc):
            R[r, m] = (
                sim_cycle(c, f[c["i0"] - a : c["i0"] - a + c["n"]], reenter)[0] / c["Kp"]
                + c["r_cd"]
            )
    return metric_matrix(R, np.tile(rc, (reps, 1)))


def eval_preopen(
    tab: pd.DataFrame, cyc: list, fire_cal: np.ndarray, reenter: bool, jcfg: dict, reps=1000, seed=0
) -> dict:
    """규칙 1 한 줄의 성과와 판정. 기준은 항상 보유(같은 포트폴리오)."""
    res = apply_preopen(cyc, fire_cal, reenter)
    rb, rc, r = tab["ret"].to_numpy(float), tab["r_cd"].to_numpy(float), res["ret"].to_numpy(float)
    bt = jcfg["boot"]
    ci = inference.boot_diff(
        r,
        rb,
        rc,
        inference.boot_index(len(r), bt["block"], int(bt["reps"]), int(bt["seed"])),
        float(bt["level"]),
    )
    null = placebo_preopen(cyc, fire_cal, reenter, rc, reps, seed)
    obs = {k: float(v[0]) for k, v in metric_matrix(r, rc).items()}
    p = {k: inference.upper_tail_p(null[k], obs[k]) for k in obs}
    med = {k: float(np.nanmedian(null[k])) for k in obs}
    ex = res["n_exit"] > 0
    f = res.loc[ex, "foregone"]
    row = {
        "발동일 비율(보유 기간)": float(res["fire_days"].sum() / res["days"].sum()),
        "진입을 건너뛴 주기": int(res["skip_entry"].sum()),
        "되산 주기 비율": float((ex | res["skip_entry"]).mean()),
        "비운 날 비율": float(res["out_days"].sum() / res["days"].sum()),
        "추가 거래 다리(주기 평균)": float(res["extra_legs"].mean()),
        "미룬 날(체결 없음)": int(res["deferred"].sum()),
        "Sortino(규칙)": ci.loc["Sortino", "규칙"],
        "Sortino(보유)": ci.loc["Sortino", "B0"],
        "차이": ci.loc["Sortino", "차이"],
        "90% 하한": ci.loc["Sortino", "하한"],
        "90% 상한": ci.loc["Sortino", "상한"],
        "p(무작위 발동일)": p["sortino"],
        "덜 든 효과(귀무 중앙값 − 보유)": med["sortino"] - ci.loc["Sortino", "B0"],
        "시점 효과(규칙 − 귀무 중앙값)": obs["sortino"] - med["sortino"],
        "CAGR 차이": ci.loc["CAGR", "차이"],
        "MDD 차이(주기 말)": ci.loc["MDD(주기 말)", "차이"],
        "되산 뒤 들고 있었으면 나았던 비율": float((f > 0).mean()) if len(f) else np.nan,
        "놓친 손익 합(%)": 100 * float(res["foregone"].sum()),
    }
    return {"res": res, "ci": ci, "null": null, "obs": obs, "p": p, "row": row}
