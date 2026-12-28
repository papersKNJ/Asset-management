"""발표 지수와 직접 구성한 양매도의 동일 월물 비교."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..inference import boot_diff, boot_index, verdict


def index_returns(level: pd.Series, cycles: pd.DataFrame, idx, cal: pd.DatetimeIndex) -> tuple:
    """공표 지수의 주기 수익률(직전 만기일 종가 → 이번 만기일 종가, 색인 = 주기)과 그 주기들에 속한 날의 일별 수익률(나머지 날은 NaN)."""
    lv = level.astype(float).reindex(cal).to_numpy(float)
    a, b = (
        cycles.loc[list(idx), "i_roll"].to_numpy(int) - 1,
        cycles.loc[list(idx), "i_exp"].to_numpy(int),
    )
    r = pd.Series(lv[b] / lv[a] - 1.0, index=list(idx))
    d = np.full(len(cal), np.nan)
    day = np.r_[np.nan, lv[1:] / lv[:-1] - 1.0]
    for x, y in zip(a, b):
        d[x + 1 : y + 1] = day[x + 1 : y + 1]
    return r, pd.Series(d, index=cal)


def versus(r, bench, rc, jcfg: dict, p=np.nan, held=0.5, tag="지수") -> dict:
    """한 칸 − 벤치마크: Sortino·Sharpe·CAGR·MDD 차이와 짝 표본 정상 부트스트랩 구간, 판정(구간 하한 > 0, p < 기준)."""
    r, bench, rc = (np.asarray(a, float) for a in (r, bench, rc))
    bt = jcfg["boot"]
    ci = boot_diff(
        r,
        bench,
        rc,
        boot_index(len(r), bt["block"], int(bt["reps"]), int(bt["seed"])),
        float(bt["level"]),
    )
    v = verdict(ci.loc["Sortino", "하한"], p, held, jcfg)
    out = {
        "Sortino(칸)": ci.loc["Sortino", "규칙"],
        f"Sortino({tag})": ci.loc["Sortino", "B0"],
        "차이": ci.loc["Sortino", "차이"],
        "90% 하한": ci.loc["Sortino", "하한"],
        "90% 상한": ci.loc["Sortino", "상한"],
        "p(무작위 국면)": p,
        "판정": v["판정"],
    }
    for k, name in (("Sharpe", "Sharpe"), ("CAGR", "CAGR"), ("MDD(주기 말)", "MDD")):
        out |= {
            f"{name} 차이": ci.loc[k, "차이"],
            f"{name} 하한": ci.loc[k, "하한"],
            f"{name} 상한": ci.loc[k, "상한"],
        }
    return out


def track(own, pub) -> dict:
    """자체 구성 대 공표 지수의 주기 수익률 대조."""
    x, y = np.asarray(own, float), np.asarray(pub, float)
    return {
        "주기": len(x),
        "상관": float(np.corrcoef(x, y)[0, 1]),
        "차이 평균(bp)": 1e4 * float((x - y).mean()),
        "차이 절댓값 평균(bp)": 1e4 * float(np.abs(x - y).mean()),
        "차이 최대 절댓값(bp)": 1e4 * float(np.abs(x - y).max()),
    }
