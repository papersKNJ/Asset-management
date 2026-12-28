"""예측이 설명하는 밤사이·장중 변동과 실제 발동일의 변화."""

from __future__ import annotations

import numpy as np
import pandas as pd


def open_check(vk_ohlc: pd.DataFrame, pred1: pd.Series, lo, hi, skip=()) -> pd.DataFrame:
    """예측한 하루 변화(원점 t−1)가 결정일 t의 VKOSPI 변화 가운데 어느 구간을 맞히는가.

    밤사이 = ln(시가_t / 종가_{t−1}), 장중 = ln(종가_t / 시가_t), 하루 = 둘의 합. 규칙 1이 시가에 되사면 남는 것은 장중 몫이다."""
    import statsmodels.api as sm

    o, c = np.log(vk_ohlc["open"].astype(float)), np.log(vk_ohlc["close"].astype(float))
    d = pd.DataFrame(
        {
            "pred": pred1.shift(1),
            "밤사이(전날 종가→시가)": o - c.shift(1),
            "장중(시가→종가)": c - o,
            "하루(종가→종가)": c - c.shift(1),
        }
    )
    d = d[(d.index >= pd.Timestamp(lo)) & (d.index <= pd.Timestamp(hi))].dropna()
    for s in skip:
        i = vk_ohlc.index.get_loc(pd.Timestamp(s))
        d = d.drop(index=[x for x in vk_ohlc.index[i : i + 2] if x in d.index])
    rows = {}
    for k in d.columns[1:]:
        r = sm.OLS(d[k], sm.add_constant(d["pred"])).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
        rows[k] = {
            "일수": int(r.nobs),
            "상관": float(d[k].corr(d["pred"])),
            "기울기": float(r.params["pred"]),
            "HAC t": float(r.tvalues["pred"]),
            "R²": float(r.rsquared),
            "변화의 표준편차": float(d[k].std()),
        }
    return pd.DataFrame(rows).T


def fire_day_moves(vk_ohlc: pd.DataFrame, fire: pd.DataFrame, lo, hi) -> pd.DataFrame:
    """발동한 날과 아닌 날의 VKOSPI 밤사이·장중 변화 평균(로그 × 100)."""
    o, c = np.log(vk_ohlc["open"].astype(float)), np.log(vk_ohlc["close"].astype(float))
    d = pd.DataFrame(
        {
            "fire": fire["fire"],
            "valid": fire["valid"],
            "밤사이": 100 * (o - c.shift(1)),
            "장중": 100 * (c - o),
        }
    )
    d = d[(d.index >= pd.Timestamp(lo)) & (d.index <= pd.Timestamp(hi)) & d["valid"]].dropna()
    g = d.groupby(d["fire"].map({True: "발동한 날", False: "발동하지 않은 날"}))
    return pd.DataFrame(
        {
            "일수": g.size(),
            "밤사이 평균(%)": g["밤사이"].mean(),
            "장중 평균(%)": g["장중"].mean(),
            "장중 중앙값(%)": g["장중"].median(),
            "장중 > 0 비율": g["장중"].apply(lambda v: float((v > 0).mean())),
        }
    )
