"""예측 원점과 주문일을 구분한다. 예측 자체는 외부 입력이다."""

from __future__ import annotations

import numpy as np
import pandas as pd


def pred_change(fc: pd.DataFrame, model: str) -> pd.Series:
    """원점 t의 예측 변화 ŷ − ln VKOSPI_t."""
    return (fc[model] - fc["x"]).rename(model)


def diff_rest(pred21: pd.Series, tab: pd.DataFrame, threshold=0.0) -> pd.DataFrame:
    """규칙 2. 롤일 T의 판단 = 원점 T−1의 예측 변화 > 임계이면 쉰다(1). 예측이 없으면 NaN."""
    cal, v = pred21.index, pred21.to_numpy(float)
    o = tab["i_roll"].to_numpy(int) - 1
    if (
        (o < 0).any()
        or (o + 1 >= len(cal)).any()
        or not cal[o + 1].equals(pd.DatetimeIndex(tab["roll"]))
    ):
        raise ValueError("Roll dates require an aligned previous trading day")
    x = v[o]
    return pd.DataFrame(
        {
            "roll": tab["roll"].to_numpy(),
            "origin": cal[o],
            "pred": x,
            "rest": np.where(np.isfinite(x), (x > threshold).astype(float), np.nan),
        },
        index=tab.index,
    )


def fire_days(pred1: pd.Series, q: float, min_obs=252) -> pd.DataFrame:
    """규칙 1의 발동. 색인 = 결정일 t. pred = 원점 t−1의 예측 변화, thr = 원점 ≤ t−2 예측의 확장창 q분위, fire = pred ≥ thr."""
    thr = pred1.shift(1).expanding(min_obs).quantile(q)
    d = pd.DataFrame({"pred": pred1, "thr": thr}).shift(1)  # 원점 t−1 → 결정일 t
    d["fire"] = (d["pred"] >= d["thr"]) & d["pred"].notna() & d["thr"].notna()
    d["valid"] = d["pred"].notna() & d["thr"].notna()
    return d


def signal_leak(
    pred21: pd.Series, pred1: pd.Series, tab: pd.DataFrame, dates, q: float, min_obs: int, seed=0
) -> pd.DataFrame:
    """롤일 T마다 원점 ≥ T의 예측 수열을 뒤섞어도 T의 두 판단(규칙 2의 휴식, 규칙 1의 발동)이 같아야 한다."""
    rng = np.random.default_rng(seed)
    cal = pred21.index
    full2, full1 = diff_rest(pred21, tab).set_index("roll")["rest"], fire_days(pred1, q, min_obs)
    rows = []
    for d in dates:
        T = pd.Timestamp(d)

        def scr(s, origin=T):
            s = s.copy()
            m = np.flatnonzero(cal >= origin)
            s.iloc[m] = s.iloc[rng.permutation(m)].to_numpy() + rng.normal(0, 0.3, len(m))
            return s

        a2 = diff_rest(scr(pred21), tab).set_index("roll")["rest"]
        a1 = fire_days(scr(pred1), q, min_obs)
        rows.append(
            {
                "롤일": T.date(),
                "규칙 2 휴식(원자료)": full2.get(T, np.nan),
                "규칙 2 휴식(바꾼 자료)": a2.get(T, np.nan),
                "규칙 1 발동(원자료)": bool(full1.loc[T, "fire"]),
                "규칙 1 발동(바꾼 자료)": bool(a1.loc[T, "fire"]),
                "규칙 1 임계 같은가": bool(np.isclose(full1.loc[T, "thr"], a1.loc[T, "thr"])),
                "다음 날은 달라지는가": bool(
                    not np.isclose(full1["pred"].shift(-1).loc[T], a1["pred"].shift(-1).loc[T])
                ),
            }
        )
    out = pd.DataFrame(rows)
    out["같은가"] = (
        (out["규칙 2 휴식(원자료)"] == out["규칙 2 휴식(바꾼 자료)"])
        & (out["규칙 1 발동(원자료)"] == out["규칙 1 발동(바꾼 자료)"])
        & out["규칙 1 임계 같은가"]
    )
    return out
