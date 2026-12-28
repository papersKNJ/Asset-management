"""실현변동성, 고변동 확률, 분산비로 국면을 판정한다. 날짜는 관측일 기준이다."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .markov import ms_daily, ms_params


def variance_ratio(ret: pd.Series, q=5, window=252) -> pd.Series:
    """분산비 VR(q). t행 = t일까지(포함) window개 일수익률로 잰 값(Lo & MacKinlay 1988, 겹치는 q일 합, 편의 보정).

        μ = Σr / W,   σ²_a = Σ(r − μ)² / (W − 1)
        σ²_c = Σ_j (r_{j−q+1} + … + r_j − qμ)² / m,   m = q(W − q + 1)(1 − q/W)   (창 안의 q일 합 W − q + 1개)
        VR = σ²_c / σ²_a

    VR > 1 = 같은 방향 움직임이 이어짐(추세 우세), VR < 1 = 되돌림(순환 우세). 창 안에 결측이 하나라도 있으면 NaN."""
    q, W = int(q), int(window)
    if not 1 < q < W:
        raise ValueError(f"1 < q < window여야 한다: q={q}, window={W}")
    r = ret.astype(float)
    nq = W - q + 1
    A = r.rolling(W, min_periods=W).sum()
    B = (r**2).rolling(W, min_periods=W).sum()
    sq = r.rolling(q, min_periods=q).sum()
    C = sq.rolling(nq, min_periods=nq).sum()
    D = (sq**2).rolling(nq, min_periods=nq).sum()
    mu = A / W
    num = (D - 2 * q * mu * C + nq * (q * mu) ** 2) / (q * nq * (1 - q / W))
    den = (B - W * mu**2) / (W - 1)
    return (num / den).rename(f"VR{q}_W{W}")


def log_returns(close: pd.Series) -> pd.Series:
    return np.log(close.astype(float)).diff()


def rv_regime(ret: pd.Series, window=21, q=0.5, min_obs=252) -> pd.DataFrame:
    """HL-RV. value_t = t일까지 window개 수익률의 표준편차, thr_t = value_s(s ≤ t−1)의 확장창 q분위, bad = value > thr."""
    v = ret.rolling(int(window), min_periods=int(window)).std(ddof=1)
    thr = v.shift(1).expanding(int(min_obs)).quantile(float(q))
    return pd.DataFrame(
        {"value": v, "thr": thr, "bad": (v > thr).astype(float).where(v.notna() & thr.notna())}
    )


def vr_regime(ret: pd.Series, q=5, window=252, threshold=1.0, min_obs=252) -> pd.DataFrame:
    """TC-VR. value_t = 분산비 VR(q)(t일까지 window일), bad = value > 임계(숫자 또는 'median' = 과거 값의 확장창 중앙값)."""
    vr = variance_ratio(ret, int(q), int(window))
    if isinstance(threshold, str):
        if threshold != "median":
            raise ValueError(f"threshold는 숫자 또는 'median': {threshold!r}")
        thr = vr.shift(1).expanding(int(min_obs)).median()
    else:
        thr = pd.Series(float(threshold), index=ret.index)
    return pd.DataFrame(
        {"value": vr, "thr": thr, "bad": (vr > thr).astype(float).where(vr.notna() & thr.notna())}
    )


def ms_regime(pi: pd.Series, threshold=0.5) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "value": pi,
            "thr": float(threshold),
            "bad": (pi >= float(threshold)).astype(float).where(pi.notna()),
        }
    )


def regime_summary(B: dict, lo: int, hi: int, rolls: np.ndarray) -> pd.DataFrame:
    """평가 구간 [lo, hi](달력 위치)의 국면 요약. rolls = 평가 주기의 롤일 위치."""
    rows = {}
    for name, b in B.items():
        x = np.asarray(b, float)[lo : hi + 1]
        up = (x[1:] == 1) & (x[:-1] == 0)
        runs, k = [], 0
        for v in x:
            if v == 1:
                k += 1
            elif k:
                runs.append(k)
                k = 0
        if k:
            runs.append(k)
        rows[name] = {
            "일수": len(x),
            "결측": int(np.isnan(x).sum()),
            "나쁜 국면 일수 비율": float(np.nanmean(x)),
            "좋음 → 나쁨 전환 횟수": int(up.sum()),
            "연평균 전환": float(up.sum() / (len(x) / 252)),
            "나쁜 국면 지속일 평균": float(np.mean(runs)) if runs else np.nan,
            "나쁜 국면 지속일 중앙값": float(np.median(runs)) if runs else np.nan,
            "하루짜리 나쁜 국면 비율": float(np.mean(np.asarray(runs) == 1)) if runs else np.nan,
            "롤일 전날 나쁜 국면 비율": float(np.mean(np.asarray(b, float)[rolls - 1] == 1)),
        }
    return pd.DataFrame(rows).T


def agreement(B: dict, lo: int, hi: int) -> pd.DataFrame:
    """평가 구간에서 두 국면이 같은 날의 비율."""
    names = list(B)
    out = pd.DataFrame(np.nan, index=names, columns=names)
    for a in names:
        for b in names:
            out.loc[a, b] = float(
                np.mean(
                    np.asarray(B[a], float)[lo : hi + 1] == np.asarray(B[b], float)[lo : hi + 1]
                )
            )
    return out


def leak_check(
    close: pd.Series, cycles: pd.DataFrame, cfg: dict, rcfg: dict, dates, seed=0
) -> pd.DataFrame:
    """롤일 D 이후(D 포함)의 종가를 뒤섞어도 D 전날까지의 국면 값이 같아야 한다. D일의 값은 달라져야 점검이 살아 있다."""
    rg = cfg["regimes"]
    rng = np.random.default_rng(seed)
    cal = close.index
    rows = []
    for d in dates:
        D = pd.Timestamp(d)
        m = np.flatnonzero(cal >= D)
        bad = close.copy()
        bad.iloc[m] = close.iloc[rng.permutation(m)].to_numpy() * np.exp(rng.normal(0, 0.3, len(m)))
        i = int(cal.get_loc(D))
        pair = {}
        for tag, c in (("원", close), ("바꾼", bad)):
            ret = log_returns(c)
            cy = cycles[cycles["roll"] == D]
            par = ms_params(ret, cy, rcfg)
            pair[tag] = {
                "HL-RV": rv_regime(
                    ret, rg["HL-RV"]["window"], rg["HL-RV"]["quantile"], rg["HL-RV"]["min_obs"]
                )["value"].to_numpy(float),
                "TC-VR": vr_regime(
                    ret, rg["TC-VR"]["q"], rg["TC-VR"]["window"], rg["TC-VR"]["threshold"]
                )["value"].to_numpy(float),
                "HL-MS": ms_daily(ret, cy, par).to_numpy(float),
            }
        for name in pair["원"]:
            a, b = pair["원"][name], pair["바꾼"][name]
            past = (
                slice(0, i) if name != "HL-MS" else slice(i - 1, i)
            )  # MS는 이 롤일의 추정(T−1의 π)만 다시 냈다
            rows.append(
                {
                    "롤일": D.date(),
                    "국면": name,
                    "전날까지 같은가": bool(
                        np.allclose(a[past], b[past], rtol=1e-8, atol=1e-12, equal_nan=True)
                    ),
                    "그날 값은 달라지는가": bool(not np.isclose(a[i], b[i], rtol=1e-8, atol=1e-12)),
                }
            )
    return pd.DataFrame(rows)
