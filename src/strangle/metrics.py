"""CD 수익률과 비교하는 월물 성과와 일별 NAV 지표."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

PPY = 12
KEYS = {
    "Sortino": "sortino",
    "Sharpe": "sharpe",
    "CAGR": "cagr",
    "MDD(주기 말)": "mdd",
    "Calmar": "calmar",
}


def metric_matrix(R, Cc, ppy=PPY) -> dict:
    """행마다 하나의 수익률 수열. R, Cc: (수열 수 × n) 주기 수익률과 현금 수익률. 반환: 지표별 길이 = 수열 수인 배열.

    Sharpe·Sortino는 현금 초과수익 기준. MDD는 시작 NAV 1에서 출발한 주기 말 NAV 기준. Calmar = CAGR ÷ |MDD|(MDD가 0이면 NaN)."""
    R = np.atleast_2d(np.asarray(R, float))
    Cc = np.broadcast_to(np.atleast_2d(np.asarray(Cc, float)), R.shape)
    n = R.shape[1]
    X = R - Cc
    m = X.mean(axis=1)
    sd = X.std(axis=1, ddof=1) if n > 1 else np.full(len(R), np.nan)
    dn = np.sqrt(np.mean(np.minimum(X, 0.0) ** 2, axis=1))
    zero = np.abs(m) <= 1e-15
    with np.errstate(divide="ignore", invalid="ignore"):
        sharpe = np.where(
            sd > 1e-15, m / sd * np.sqrt(ppy), np.where(zero, 0.0, np.sign(m) * np.inf)
        )
        sortino = np.where(dn > 1e-15, m / dn * np.sqrt(ppy), np.where(zero, 0.0, np.inf))
        eq = np.cumprod(1.0 + R, axis=1)
        cagr = eq[:, -1] ** (ppy / n) - 1.0
        peak = np.maximum.accumulate(np.maximum(eq, 1.0), axis=1)
        mdd = np.minimum((eq / peak - 1.0).min(axis=1), 0.0)
        calmar = np.where(mdd < -1e-15, cagr / np.abs(mdd), np.nan)
    return {
        "sortino": sortino,
        "sharpe": sharpe,
        "cagr": cagr,
        "mdd": mdd,
        "calmar": calmar,
        "mean": m * ppy,
    }


def mdd_path(r) -> float:
    """수익률 수열(일별 또는 주기)의 최대 낙폭. 시작 NAV 1 포함."""
    r = np.asarray(r, float)
    r = r[np.isfinite(r)]
    if not len(r):
        return np.nan
    eq = np.r_[1.0, np.cumprod(1.0 + r)]
    return float((eq / np.maximum.accumulate(eq) - 1.0).min())


def metrics(r, rc, rest=None, daily=None, ppy=PPY) -> dict:
    """한 전략의 성과 지표(연 12주기 기준). r, rc: 주기 수익률과 현금 수익률. rest: 1 = 쉼(없으면 항상 매도)."""
    r, rc = np.asarray(r, float), np.asarray(rc, float)
    n = len(r)
    m = {k: float(v[0]) for k, v in metric_matrix(r, rc, ppy).items()}
    on = np.ones(n, bool) if rest is None else np.asarray(rest, float) == 0
    k5 = max(1, int(np.ceil(0.05 * n)))
    sold = r[on]
    return {
        "주기 수": n,
        "진입 비율": float(on.mean()),
        "쉰 주기": int((~on).sum()),
        "CAGR": m["cagr"],
        "연변동성": float(r.std(ddof=1) * np.sqrt(ppy)) if n > 1 else np.nan,
        "Sharpe": m["sharpe"],
        "Sortino": m["sortino"],
        "MDD(주기 말)": m["mdd"],
        "MDD(일별)": mdd_path(daily) if daily is not None else np.nan,
        "Calmar": m["calmar"],
        "CVaR 5%": float(np.sort(r)[:k5].mean()),
        "최악 주기": float(r.min()),
        "왜도": float(stats.skew(r, bias=False)) if n > 2 else np.nan,
        "승률(전 주기)": float((r > 0).mean()),
        "승률(매도 주기)": float((sold > 0).mean()) if len(sold) else np.nan,
        "초과수익 평균(연)": m["mean"],
        "누적수익": float(np.prod(1.0 + r) - 1.0),
    }


def rule_returns(rb, rc, rest) -> np.ndarray:
    """쉰 주기는 현금, 판 주기는 B0."""
    return np.where(np.asarray(rest, float) == 1, np.asarray(rc, float), np.asarray(rb, float))


def daily_returns(daily_b0: pd.Series, cash: pd.Series, tab: pd.DataFrame, rest) -> pd.Series:
    """규칙의 일별 수익률: 판 주기는 B0의 일별 평가 NAV 수익률, 쉰 주기는 일별 현금. 평가 주기에 든 날만 값이 있다."""
    cal = daily_b0.index
    out = pd.Series(np.nan, index=cal)
    c = cash.reindex(cal)
    for (_, p), z in zip(tab.iterrows(), np.asarray(rest, float)):
        m = (cal >= p["roll"]) & (cal <= p["expiry"])
        out[m] = c[m] if z == 1 else daily_b0[m]
    return out


def fixed_mix(rb, rc, w: float) -> np.ndarray:
    """고정 혼합: 매 주기 w만큼만 판다(노출을 줄인 효과만 본 대조군)."""
    return w * np.asarray(rb, float) + (1.0 - w) * np.asarray(rc, float)


def period_rows(tab: pd.DataFrame, series: dict, periods: list) -> pd.DataFrame:
    """구간(롤일 기준)별 Sortino와 누적수익. series: 이름 → 주기 수익률 배열(tab과 같은 순서)."""
    rc, roll = tab["r_cd"].to_numpy(float), pd.DatetimeIndex(tab["roll"])
    rows = {}
    for p in periods:
        m = np.asarray((roll >= pd.Timestamp(p["from"])) & (roll <= pd.Timestamp(p["to"])))
        if m.sum() < 3:
            continue
        for name, r in series.items():
            x = np.asarray(r, float)[m]
            rows[(p["name"], name)] = {
                "주기": int(m.sum()),
                "Sortino": float(metric_matrix(x, rc[m])["sortino"][0]),
                "누적수익": float(np.prod(1 + x) - 1),
                "최악 주기": float(x.min()),
            }
    return pd.DataFrame(rows).T
