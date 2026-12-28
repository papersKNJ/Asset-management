"""유럽형 옵션 가격, 내재변동성, 매도자 기준 1일 세타."""

from __future__ import annotations

import numpy as np
from scipy import stats


def bs_price(S, K, T, r, q, sig, cp):
    """cp=+1 콜, -1 풋. T는 연 단위."""
    T = np.maximum(T, 1e-8)
    d1 = (np.log(S / K) + (r - q + 0.5 * sig**2) * T) / (sig * np.sqrt(T))
    d2 = d1 - sig * np.sqrt(T)
    return cp * (
        S * np.exp(-q * T) * stats.norm.cdf(cp * d1) - K * np.exp(-r * T) * stats.norm.cdf(cp * d2)
    )


def implied_vol(price, S, K, T, r, q=0.0, cp=1, lo=1e-4, hi=10.0, iters=100):
    """가격에서 거꾸로 구한 내재변동성(이분법). 가격이 [lo, hi] 변동성의 가격 범위 밖이면 NaN."""
    price, S, K, T, r = (np.asarray(x, float) for x in np.broadcast_arrays(price, S, K, T, r))
    a, b = np.full(price.shape, lo), np.full(price.shape, hi)
    ok = (
        (price >= bs_price(S, K, T, r, q, a, cp))
        & (price <= bs_price(S, K, T, r, q, b, cp))
        & np.isfinite(price)
    )
    for _ in range(iters):
        mid = 0.5 * (a + b)
        up = bs_price(S, K, T, r, q, mid, cp) < price
        a, b = np.where(up, mid, a), np.where(up, b, mid)
    return np.where(ok, 0.5 * (a + b), np.nan)


def leg_theta(S0, K, tau, r, sig, cp) -> float:
    """다리 하나의 하루(달력일) 시간가치 감소(pt). 매도자 기준 양수."""
    return float(
        bs_price(S0, K, tau, r, 0.0, sig, cp) - bs_price(S0, K, tau - 1 / 365, r, 0.0, sig, cp)
    )
