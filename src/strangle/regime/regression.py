"""월물 고정효과를 제거한 요인 회귀. 표준오차는 월물 단위로 군집화한다."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..metrics import PPY


def ols_cluster(y, X, groups, names, k_extra: int = 0) -> pd.DataFrame:
    """OLS 계수와 묶음(cluster) 표준오차. 상수항이 필요하면 X에 직접 넣는다.

    보정 = G/(G−1) × (N−1)/(N−K), p는 t(G−1) 양측. 묶음마다 관측이 하나면 HC1과 같다."""
    from scipy.stats import t as tdist

    y, X, g = np.asarray(y, float), np.asarray(X, float), np.asarray(groups)
    n, k = X.shape
    XtXi = np.linalg.inv(X.T @ X)
    b = XtXi @ X.T @ y
    u = y - X @ b
    _, inv = np.unique(g, return_inverse=True)
    G = int(inv.max()) + 1
    S = np.zeros((G, k))
    np.add.at(S, inv, X * u[:, None])
    V = XtXi @ (S.T @ S) @ XtXi * (G / (G - 1)) * ((n - 1) / (n - k - k_extra))
    se = np.sqrt(np.diag(V))
    tv = b / se
    return pd.DataFrame(
        {"계수": b, "표준오차": se, "t": tv, "p": 2 * tdist.sf(np.abs(tv), G - 1)},
        index=list(names),
    )


def factorial_reg(
    r_a,
    r_exit,
    r_filter,
    r_both,
    rc,
    idx=None,
    downside=False,
    level=0.90,
    names=("필터", "청산", "필터×청산"),
) -> pd.DataFrame:
    """2×2 요인 회귀: y = 주기 고정효과 + b1·필터 + b2·청산 + b3·필터×청산. 주기 × 4칸을 쌓고 주기로 묶는다.

    r_a = (가), r_exit = 청산만, r_filter = 진입 필터만, r_both = 둘 다. 단위는 주기당 %.
    downside면 y = min(r − rc, 0). idx(부트스트랩 주기 번호, reps × n)를 주면 계수의 백분위 구간을 붙인다.
    완전 요인 설계라 계수는 짝 차이의 평균과 같다(열 '짝 차이 평균'으로 같이 낸다)."""
    rc = np.asarray(rc, float)
    f = (
        (lambda r: np.minimum(np.asarray(r, float) - rc, 0.0))
        if downside
        else (lambda r: np.asarray(r, float) - rc)
    )
    Y = 100.0 * np.column_stack([f(r_a), f(r_exit), f(r_filter), f(r_both)])  # n × 4
    n = len(Y)
    D = np.array([[0, 0, 0], [0, 1, 0], [1, 0, 0], [1, 1, 1]], float)  # 칸 → (필터, 청산, 교호)
    y = (Y - Y.mean(axis=1, keepdims=True)).ravel()  # 주기 고정효과를 뺀다
    X = np.tile(D - D.mean(axis=0), (n, 1))
    out = ols_cluster(y, X, np.repeat(np.arange(n), 4), names)
    d = np.column_stack(
        [Y[:, 2] - Y[:, 0], Y[:, 1] - Y[:, 0], Y[:, 3] - Y[:, 2] - Y[:, 1] + Y[:, 0]]
    )
    out["짝 차이 평균"] = d.mean(axis=0)
    out["연 환산(%p)"] = PPY * out["계수"]
    if idx is not None:
        bm = d[np.asarray(idx)].mean(axis=1)  # reps × 3
        lo, hi = np.quantile(bm, [(1 - level) / 2, 1 - (1 - level) / 2], axis=0)
        out["90% 하한"], out["90% 상한"] = lo, hi
    out.attrs = {"n": n, "rows": 4 * n, "base": float(Y[:, 0].mean()), "cells": Y.mean(axis=0)}
    return out


def cond_reg(y, bad) -> dict:
    """주기 단위: y(%) = a + b·나쁜 국면 더미. a = 좋은 국면의 평균, b = 나쁜 − 좋은. 표준오차 HC1."""
    y, bad = 100.0 * np.asarray(y, float), np.asarray(bad, float)
    n = len(y)
    if bad.sum() < 2 or (1 - bad).sum() < 2:
        return {"주기": n, "나쁜 국면 주기": int(bad.sum())}
    o = ols_cluster(y, np.column_stack([np.ones(n), bad]), np.arange(n), ["a", "b"])
    return {
        "주기": n,
        "나쁜 국면 주기": int(bad.sum()),
        "좋은 국면 평균(%)": o.loc["a", "계수"],
        "나쁜 국면 평균(%)": o.loc["a", "계수"] + o.loc["b", "계수"],
        "차이 b(나쁜 − 좋은)": o.loc["b", "계수"],
        "표준오차": o.loc["b", "표준오차"],
        "t": o.loc["b", "t"],
        "p": o.loc["b", "p"],
        "평균[y × 나쁜 국면](%)": float((y * bad).mean()),
    }
