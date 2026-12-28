"""2상태 분산 전환 추정과 Hamilton 필터. 주기 중에는 모수를 고정한다."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.stats import norm


def qbar(pi: float, p_ll: float, p_hh: float, h: int) -> float:
    """보유기간 h일의 기대 고변동 비중.

    λ = p_LL + p_HH − 1,  π∞ = (1 − p_LL) / (2 − p_LL − p_HH),
    q̄ = (1/h) Σ_{j=1..h} [π∞ + (π − π∞) λ^j].   검산: p_LL 0.99, p_HH 0.97, h 21 → π 1.0에서 0.7434, π 0.5에서 0.4145."""
    h = int(h)
    lam = p_ll + p_hh - 1.0
    den = 2.0 - p_ll - p_hh
    pinf = (
        (1.0 - p_ll) / den if den > 1e-12 else pi
    )  # 두 상태가 모두 흡수 상태면 지금 확률이 그대로 간다
    j = np.arange(1, h + 1)
    return float(np.mean(pinf + (pi - pinf) * lam**j))


def fit_ms(y, switching_mean=False, search_reps=10, seed=0, max_retry=5, keep=False) -> dict:
    """2상태 마르코프 전환(분산 전환, 정규 오차) 최우추정. y는 수익률 × 100.

    r_t = μ(_{s_t}) + σ_{s_t} ε_t. 분산이 큰 상태를 H로 붙인다. π = 마지막 관측일의 H filtered 확률.
    초기값은 statsmodels의 search_reps개 무작위 탐색(rng=seed)이고, 추정이 실패하면 seed를 1씩 올려 다시 한다."""
    from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

    y = np.asarray(y, float)
    mod = MarkovRegression(
        y, k_regimes=2, trend="c", switching_trend=bool(switching_mean), switching_variance=True
    )
    res, used = None, seed
    with warnings.catch_warnings():
        warnings.simplefilter("once", RuntimeWarning)
        for used in range(seed, seed + max_retry + 1):
            try:
                res = mod.fit(search_reps=search_reps, rng=used, disp=False)
            except (np.linalg.LinAlgError, ValueError, FloatingPointError):
                res = None
            if res is not None and np.isfinite(res.llf):
                break
            res = None
    if res is None:
        raise RuntimeError("마르코프 전환 추정 실패")
    if not res.mle_retvals.get("converged", True):
        warnings.warn(
            f"MS fit did not converge (n={len(y)}, seed={used})", RuntimeWarning, stacklevel=2
        )
    names = list(mod.param_names)
    par = dict(zip(names, np.asarray(res.params, float)))
    sig2 = np.array([par["sigma2[0]"], par["sigma2[1]"]])
    hi = int(np.argmax(sig2))
    lo = 1 - hi
    P = np.asarray(res.regime_transition)[:, :, 0]  # P[i, j] = Pr(s_t = i | s_{t−1} = j)
    fp = np.asarray(res.filtered_marginal_probabilities)
    fp = fp if fp.shape[0] == len(y) else fp.T
    mu = (par["const[0]"], par["const[1]"]) if switching_mean else (par["const"], par["const"])
    out = {
        "nobs": len(y),
        "llf": float(res.llf),
        "aic": float(res.aic),
        "bic": float(res.bic),
        "seed": used,
        "hi_state": hi,
        "mu_L": float(mu[lo]),
        "mu_H": float(mu[hi]),
        "sigma_L": float(np.sqrt(sig2[lo])),
        "sigma_H": float(np.sqrt(sig2[hi])),
        "p_LL": float(P[lo, lo]),
        "p_HH": float(P[hi, hi]),
        "pi": float(fp[-1, hi]),
    }
    if keep:
        out["res"], out["filtered_H"] = res, fp[:, hi]
    return out


def rs_signal(ret: pd.Series, cycles: pd.DataFrame, rcfg: dict, dates=None, lag=1) -> pd.DataFrame:
    """롤일마다 T−lag 종가까지의 수익률로 다시 추정한 RS 신호(색인 = 롤일 T).

    ret: 코스피200 일별 종가-종가 로그수익률(소수, 색인 = 거래일). cycles: 주기 표(roll, i_roll, h).
    dates를 주면 그 롤일만 계산한다(누수 점검용). 열: origin, nobs, π, p_LL, p_HH, 지속기간, q̄, rest(q̄ ≥ 임계).
    관측이 min_train 미만이거나 h를 모르는 주기(미완성)는 NaN이다."""
    cal = ret.index
    r = ret.to_numpy(float)
    want = None if dates is None else set(pd.DatetimeIndex(dates))
    rows = {}
    for _, p in cycles.iterrows():
        T = p["roll"]
        if want is not None and T not in want:
            continue
        o = int(p["i_roll"]) - lag  # 정보 시점(포함)
        y = r[: o + 1]
        y = 100.0 * y[np.isfinite(y)]
        row = {"origin": cal[o], "nobs": len(y), "h": p["h"]}
        if len(y) >= int(rcfg["min_train"]):
            f = fit_ms(
                y,
                bool(rcfg.get("switching_mean", False)),
                int(rcfg["search_reps"]),
                int(rcfg["seed"]),
            )
            row |= {
                k: f[k]
                for k in ["pi", "p_LL", "p_HH", "mu_L", "mu_H", "sigma_L", "sigma_H", "llf", "seed"]
            }
            row["dur_L"], row["dur_H"] = (
                1 / max(1 - f["p_LL"], 1e-12),
                1 / max(1 - f["p_HH"], 1e-12),
            )
            if np.isfinite(p["h"]):
                row["qbar"] = qbar(f["pi"], f["p_LL"], f["p_HH"], int(p["h"]))
                row["rest"] = float(row["qbar"] >= float(rcfg.get("threshold", 0.5)))
        rows[T] = row
    out = pd.DataFrame.from_dict(rows, orient="index").rename_axis("roll")
    for c in ["pi", "qbar", "rest"]:
        if c not in out:
            out[c] = np.nan
    return out


def hamilton_step(
    pi: float, y: float, mu: float, s_l: float, s_h: float, p_ll: float, p_hh: float
) -> float:
    """해밀턴 필터 한 걸음. pi = Pr(H_{t−1} | t−1까지) → Pr(H_t | t까지). y는 수익률 × 100."""
    pred = p_hh * pi + (1.0 - p_ll) * (1.0 - pi)
    f_h = norm.pdf(y, mu, s_h) * pred
    f_l = norm.pdf(y, mu, s_l) * (1.0 - pred)
    den = f_h + f_l
    return float(f_h / den) if den > 0 else float(pred)


def ms_params(ret: pd.Series, cycles: pd.DataFrame, rcfg: dict, dates=None) -> pd.DataFrame:
    """롤일마다 T−1 종가까지의 수익률로 추정한 2상태 마르코프 전환 모수(v7 RS와 같은 추정). 색인 = 롤일."""
    return rs_signal(ret, cycles, rcfg, dates=dates, lag=1)


def ms_daily(ret: pd.Series, cycles: pd.DataFrame, par: pd.DataFrame) -> pd.Series:
    """일별 고변동 filtered 확률 π_t.

    롤일 T의 모수(T−1까지로 추정)를 그 주기 안에서 고정하고 필터만 앞으로 돌린다. T−1일의 값은 그 추정의 π(v7 RS-now와 같다),
    T … 만기 전날은 하루씩 갱신한 값이다. 만기일의 값은 다음 롤일의 추정이 덮어쓴다(다음 주기의 B_{T−1})."""
    y = 100.0 * ret.to_numpy(float)
    out = np.full(len(y), np.nan)
    for _, p in cycles.iterrows():
        T = p["roll"]
        if T not in par.index or not np.isfinite(par.loc[T, "pi"]):
            continue
        a = par.loc[T]
        s = int(p["i_roll"])
        end = (
            int(p["i_exp"]) if p["complete"] else len(y)
        )  # 만기일(다음 롤일의 T−1)은 다음 추정에 맡긴다
        pi = float(a["pi"])
        out[s - 1] = pi
        for t in range(s, end):
            if np.isfinite(y[t]):
                pi = hamilton_step(
                    pi, y[t], a["mu_L"], a["sigma_L"], a["sigma_H"], a["p_LL"], a["p_HH"]
                )
            out[t] = pi
    return pd.Series(out, index=ret.index, name="pi")
