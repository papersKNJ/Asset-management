"""월물 진입 규칙과 노출 비중이 동일한 고정 혼합 대조군."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from ..inference import evaluate
from ..metrics import KEYS, daily_returns, fixed_mix, metric_matrix, metrics, rule_returns


def run_rules(tab: pd.DataFrame, rests: dict, jcfg: dict) -> dict:
    rb, rc = tab["ret"].to_numpy(float), tab["r_cd"].to_numpy(float)
    return {name: evaluate(rb, rc, z, jcfg) for name, z in rests.items()}


def perf_table(
    tab: pd.DataFrame, rests: dict, daily_b0: pd.Series, cash: pd.Series
) -> pd.DataFrame:
    """성과표: B0, 규칙들, 규칙별 고정 혼합(진입 비율만큼만 매달 매도)."""
    rb, rc = tab["ret"].to_numpy(float), tab["r_cd"].to_numpy(float)
    none = np.zeros(len(tab))
    rows = {"B0 항상 매도": metrics(rb, rc, None, daily_returns(daily_b0, cash, tab, none))}
    for name, z in rests.items():
        z = np.asarray(z, float)
        rows[name] = metrics(rule_returns(rb, rc, z), rc, z, daily_returns(daily_b0, cash, tab, z))
    for name, z in rests.items():
        w = float((np.asarray(z, float) == 0).mean())
        m = metrics(fixed_mix(rb, rc, w), rc, None)
        m["진입 비율"], m["쉰 주기"], m["승률(매도 주기)"] = w, 0, np.nan
        rows[f"고정 혼합({name} 진입 비율)"] = m
    return pd.DataFrame(rows).T


def judgment_table(res: dict) -> pd.DataFrame:
    rows = {}
    for name, e in res.items():
        c = e["ci"].loc["Sortino"]
        rows[name] = {
            "주기 수": e["n"],
            "진입 비율": e["entry"],
            "Sortino(규칙)": c["규칙"],
            "Sortino(B0)": c["B0"],
            "차이": c["차이"],
            "90% 하한": c["하한"],
            "90% 상한": c["상한"],
            "p(원형 이동)": e["p_shift"],
            "p(순열)": e["p_perm"],
            "p(판정)": e["p"],
        } | e["verdict"]
    return pd.DataFrame(rows).T


def decomp_table(tab: pd.DataFrame, rests: dict, res: dict) -> pd.DataFrame:
    """개선분 분해: 덜 판 효과 = 원형 이동 중앙값 − B0, 시점 효과 = 규칙 − 원형 이동 중앙값. 고정 혼합을 나란히 둔다."""
    rb, rc = tab["ret"].to_numpy(float), tab["r_cd"].to_numpy(float)
    b0 = {k: float(v[0]) for k, v in metric_matrix(rb, rc).items()}
    rows = []
    for name, e in res.items():
        mix = {k: float(v[0]) for k, v in metric_matrix(fixed_mix(rb, rc, e["entry"]), rc).items()}
        for label, k in KEYS.items():
            med, obs = e["rand"]["shift_median"][k], e["rand"]["obs"][k]
            rows.append(
                {
                    "전략": name,
                    "지표": label,
                    "B0": b0[k],
                    "원형 이동 중앙값": med,
                    "고정 혼합": mix[k],
                    "규칙": obs,
                    "덜 판 효과": med - b0[k],
                    "시점 효과": obs - med,
                    "합계(규칙 − B0)": obs - b0[k],
                }
            )
    return pd.DataFrame(rows).set_index(["전략", "지표"])


def quality_table(tab: pd.DataFrame, rests: dict) -> pd.DataFrame:
    """쉰 주기와 판 주기의 Y_path·Y_exp 2×2(피셔 정확검정), 기저율, Y_range 평균, 쉰 주기의 B0 수익률.

    정밀도 = 쉰 주기 가운데 Y = 1인 비율. 기저율보다 높아야 쉰 달이 나쁜 달이었다고 말할 수 있다.
    단측 대립가설 = 쉰 주기의 Y = 1 오즈가 판 주기보다 크다."""
    rows = []
    for name, z in rests.items():
        rest = np.asarray(z, float) == 1
        for ycol in ("Y_path", "Y_exp"):
            y = tab[ycol].to_numpy(float) == 1
            a, b, c, d = (
                int((rest & y).sum()),
                int((rest & ~y).sum()),
                int((~rest & y).sum()),
                int((~rest & ~y).sum()),
            )
            ok = (a + b > 0) and (c + d > 0)
            rows.append(
                {
                    "전략": name,
                    "Y": ycol,
                    "쉼·Y=1": a,
                    "쉼·Y=0": b,
                    "매도·Y=1": c,
                    "매도·Y=0": d,
                    "기저율": float(y.mean()),
                    "쉰 주기의 Y=1 비율(정밀도)": a / (a + b) if a + b else np.nan,
                    "판 주기의 Y=1 비율": c / (c + d) if c + d else np.nan,
                    "재현율": a / (a + c) if a + c else np.nan,
                    "피셔 p(단측: 쉼 > 매도)": float(
                        stats.fisher_exact([[a, b], [c, d]], alternative="greater")[1]
                    )
                    if ok
                    else np.nan,
                    "피셔 p(양측)": float(stats.fisher_exact([[a, b], [c, d]])[1])
                    if ok
                    else np.nan,
                }
            )
    return pd.DataFrame(rows).set_index(["전략", "Y"])


def yearly_table(tab: pd.DataFrame, rests: dict) -> pd.DataFrame:
    """연도(롤일 기준)별 주기 수, B0 누적수익, 규칙별 쉰 주기 수·누적수익·B0 대비 차이."""
    yr = pd.DatetimeIndex(tab["roll"]).year
    rb, rc = tab["ret"].to_numpy(float), tab["r_cd"].to_numpy(float)
    cum = lambda v: float(np.prod(1.0 + v) - 1.0)
    rows = {}
    for y in sorted(set(yr)):
        m = np.asarray(yr == y)
        row = {"주기": int(m.sum()), "B0 수익": cum(rb[m]), "B0 최악 주기": float(rb[m].min())}
        for name, z in rests.items():
            z = np.asarray(z, float)
            r = rule_returns(rb, rc, z)
            row[f"{name} 쉰 주기"] = int((z[m] == 1).sum())
            row[f"{name} 수익"] = cum(r[m])
            row[f"{name} − B0"] = cum(r[m]) - cum(rb[m])
        rows[y] = row
    return pd.DataFrame(rows).T.rename_axis("연도(롤일)")
