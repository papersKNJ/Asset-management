"""고정 세타 청산 실험과 경로 검증."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..inference import boot_diff
from ..metrics import metrics, period_rows
from ..pricing import leg_theta
from ..report import Report
from .execution import CELL_NAMES as NAMES
from .execution import daily_series
from .plots import BASE, C1, C2, C3, forest, nav
from .sample import PERFORMANCE_COLUMNS, THETA_NAMES, Sample, Signals
from .theta import entry_theta, evaluate_theta, theta_diagnosis, theta_exit, theta_summary


def run_theta(
    sample: Sample,
    signals: Signals,
    cfg: dict,
    report: Report,
    unwind: dict,
    judge: pd.DataFrame,
    tab_ref: pd.DataFrame,
    figures: bool,
):
    """진입 세타 청산과 같은 종가 민감도를 국면 전환 청산과 비교한다."""
    months, daily, paths = sample.months, sample.daily, sample.paths
    base, cash, hold, draws = sample.base, sample.cash, sample.hold, sample.draws
    calendar = daily.index
    flags, labels = signals.flags, signals.labels
    placebo_cfg = cfg["placebo"]
    judgment = cfg["judgment"]
    bt = judgment["boot"]
    rates, prior_vk = months["cd_prev"].to_dict(), months["vk_prev"].to_dict()
    targets = entry_theta(months, rates, prior_vk)
    report.paths["theta_inputs"] = targets
    exits = theta_exit(paths, targets["theta"])
    close_exits = theta_exit(paths, targets["theta"], same_close=True)
    tab_th = pd.DataFrame(
        {
            "세타 청산(다음 거래일 시가)": theta_summary(exits, targets),
            "민감도: 같은 종가": theta_summary(close_exits, targets),
        }
    )
    tab_th_in = (
        targets[
            ["tau_days", "prem", "theta", "theta_x_days", "days_to_earn_prem", "sigma_c", "sigma_p"]
        ]
        .describe()
        .T[["mean", "min", "25%", "50%", "75%", "max"]]
    )
    tab_th_in.index = [
        "만기까지 달력일",
        "프리미엄 C0 + P0 (pt)",
        "θ (pt/달력일)",
        "θ × 만기까지 달력일 (pt)",
        "프리미엄 ÷ θ (달력일)",
        "σ 콜",
        "σ 풋",
    ]
    report.add(tab_th, "tab_rg_20_세타청산_발동요약")
    report.add(tab_th_in, "tab_rg_21_진입세타_분포")
    theta = evaluate_theta(paths, exits, flags, base, cash, judgment, placebo_cfg)
    close_result = evaluate_theta(paths, close_exits, flags, base, cash, judgment, placebo_cfg)
    cm = lambda d: (
        metrics(
            d["ret"].to_numpy(float),
            cash,
            d["rest"].to_numpy(float),
            daily_series(paths, d, daily["cash"], calendar),
        )
        | {"되산 주기": int(d["exit"].sum())}
    )
    prow = {
        ("공통", NAMES["가"]): dict(hold) | {"되산 주기": 0},
        ("공통", THETA_NAMES["나"]): cm(exits),
    }
    for k in flags:
        prow[(labels[k], NAMES["다"])] = cm(unwind[k]["다"]["det"])
        prow[(labels[k], THETA_NAMES["라"])] = cm(theta[k]["det"])
    perf_t = pd.DataFrame(prow).T[PERFORMANCE_COLUMNS].rename_axis(["국면", "칸"])
    judge_t = pd.DataFrame(
        {("공통", THETA_NAMES["나"]): theta["θ"]["row"]}
        | {(labels[k], THETA_NAMES["라"]): theta[k]["row"] for k in flags}
    ).T.rename_axis(["국면", "칸"])
    sens_t = pd.DataFrame(
        {("공통", THETA_NAMES["나"]): close_result["θ"]["row"]}
        | {(labels[k], THETA_NAMES["라"]): close_result[k]["row"] for k in flags}
    ).T.rename_axis(["국면", "칸"])
    rt = theta["θ"]["r"]
    crow = {}
    for k in flags:
        a = boot_diff(rt, unwind[k]["나"]["r"], cash, draws, float(bt["level"]))
        b = boot_diff(theta[k]["r"], unwind[k]["라"]["r"], cash, draws, float(bt["level"]))
        crow[labels[k]] = {
            "(가)": float(hold["Sortino"]),
            "(나) 국면 언와인드": unwind[k]["나"]["obs"]["sortino"],
            "(나θ) 세타 청산": theta["θ"]["row"]["Sortino(칸)"],
            "(다) 진입 필터만": unwind[k]["다"]["obs"]["sortino"],
            "(라) 진입 필터 + 국면 언와인드": unwind[k]["라"]["obs"]["sortino"],
            "(라θ) 진입 필터 + 세타 청산": theta[k]["row"]["Sortino(칸)"],
            "(나θ) − (나)": a.loc["Sortino", "차이"],
            "(나θ) − (나) 하한": a.loc["Sortino", "하한"],
            "(나θ) − (나) 상한": a.loc["Sortino", "상한"],
            "(라θ) − (라)": b.loc["Sortino", "차이"],
            "(라θ) − (라) 하한": b.loc["Sortino", "하한"],
            "(라θ) − (라) 상한": b.loc["Sortino", "상한"],
        }
    cmp_t = pd.DataFrame(crow).T
    per_t = period_rows(
        months,
        {NAMES["가"]: base, THETA_NAMES["나"]: rt} | {f"(라θ) {k}": theta[k]["r"] for k in flags},
        cfg["periods"],
    )
    report.add(perf_t, "tab_rg_22_세타청산_2x2_성과표")
    report.add(judge_t, "tab_rg_23_세타청산_2x2_판정")
    report.add(cmp_t, "tab_rg_24_청산규칙_비교")
    report.add(sens_t, "tab_rg_25_세타청산_민감도_같은종가")
    report.add(per_t, "tab_rg_26_세타청산_구간별")

    if figures:
        TCOL = {NAMES["가"]: BASE, THETA_NAMES["나"]: C2, NAMES["다"]: C1, THETA_NAMES["라"]: C3}
        series_t = {
            labels[k]: {
                NAMES["가"]: base,
                THETA_NAMES["나"]: rt,
                NAMES["다"]: unwind[k]["다"]["r"],
                THETA_NAMES["라"]: theta[k]["r"],
            }
            for k in flags
        }
        fig = nav(
            {labels[k]: months for k in flags},
            series_t,
            TCOL,
            "세타 청산 2×2: 주기 말 누적 NAV(시작 1, 가로축 = 만기일)",
        )
        report.figure(fig, "fig_rg_05_세타청산_누적NAV")
        F = {}
        for k in flags:
            d = pd.concat(
                [
                    judge_t.loc["공통"],
                    judge.loc[labels[k]].loc[[NAMES["다"]]],
                    judge_t.loc[labels[k]],
                ]
            )[["차이", "90% 하한", "90% 상한"]].astype(float)
            d["칸"] = d.index
            r = pd.concat(
                [
                    judge.loc[labels[k]]
                    .loc[[NAMES["나"], NAMES["라"]]][["차이", "90% 하한", "90% 상한"]]
                    .astype(float)
                    .rename(index=lambda x: "비교: " + x + "(국면)"),
                    tab_ref.loc[["참고: TH-1 (기준)"], ["차이", "90% 하한", "90% 상한"]]
                    .astype(float)
                    .rename(index=lambda x: "비교: TH-1(v7 정의)"),
                ]
            )
            r["칸"] = "비교"
            F[labels[k]] = pd.concat([d, r])
        fig = forest(
            F,
            "세타 청산 2×2: Sortino 차이(칸 - (가) 항상 매도)와 90% 부트스트랩 구간",
            TCOL,
            "비교(국면 언와인드, v7 TH-1)",
            clip=3.0,
        )
        report.figure(fig, "fig_rg_06_세타청산_Sortino차이")

    return targets, theta


def diagnose_theta(
    sample: Sample,
    signals: Signals,
    cfg: dict,
    report: Report,
    unwind: dict,
    targets: pd.DataFrame,
    theta: dict,
):
    """발동일·기여도와 세타 산식, 현금 전환, NAV를 검증한다."""
    months, daily, paths = sample.months, sample.daily, sample.paths
    base = sample.base
    calendar = daily.index
    flags, labels = signals.flags, signals.labels
    judgment = cfg["judgment"]
    rates = months["cd_prev"].to_dict()
    exits = theta["θ"]["det"]
    CELLS_T = {THETA_NAMES["나"]: exits} | {f"(라θ) {k}": theta[k]["det"] for k in flags}
    DGT = theta_diagnosis(months, paths, exits, CELLS_T, flags, judgment)
    ent_t = pd.concat({labels[k]: DGT["entry"][k] for k in flags}, names=["국면"])
    top_t = pd.concat(DGT["top"], names=["칸", "순위"])
    report.add(DGT["timing"], "tab_rg_28_세타청산_진단_발동시점")
    report.add(DGT["conc"], "tab_rg_29_세타청산_진단_집중도")
    report.add(ent_t, "tab_rg_30_세타청산_진단_진입상태")
    report.add(top_t, "tab_rg_31_세타청산_진단_기여상위")
    NOEXIT_T = bool(
        float(
            np.abs(
                theta_exit(paths, pd.Series(np.inf, index=months.index))["ret"].to_numpy(float)
                - base
            ).max()
        )
        < 1e-12
    )
    NAVT = all(
        float(
            np.abs(
                np.array(
                    [
                        np.prod(1 + daily_series([c], d, daily["cash"], calendar).dropna()) - 1
                        for c in paths
                    ]
                )
                - d["ret"].to_numpy(float)
            ).max()
        )
        < 1e-10
        for d in [exits] + [theta[k]["det"] for k in flags]
    )
    REST_T = all(
        bool(
            (
                theta[k]["det"]["rest"].to_numpy(bool)
                == unwind[k]["다"]["det"]["rest"].to_numpy(bool)
            ).all()
        )
        for k in flags
    )
    j0 = months.index[len(months) // 2]
    p0 = months.loc[j0]
    tau0 = (p0["expiry"] - p0["roll"]).days / 365
    TH_OK = bool(
        np.isclose(
            targets.loc[j0, "theta"],
            leg_theta(p0["S0"], p0["K_c"], tau0, rates[j0], p0["iv_c"] / 100, 1)
            + leg_theta(p0["S0"], p0["K_p"], tau0, rates[j0], p0["iv_p"] / 100, -1),
        )
    )
    checks_t = pd.DataFrame(
        [
            {
                "확인": "θ가 v6 식(위 [함수]의 leg_theta, 콜 + 풋)과 같다(가운데 주기 하나)",
                "통과": TH_OK,
            },
            {"확인": "θ가 무한대면(발동 없음) (나θ)가 (가)와 같다(1e-12)", "통과": NOEXIT_T},
            {"확인": "일별 NAV를 곱하면 (나θ)·(라θ)의 주기 수익률이 된다(1e-10)", "통과": NAVT},
            {"확인": "(라θ)가 쉰 주기는 (다)가 쉰 주기와 같다", "통과": REST_T},
            {
                "확인": "모든 주기에 θ가 있다(결측 0)",
                "통과": bool(targets["theta"].notna().all() and (targets["theta"] > 0).all()),
            },
        ]
    )
    report.add(checks_t, "tab_rg_27_세타청산_확인포인트", index=False)
