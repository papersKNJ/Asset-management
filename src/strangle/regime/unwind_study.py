"""진입 필터와 국면 전환 청산의 조합, 민감도와 검증."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..inference import boot_diff, evaluate
from ..metrics import period_rows
from ..report import Report
from .evaluation import evaluate_regime, increment_table, perf_table, unwind_diagnosis
from .execution import CELL_NAMES as NAMES
from .execution import CELLS, cell_matrix, daily_series, span
from .plots import CELL_COLORS, forest, nav, placebo
from .reference import REFERENCE_RULES, apply_rule
from .sample import PERFORMANCE_COLUMNS, Sample, Signals
from .signals import ms_regime, rv_regime, vr_regime


def run_unwind(sample: Sample, signals: Signals, cfg: dict, report: Report, figures: bool):
    """기본 2×2와 독립적인 참고 규칙을 계산한다."""
    months, daily, paths = sample.months, sample.daily, sample.paths
    base, cash, hold, draws = sample.base, sample.cash, sample.hold, sample.draws
    calendar, panel = daily.index, sample.panel
    flags, labels = signals.flags, signals.labels
    placebo_cfg = cfg["placebo"]
    judgment = cfg["judgment"]
    bt = judgment["boot"]
    unwind = {k: evaluate_regime(paths, flags[k], base, cash, judgment, placebo_cfg) for k in flags}
    perf = pd.concat(
        {
            labels[k]: perf_table(months, paths, unwind[k], daily["r_kp"], daily["cash"], calendar)[
                PERFORMANCE_COLUMNS
            ]
            for k in flags
        }
    )
    rows = {}
    for k in flags:
        for c in ("나", "다", "라"):
            rows[(labels[k], NAMES[c])] = dict(unwind[k][c]["row"])
        e = evaluate(base, cash, unwind[k]["다"]["det"]["rest"].to_numpy(float), judgment)
        rows[(labels[k], NAMES["다"])] |= {"p(v7 무작위 휴식)": e["p"]}
    judge = pd.DataFrame(rows).T.rename_axis(["국면", "칸"])
    dec = pd.DataFrame(
        {labels[k]: increment_table(unwind[k], base, cash, judgment) for k in flags}
    ).T
    report.add(perf, "tab_rg_06_2x2_성과표")
    report.add(judge, "tab_rg_07_2x2_판정")
    report.add(dec, "tab_rg_08_2x2_분해")
    rules = REFERENCE_RULES
    rates = months["cd_prev"].to_dict()  # 롤일 전 거래일의 CD 91일(소수)
    ref_rows = {}
    for name in ("TH-1 (기준)", "SL-2 (기준)"):
        o = apply_rule(months, panel, rules[name], rates)
        ci = boot_diff(o["ret"].to_numpy(float), base, cash, draws, float(bt["level"]))

        ref_rows[f"참고: {name}"] = {
            "되산 주기": int(o["exit"].sum()),
            "Sortino(칸)": ci.loc["Sortino", "규칙"],
            "Sortino(가)": ci.loc["Sortino", "B0"],
            "차이": ci.loc["Sortino", "차이"],
            "90% 하한": ci.loc["Sortino", "하한"],
            "90% 상한": ci.loc["Sortino", "상한"],
            "CAGR 차이": ci.loc["CAGR", "차이"],
            "MDD 차이(주기 말)": ci.loc["MDD(주기 말)", "차이"],
            "되산 주기 남은 달력일 중앙값": float(
                o.loc[o["exit"].astype(bool), "cal_days_left"].median()
            ),
        }
    tab_ref = pd.DataFrame(ref_rows).T
    v7x = {"TH-1": 0.005, "SL-2": 0.2527}
    reference_ok = bool(
        abs(tab_ref.loc["참고: TH-1 (기준)", "차이"] - v7x["TH-1"]) < 5e-4
        and abs(tab_ref.loc["참고: SL-2 (기준)", "차이"] - v7x["SL-2"]) < 5e-4
    )
    report.add(tab_ref, "tab_rg_09_참고_v7_청산규칙")

    if figures:
        series = {
            labels[k]: {NAMES["가"]: base}
            | {NAMES[c]: unwind[k][c]["r"] for c in ("나", "다", "라")}
            for k in flags
        }
        fig = nav(
            {labels[k]: months for k in flags},
            series,
            CELL_COLORS,
            "2×2: 주기 말 누적 NAV(시작 1, 가로축 = 만기일)",
        )
        report.figure(fig, "fig_rg_02_누적NAV")
        F = {}
        for k in flags:
            d = judge.loc[labels[k]][["차이", "90% 하한", "90% 상한"]].astype(float)
            d["칸"] = d.index
            r = tab_ref[["차이", "90% 하한", "90% 상한"]].astype(float)
            r["칸"] = "참고"
            F[labels[k]] = pd.concat([d, r])
        fig = forest(F, "Sortino 차이(칸 - (가) 항상 매도)와 90% 부트스트랩 구간")
        report.figure(fig, "fig_rg_03_Sortino차이_구간")
        cases = {
            f"{k} {NAMES[c]}": (
                unwind[k][c]["null"]["sortino"],
                unwind[k][c]["obs"]["sortino"],
                float(hold["Sortino"]),
                CELL_COLORS[NAMES[c]],
            )
            for k in flags
            for c in ("나", "다", "라")
        }
        fig = placebo(cases, "무작위 국면 귀무분포와 관측 Sortino")
        report.figure(fig, "fig_rg_04_무작위국면")

    return unwind, judge, tab_ref, reference_ok


def diagnostics(sample: Sample, signals: Signals, cfg: dict, report: Report, unwind: dict):
    """최악 월물과 기준 청산 규칙의 중복을 사후 진단한다."""
    paths = sample.paths
    months = sample.months
    base = sample.base
    panel = sample.panel
    flags, labels = signals.flags, signals.labels
    returns = signals.returns
    judgment = cfg["judgment"]
    rates = months["cd_prev"].to_dict()
    rules = REFERENCE_RULES
    per = pd.concat(
        {
            labels[k]: period_rows(
                months,
                {NAMES["가"]: base} | {NAMES[c]: unwind[k][c]["r"] for c in ("나", "다", "라")},
                cfg["periods"],
            )
            for k in flags
        }
    )
    report.add(per, "tab_rg_10_구간별")
    w = months.sort_values("ret").head(8)
    wr = {}
    for j, p in w.iterrows():
        row = {
            "롤일": p["roll"].date(),
            "만기": p["expiry"].date(),
            "(가) 수익률(%)": 100 * p["ret"],
        }
        for k in flags:
            dn, dl = unwind[k]["나"]["det"].loc[j], unwind[k]["다"]["det"].loc[j]
            row[f"{k} 진입 필터"] = "쉼" if dl["rest"] else "매도"
            row[f"{k} 언와인드"] = f"{int(dn['i_check'])}일째 되삼" if dn["exit"] else "-"
            row[f"{k} (나) 수익률(%)"] = 100 * dn["ret"]
        wr[j] = row
    tab_worst = pd.DataFrame.from_dict(wr, orient="index").reset_index(drop=True)
    report.add(tab_worst, "tab_rg_11_최악주기", index=False)
    DIAG_RULES = ["SL-2 (기준)", "SL-b", "TH-1 (기준)"]
    REFS = {n: apply_rule(months, panel, rules[n], rates) for n in DIAG_RULES}
    DIAG = {
        k: unwind_diagnosis(
            months, paths, unwind[k]["나"]["det"], flags[k], returns, REFS, judgment
        )
        for k in flags
    }
    dg_group = pd.concat({labels[k]: DIAG[k]["group"] for k in flags})
    dg_conc = pd.concat({labels[k]: DIAG[k]["conc"] for k in flags})
    dg_over = pd.concat({labels[k]: DIAG[k]["overlap"] for k in flags})
    dg_day = pd.DataFrame({labels[k]: DIAG[k]["day"] for k in flags}).T
    report.add(dg_group, "tab_rg_14_사후진단_진입국면별_언와인드")
    report.add(dg_conc, "tab_rg_15_사후진단_집중도")
    report.add(dg_over, "tab_rg_16_사후진단_v7청산규칙과의_겹침")
    report.add(dg_day, "tab_rg_17_사후진단_발동일_지수수익률")


def sensitivity(sample: Sample, signals: Signals, cfg: dict, report: Report):
    """임계값, 추정 창, 확인 일수, 같은 종가 체결을 한 번에 하나씩 바꾼다."""
    paths = sample.paths
    cash = sample.cash
    base = sample.base
    flags = signals.flags
    returns, probability = signals.returns, signals.probability
    rg, judgment, placebo_cfg = cfg["regimes"], cfg["judgment"], cfg["placebo"]
    sc = cfg["sensitivity"]
    variants = {}
    for q in sc["HL-RV"]["quantile"]:
        variants[("HL-RV", f"분위 {q}")] = rv_regime(
            returns, rg["HL-RV"]["window"], q, rg["HL-RV"]["min_obs"]
        )["bad"].to_numpy(float)
    for x in sc["HL-MS"]["threshold"]:
        variants[("HL-MS", f"임계 {x}")] = ms_regime(probability, x)["bad"].to_numpy(float)
    for v in sc["TC-VR"]:
        a = {
            "q": rg["TC-VR"]["q"],
            "window": rg["TC-VR"]["window"],
            "threshold": rg["TC-VR"]["threshold"],
        } | {k: x for k, x in v.items() if k != "name"}
        variants[("TC-VR", v["name"])] = vr_regime(returns, **a)["bad"].to_numpy(float)
    estimates, srow = {}, {}
    for (k, name), b in variants.items():
        estimates[(k, name)] = evaluate_regime(paths, b, base, cash, judgment, placebo_cfg)
    for k in flags:
        estimates[(k, f"확인 {sc['confirm_days']}일")] = evaluate_regime(
            paths,
            flags[k],
            base,
            cash,
            judgment,
            placebo_cfg,
            cells=("나", "라"),
            confirm=int(sc["confirm_days"]),
        )
        estimates[(k, "같은 종가")] = evaluate_regime(
            paths, flags[k], base, cash, judgment, placebo_cfg, cells=("나", "라"), same_close=True
        )
    for (k, name), res in estimates.items():
        for c, o in res.items():
            srow[(k, name, NAMES[c])] = o["row"]
    sens = (
        pd.DataFrame(srow)
        .T.rename_axis(["국면", "변형", "칸"])
        .sort_index(level=0, sort_remaining=False)
    )
    report.add(sens, "tab_rg_12_민감도_전체")


def check_unwind(
    sample: Sample, signals: Signals, cfg: dict, report: Report, unwind: dict, reference_ok: bool
):
    """양 극단 신호, 참조 전략, 일별 복리를 검산한다."""
    months, daily, paths = sample.months, sample.daily, sample.paths
    cash = sample.cash
    base = sample.base
    calendar = daily.index
    start, end = span(paths)
    flags = signals.flags

    MS_OK, LEAK_OK, NO_NAN = signals.matches_reference, signals.passes_leak_check, signals.complete
    V7_OK = bool(
        np.allclose(
            months["ret"], months["pnl"] / months["K_p"] + months["r_cd"], rtol=0, atol=1e-12
        )
    )
    L = end - start + 1
    zero, one = np.zeros((1, L)), np.ones((1, L))
    NONE_OK = all(
        float(np.abs(cell_matrix(paths, zero, start, e, u)["ret"][0] - base).max()) < 1e-12
        for e, u in CELLS.values()
    )
    ALL_OK = bool(
        float(np.abs(cell_matrix(paths, one, start, True, True)["ret"][0] - cash).max()) < 1e-12
        and float(np.abs(cell_matrix(paths, one, start, False, True)["ret"][0] - base).max())
        < 1e-12
    )
    NAV_OK = all(
        float(
            np.abs(
                np.array(
                    [
                        np.prod(
                            1
                            + daily_series(
                                [c], unwind[k][x]["det"], daily["cash"], calendar
                            ).dropna()
                        )
                        - 1
                        for c in paths
                    ]
                )
                - unwind[k][x]["r"]
            ).max()
        )
        < 1e-10
        for k in flags
        for x in ("나", "다", "라")
    )
    IDENT = bool(float((months["ret_nav"] - months["ret"]).abs().max()) < 1e-8)
    checks = pd.DataFrame(
        [
            {"확인": f"(가)의 주기 수익률 = Π/K_p + r_CD({len(months)}주기, 1e-12)", "통과": V7_OK},
            {
                "확인": "엔진 항등식: 일별 NAV를 곱한 주기 수익률 = Π/K_p + r_CD(1e-8)",
                "통과": IDENT,
            },
            {"확인": "HL-MS의 롤일 추정이 v7 RS의 π와 같다(1e-9)", "통과": MS_OK},
            {
                "확인": "나쁜 국면이 한 번도 없으면 (나)(다)(라)가 모두 (가)와 같다(1e-12)",
                "통과": NONE_OK,
            },
            {
                "확인": "늘 나쁜 국면이면 (다)(라)는 전부 현금, (나)는 (가)와 같다(1e-12)",
                "통과": ALL_OK,
            },
            {"확인": "일별 NAV를 곱하면 각 칸의 주기 수익률이 된다(1e-10)", "통과": NAV_OK},
            {
                "확인": "누수 점검: 롤일 이후의 지수를 바꿔도 전날까지의 국면이 같다(롤일 셋 × 국면 셋)",
                "통과": LEAK_OK,
            },
            {"확인": "평가 구간에 국면 결측이 없다(주 설정 셋)", "통과": NO_NAN},
            {
                "확인": "참고 규칙(TH-1, SL-2)의 값이 v7 3단계 결과와 같다(5e-4)",
                "통과": reference_ok,
            },
        ]
    )
    report.add(checks, "tab_rg_13_확인포인트", index=False)
