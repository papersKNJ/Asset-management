"""발표 지수, 공통 월물, 10% OTM 비용과 검증."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..data import by_cycle
from ..metrics import PPY, metrics, period_rows
from ..report import Report
from .benchmark import index_returns, track, versus
from .costs import breakeven_ticks, cost_of, cost_sweep, leg_ticks
from .evaluation import evaluate_regime
from .execution import CELL_NAMES as NAMES
from .execution import CELLS, cell_detail, cell_matrix, daily_series, prep_cycles, span
from .plots import BASE, C1, C2, C3, INK, nav
from .sample import THETA_NAMES, Sample, Signals
from .theta import entry_theta, evaluate_theta, theta_exit


def _held(det):
    return float(det["hold_days"].sum() / det["days"].sum())


def _cases(labels, res, thr):
    cases = {("공통", THETA_NAMES["나"]): thr["θ"]}
    for regime, label in labels.items():
        for cell in ("나", "다", "라"):
            cases[label, NAMES[cell]] = res[regime][cell]
        cases[label, THETA_NAMES["라"]] = thr[regime]
    return cases


def _details(cases):
    return {key: (item["det"], item["row"]["p(무작위 국면)"]) for key, item in cases.items()}


def _composition(t, th):
    return pd.Series(
        {
            "주기": len(t),
            "프리미엄 C0 + P0 중앙값(pt)": float((t["C0"] + t["P0"]).median()),
            "콜 진입가 중앙값(pt)": float(t["C0"].median()),
            "풋 진입가 중앙값(pt)": float(t["P0"].median()),
            "콜 진입가가 0.05pt 이하인 주기": int((t["C0"] <= 0.05).sum()),
            "프리미엄 ÷ K_p 중앙값(%)": 100 * float(((t["C0"] + t["P0"]) / t["K_p"]).median()),
            "콜 σ 평균(%)": float(t["iv_c"].mean()),
            "풋 σ 평균(%)": float(t["iv_p"].mean()),
            "거래량 0인 날(주기 평균)": float(t["vol0_days"].mean()),
            "익일 기준가로 평가한 날(주기 평균)": float(t["mark_base"].mean()),
            "행사가를 옮긴 주기(대상이 미상장)": int(
                (
                    (t["moved_c"].notna() & t["moved_c"].astype(str).ne(""))
                    | (t["moved_p"].notna() & t["moved_p"].astype(str).ne(""))
                ).sum()
            ),
            "행사가를 넘어 끝난 주기": int(((t["pay_c"] + t["pay_p"]) > 0).sum()),
            "만기 손익이 음수인 주기": int((t["pnl"] < 0).sum()),
            "θ 중앙값(pt/달력일)": float(th["theta"].median()),
            "θ의 σ가 KRX 공시값인 다리": int(
                (th["src_c"] == "KRX").sum() + (th["src_p"] == "KRX").sum()
            ),
        }
    )


def _judge_width(by_case, rb10, ix10, rc10, judgment, G10):
    jrow = {
        ("공통", G10): {"지수 대비 " + a: b for a, b in versus(rb10, ix10, rc10, judgment).items()}
    }
    for key, (det, p) in _details(by_case).items():
        ent = by_case[key]
        own, sh = ent["row"], ent["ci"].loc["Sharpe"]
        jrow[key] = {
            "(가10) 대비 차이": own["차이"],
            "(가10) 대비 하한": own["90% 하한"],
            "(가10) 대비 상한": own["90% 상한"],
            "p(무작위 국면)": p,
            "(가10) 대비 판정": own["판정"],
            "(가10) 대비 Sharpe 차이": sh["차이"],
            "(가10) 대비 Sharpe 하한": sh["하한"],
            "(가10) 대비 Sharpe 상한": sh["상한"],
        } | {
            "지수 대비 " + a: b
            for a, b in versus(
                det["ret"].to_numpy(float), ix10, rc10, judgment, p, _held(det)
            ).items()
            if a != "p(무작위 국면)"
        }
    judge10 = pd.DataFrame(jrow).T.rename_axis(["국면", "칸"])
    return judge10


def _compare_common(
    months10, cases5, cases10, common, base, rb10, rc10, ix10, LAB_IX, G10, cfg, report
):
    side = {}
    for key in [("공통", NAMES["가"])] + list(cases10):
        r5 = (
            base[common] if key[1] == NAMES["가"] else cases5[key][0]["ret"].to_numpy(float)[common]
        )
        r10 = rb10 if key[1] == NAMES["가"] else cases10[key][0]["ret"].to_numpy(float)
        m5, m10 = metrics(r5, rc10), metrics(r10, rc10)
        side[key] = {
            f"{a} {w}": m[b]
            for a, b in (
                ("CAGR", "CAGR"),
                ("MDD", "MDD(주기 말)"),
                ("Sharpe", "Sharpe"),
                ("최악 주기", "최악 주기"),
            )
            for w, m in (("5%", m5), ("10%", m10))
        }
    side = pd.DataFrame(side).T.rename_axis(["국면", "칸"])
    side["CAGR 10% − 5%"] = side["CAGR 10%"] - side["CAGR 5%"]
    pser = {
        "현금(CD 91일)": rc10,
        LAB_IX: ix10,
        "(가) 5% 항상 매도·만기": base[common],
        G10: rb10,
    } | {f"{k[0].split(' ')[0]} {k[1]}": v[0]["ret"].to_numpy(float) for k, v in cases10.items()}
    per10 = period_rows(months10, pser, cfg["periods"]).rename_axis(["구간", "칸"])
    report.add(side, "tab_rg_58_5pct_10pct_나란히")
    report.add(per10, "tab_rg_59_10pct_구간별")


def _audit(sample, cycles, IX, IX_D, months10, miss10, paths10, targets10, DET10, cases10, report):
    months, base, daily = sample.months, sample.base, sample.daily
    calendar = daily.index
    e5 = months.loc[months10.index]
    start10 = span(paths10)[0]
    rb10, rc10 = months10["ret"].to_numpy(float), months10["r_cd"].to_numpy(float)
    ix = IX.to_numpy(float)
    IX_ID = max(
        abs(
            float(
                np.prod(
                    1 + IX_D.iloc[int(cycles.loc[j, "i_roll"]) : int(cycles.loc[j, "i_exp"]) + 1]
                )
                - 1
                - IX.loc[j]
            )
        )
        for j in months.index
    )
    TRK = track(base, ix)
    L10 = span(paths10)[1] - start10 + 1
    z10, o10 = np.zeros((1, L10)), np.ones((1, L10))
    NONE10 = all(
        float(np.abs(cell_matrix(paths10, z10, start10, e, u)["ret"][0] - rb10).max()) < 1e-12
        for e, u in CELLS.values()
    )
    ALL10 = bool(
        float(np.abs(cell_matrix(paths10, o10, start10, True, True)["ret"][0] - rc10).max()) < 1e-12
    )
    NAV10 = all(
        float(
            np.abs(
                np.array(
                    [
                        np.prod(1 + daily_series([c], det, daily["cash"], calendar).dropna()) - 1
                        for c in paths10
                    ]
                )
                - det["ret"].to_numpy(float)
            ).max()
        )
        < 1e-10
        for det, _ in cases10.values()
    )
    checks_b = pd.DataFrame(
        [
            {
                "확인": "지수의 일별 수익률을 주기 안에서 곱하면 주기 수익률이 된다(1e-10)",
                "통과": bool(IX_ID < 1e-10),
            },
            {
                "확인": f"(가)와 실제 지수의 주기 상관이 v7 0단계의 값({0.9979})과 같다(5e-4)",
                "통과": bool(abs(TRK["상관"] - 0.9979) < 5e-4),
            },
            {
                "확인": "10% 평가 주기는 모두 5% 평가 주기에 들어 있고, 빠진 주기와 합치면 133개다",
                "통과": bool(
                    months10.index.isin(months.index).all()
                    and len(months10) + len(miss10) == len(months)
                ),
            },
            {
                "확인": "10%의 주기 수익률 = Π/K_p + r_CD(1e-12)이고 (가10)을 칸 함수로 다시 내도 같다",
                "통과": bool(
                    np.allclose(
                        rb10,
                        months10["pnl"] / months10["K_p"] + months10["r_cd"],
                        rtol=0,
                        atol=1e-12,
                    )
                    and float(np.abs(DET10["ret"].to_numpy(float) - rb10).max()) < 1e-12
                ),
            },
            {
                "확인": "10%: 나쁜 국면이 한 번도 없으면 (나)(다)(라)가 (가10)과 같다(1e-12)",
                "통과": NONE10,
            },
            {"확인": "10%: 늘 나쁜 국면이면 (라)는 전부 현금이다(1e-12)", "통과": ALL10},
            {"확인": "10%: 일별 NAV를 곱하면 13칸의 주기 수익률이 된다(1e-10)", "통과": NAV10},
            {
                "확인": "10%: 모든 주기에 θ가 있다(결측 0)",
                "통과": bool(targets10["theta"].notna().all() and (targets10["theta"] > 0).all()),
            },
            {
                "확인": "10%는 5%보다 바깥 행사가다(모든 주기에서 콜은 높거나 같고 풋은 낮거나 같다)",
                "통과": bool(
                    (months10["K_c"] >= e5["K_c"]).all() and (months10["K_p"] <= e5["K_p"]).all()
                ),
            },
        ]
    )
    report.add(checks_b, "tab_rg_57_지수벤치마크_10pct_확인포인트", index=False)


def _cost_table(months10, panel10, paths10, cs, DET10, cases10, CASH10, G10, rc10, report):
    ticks = cs["ticks"]
    LT10 = leg_ticks(months10, panel10, paths10, cs["tick_table"])
    crow = {}
    for key, det in ({("공통", G10): DET10} | {k: v[0] for k, v in cases10.items()}).items():
        k1 = cost_of(det, paths10, LT10).sum(axis=1).to_numpy(float)
        sw = cost_sweep(det["ret"].to_numpy(float), k1, rc10, ticks)
        crow[key] = {f"CAGR {n}틱": sw.loc[n, "CAGR"] for n in ticks} | {
            "현금과 같아지는 틱": breakeven_ticks(det["ret"].to_numpy(float), k1, CASH10),
            "연 비용(%p, 1틱)": 100 * PPY * float(k1.mean()),
        }
    cost10 = pd.DataFrame(crow).T.rename_axis(["국면", "칸"])
    report.add(cost10, "tab_rg_56_10pct_비용")


def _plot_width(flags, labels, months10, unwind10, theta10, ix10, LAB_IX, rb10, G10, report):
    ICOL = {
        LAB_IX: INK,
        G10: BASE,
        NAMES["나"]: C2,
        NAMES["다"]: C1,
        NAMES["라"]: C3,
        THETA_NAMES["라"]: "#8E5BD0",
    }
    ser = {
        labels[k]: {LAB_IX: ix10, G10: rb10}
        | {NAMES[c]: unwind10[k][c]["r"] for c in ("나", "다", "라")}
        | {THETA_NAMES["라"]: theta10[k]["r"]}
        for k in flags
    }
    fig = nav(
        {labels[k]: months10 for k in flags},
        ser,
        ICOL,
        "10% OTM 2×2와 실제 지수: 주기 말 누적 NAV(시작 1, 가로축 = 만기일)",
    )
    report.figure(fig, "fig_rg_08_10pct_누적NAV")


def compare_widths(
    sample: Sample,
    signals: Signals,
    cfg: dict,
    report: Report,
    unwind: dict,
    targets: pd.DataFrame,
    theta: dict,
    tables: dict,
    figures: bool,
):
    """10% OTM 표본으로 다시 맞춘 5% OTM 및 발표 지수와 비교한다."""
    months, daily, paths = sample.months, sample.daily, sample.paths
    hold = sample.hold
    cash = sample.cash
    base = sample.base
    calendar = daily.index
    start, _ = span(paths)
    flags, labels = signals.flags, signals.labels
    placebo_cfg = cfg["placebo"]
    judgment = cfg["judgment"]
    rates, prior_vk = months["cd_prev"].to_dict(), months["vk_prev"].to_dict()

    cycles = tables["cycles"]
    months10, miss10 = tables["ev10"], tables["miss10"]
    panel10 = by_cycle(tables["panel10"])
    cs = cfg["cost_scenarios"]
    bm = cfg["real_benchmark"]
    SX = daily[[bm["index"], bm["reference"]]]  # KRX 양매도 지수의 일별 수준
    IX, IX_D = index_returns(SX[bm["index"]], cycles, months.index, calendar)
    IXR, IXR_D = index_returns(SX[bm["reference"]], cycles, months.index, calendar)
    ix, ixr = IX.to_numpy(float), IXR.to_numpy(float)
    DET0 = cell_detail(
        paths, flags["HL-RV"], start, False, False
    )  # (가): 진입 필터도 언와인드도 없는 칸
    BCOL = [
        "CAGR",
        "연변동성",
        "Sharpe",
        "Sortino",
        "MDD(주기 말)",
        "MDD(일별)",
        "최악 주기",
        "승률(전 주기)",
        "누적수익",
    ]
    LAB_IX, LAB_REF = f"실제 지수: {bm['index']}", f"참고 지수: {bm['reference']}"
    tab_bm = pd.DataFrame(
        {
            LAB_IX: metrics(ix, cash, None, IX_D),
            LAB_REF: metrics(ixr, cash, None, IXR_D),
            "(가) 자체 구성 5% OTM": dict(hold),
        }
    ).T[BCOL]
    tab_bm = tab_bm.join(
        pd.DataFrame({LAB_IX: track(base, ix), LAB_REF: track(base, ixr)}).T.add_prefix(
            "(가) 대비 "
        )
    )
    cases5 = _details(_cases(labels, unwind, theta))
    vs5 = {("공통", NAMES["가"]): versus(base, ix, cash, judgment)} | {
        key: versus(det["ret"].to_numpy(float), ix, cash, judgment, p, _held(det))
        for key, (det, p) in cases5.items()
    }
    tab_vs5 = pd.DataFrame(vs5).T.rename_axis(["국면", "칸"])
    report.add(tab_bm, "tab_rg_50_실제지수_요약")
    report.add(tab_vs5, "tab_rg_51_실제지수대비_5pct_판정")
    paths10 = prep_cycles(months10, panel10, calendar)
    start10 = span(paths10)[0]
    rb10, rc10 = months10["ret"].to_numpy(float), months10["r_cd"].to_numpy(float)
    common = months.index.isin(months10.index)
    targets10 = entry_theta(months10, rates, prior_vk)
    e5 = months.loc[months10.index]
    tab_w = pd.DataFrame(
        {
            "5% OTM(같은 주기)": _composition(e5, targets.loc[months10.index]),
            "10% OTM": _composition(months10, targets10),
        }
    )
    tab_miss = miss10.assign(
        **{
            "5% (가) 수익률(%)": 100 * months.loc[miss10.index, "ret"],
            "실제 지수 수익률(%)": 100 * IX.loc[miss10.index],
        }
    ).rename(columns={"roll": "롤일", "expiry": "만기", "status": "상태"})
    report.add(tab_w, "tab_rg_52_10pct_구성")
    report.add(tab_miss, "tab_rg_53_10pct_빠진주기")
    unwind10 = {
        k: evaluate_regime(paths10, flags[k], rb10, rc10, judgment, placebo_cfg) for k in flags
    }
    DTH10 = theta_exit(paths10, targets10["theta"])
    theta10 = evaluate_theta(paths10, DTH10, flags, rb10, rc10, judgment, placebo_cfg)
    IX10, IX10_D = index_returns(SX[bm["index"]], cycles, months10.index, calendar)
    ix10 = IX10.to_numpy(float)
    CASH10 = float(np.prod(1 + rc10) ** (PPY / len(rc10)) - 1)
    DET10 = cell_detail(paths10, flags["HL-RV"], start10, False, False)
    by_case = _cases(labels, unwind10, theta10)
    cases10 = _details(by_case)
    G10 = "(가10) 10% 항상 매도·만기"
    pm = lambda r, rest, daily, ex: metrics(r, rc10, rest, daily) | {"되산 주기": ex}
    prow = {
        ("기준", LAB_IX): pm(ix10, None, IX10_D, 0),
        ("기준", "(가) 5% 항상 매도·만기(같은 주기)"): pm(
            base[common],
            None,
            daily_series(
                [c for c in paths if c["j"] in set(months10.index)], DET0, daily["cash"], calendar
            ),
            0,
        ),
        ("기준", G10): pm(rb10, None, daily_series(paths10, DET10, daily["cash"], calendar), 0),
    }
    for key, (det, _) in cases10.items():
        prow[key] = pm(
            det["ret"].to_numpy(float),
            det["rest"].to_numpy(float),
            daily_series(paths10, det, daily["cash"], calendar),
            int(det["exit"].sum()),
        )
    perf10 = pd.DataFrame(prow).T[["진입 비율", "되산 주기"] + BCOL].rename_axis(["국면", "칸"])
    perf10["현금 초과"] = perf10["CAGR"].astype(float) > CASH10
    judge10 = _judge_width(by_case, rb10, ix10, rc10, judgment, G10)
    report.add(perf10, "tab_rg_54_10pct_성과표")
    report.add(judge10, "tab_rg_55_10pct_판정")

    _cost_table(months10, panel10, paths10, cs, DET10, cases10, CASH10, G10, rc10, report)
    if figures:
        _plot_width(flags, labels, months10, unwind10, theta10, ix10, LAB_IX, rb10, G10, report)
    _compare_common(
        months10, cases5, cases10, common, base, rb10, rc10, ix10, LAB_IX, G10, cfg, report
    )
    _audit(sample, cycles, IX, IX_D, months10, miss10, paths10, targets10, DET10, cases10, report)
    report.paths["otm10"] = pd.concat(
        {key: d for key, (d, _) in cases10.items()}, names=["regime", "rule", "j"]
    )
