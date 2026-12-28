"""호가 비용 시나리오와 손익분기점."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..metrics import PPY, metrics
from ..report import Report
from .costs import breakeven_ticks, cost_cycles, cost_of, cost_sweep, hold_returns, leg_ticks
from .evaluation import evaluate_regime
from .execution import CELL_NAMES as NAMES
from .execution import cell_detail, daily_series, span
from .plots import BASE, C1, C2, C3, cost_lines
from .sample import THETA_NAMES, Sample, Signals
from .theta import evaluate_theta, theta_exit


def run_costs(
    sample: Sample,
    signals: Signals,
    cfg: dict,
    report: Report,
    unwind: dict,
    targets: pd.DataFrame,
    theta: dict,
    figures: bool,
):
    """판단을 고정한 채 체결 비용을 바꾸고 월물별 선형성과 단조성을 검증한다."""
    months, daily, paths = sample.months, sample.daily, sample.paths
    cash = sample.cash
    calendar, panel = daily.index, sample.panel
    start, _ = span(paths)
    flags, labels = signals.flags, signals.labels
    placebo_cfg = cfg["placebo"]
    judgment = cfg["judgment"]
    cs = cfg["cost_scenarios"]
    ticks = [int(n) for n in cs["ticks"]]
    spreads = leg_ticks(months, panel, paths, cs["tick_table"])
    cost_paths = {n: cost_cycles(paths, spreads, n) for n in ticks}
    net_base = {n: hold_returns(cost_paths[n]) for n in ticks}
    CASH_CAGR = float(np.prod(1 + cash) ** (PPY / len(cash)) - 1)
    prem = (months["C0"] + months["P0"]).to_numpy(float)
    e_pt = np.array([spreads[j]["e"] for j in months.index])
    kp = months["K_p"].to_numpy(float)
    unit = pd.DataFrame(
        {
            "프리미엄 C0 + P0 (pt)": prem,
            "진입 1틱 비용(두 다리, pt)": e_pt,
            "진입 1틱 비용 ÷ 프리미엄(%)": 100 * e_pt / prem,
            "진입 1틱 비용 ÷ K_p (bp)": 1e4 * e_pt / kp,
            "0.05pt 호가인 다리 수": np.round((e_pt - 0.02) / 0.04),
        }
    )
    tab_unit = unit.describe().T[["mean", "min", "25%", "50%", "75%", "max"]]
    report.add(tab_unit, "tab_rg_40_비용_1틱의크기")
    net_unwind, net_exits, net_theta = {}, {}, {}
    for n in ticks:
        net_unwind[n] = {
            k: evaluate_regime(cost_paths[n], flags[k], net_base[n], cash, judgment, placebo_cfg)
            for k in flags
        }
        net_exits[n] = theta_exit(cost_paths[n], targets["theta"])
        net_theta[n] = evaluate_theta(
            cost_paths[n], net_exits[n], flags, net_base[n], cash, judgment, placebo_cfg
        )

    def cell_set(n):
        d = {
            ("공통", NAMES["가"]): (
                cell_detail(cost_paths[n], flags["HL-RV"], start, False, False),
                None,
            ),
            ("공통", THETA_NAMES["나"]): (net_theta[n]["θ"]["det"], net_theta[n]["θ"]["row"]),
        }
        for k in flags:
            for c in ("나", "다", "라"):
                d[(labels[k], NAMES[c])] = (net_unwind[n][k][c]["det"], net_unwind[n][k][c]["row"])
            d[(labels[k], THETA_NAMES["라"])] = (net_theta[n][k]["det"], net_theta[n][k]["row"])
        return d

    scenarios = {n: cell_set(n) for n in ticks}
    prow, jrow = {}, {}
    for n in ticks:
        for (pn, cn), (det, row) in scenarios[n].items():
            m = metrics(
                det["ret"].to_numpy(float),
                cash,
                det["rest"].to_numpy(float),
                daily_series(cost_paths[n], det, daily["cash"], calendar),
            )
            k1 = cost_of(scenarios[0][(pn, cn)][0], paths, spreads)
            prow[(n, pn, cn)] = {
                "CAGR": m["CAGR"],
                "현금 초과": bool(m["CAGR"] > CASH_CAGR),
                "Sharpe": m["Sharpe"],
                "Sortino": m["Sortino"],
                "MDD(주기 말)": m["MDD(주기 말)"],
                "MDD(일별)": m["MDD(일별)"],
                "최악 주기": m["최악 주기"],
                "누적수익": m["누적수익"],
                "연 비용(%p)": 100 * PPY * n * float(k1.sum(axis=1).mean()),
                "그중 진입": 100 * PPY * n * float(k1["entry"].mean()),
                "그중 청산": 100 * PPY * n * float(k1["exit"].mean()),
            }
            if row is not None:
                jrow[(n, pn, cn)] = {
                    x: row[x]
                    for x in [
                        "진입 비율",
                        "되산 주기",
                        "Sortino(칸)",
                        "Sortino(가)",
                        "차이",
                        "90% 하한",
                        "90% 상한",
                        "p(무작위 국면)",
                        "판정",
                        "CAGR 차이",
                        "MDD 차이(주기 말)",
                    ]
                }
    perf_c = pd.DataFrame(prow).T.rename_axis(["틱", "국면", "칸"])
    judge_c = pd.DataFrame(jrow).T.rename_axis(["틱", "국면", "칸"])
    report.add(perf_c, "tab_rg_41_비용_성과표")
    report.add(judge_c, "tab_rg_42_비용_판정")

    _sweep(cfg, scenarios, paths, spreads, cash, CASH_CAGR, labels, report, figures)
    _check(
        sample, signals, scenarios, spreads, net_unwind, net_theta, net_base, unwind, theta, report
    )
    for n, cases in scenarios.items():
        report.paths[f"cost_{n}"] = pd.concat(
            {key: d for key, (d, _) in cases.items()}, names=["regime", "rule", "j"]
        )


def _sweep(cfg, scenarios, paths, spreads, cash, CASH_CAGR, labels, report, figures):
    cs = cfg["cost_scenarios"]
    SW = [int(n) for n in cs["sweep"]["ticks"]]
    srow, sweep = {}, {}
    for key, (det, _) in scenarios[0].items():
        k1 = cost_of(det, paths, spreads).sum(axis=1).to_numpy(float)
        sw = cost_sweep(det["ret"].to_numpy(float), k1, cash, SW)
        sweep[key] = sw
        srow[key] = {f"CAGR {n}틱": sw.loc[n, "CAGR"] for n in SW} | {
            "현금과 같아지는 틱": breakeven_ticks(det["ret"].to_numpy(float), k1, CASH_CAGR)
        }
    tab_sweep = pd.DataFrame(srow).T.rename_axis(["국면", "칸"])
    tab_sweep.loc[("공통", "현금(CD 91일)"), [f"CAGR {n}틱" for n in SW]] = CASH_CAGR
    report.add(tab_sweep, "tab_rg_43_비용_틱수별_CAGR")

    if figures:
        STY = {
            NAMES["가"]: (BASE, "-"),
            NAMES["나"]: (C2, "-"),
            NAMES["다"]: (C1, "-"),
            NAMES["라"]: (C3, "-"),
            THETA_NAMES["나"]: (C2, "--"),
            THETA_NAMES["라"]: (C3, "--"),
        }
        lines = {
            labels[k]: {
                NAMES["가"]: sweep[("공통", NAMES["가"])]["CAGR"],
                THETA_NAMES["나"]: sweep[("공통", THETA_NAMES["나"])]["CAGR"],
            }
            | {
                nm: sweep[(labels[k], nm)]["CAGR"]
                for nm in (NAMES["나"], NAMES["다"], NAMES["라"], THETA_NAMES["라"])
            }
            for k in labels
        }
        fig = cost_lines(
            {p: {nm: lines[p][nm] for nm in STY} for p in lines},
            STY,
            CASH_CAGR,
            "비용을 늘릴 때의 CAGR(점추정)",
        )
        report.figure(fig, "fig_rg_07_비용_틱수별_CAGR")


def _check(
    sample, signals, scenarios, spreads, net_unwind, net_theta, net_base, unwind, theta, report
):
    flags, labels = signals.flags, signals.labels
    paths, base, cash = sample.paths, sample.base, sample.cash
    ticks = list(scenarios)
    exits = theta["θ"]["det"]
    kp = sample.months["K_p"].to_numpy(float)
    e_pt = np.array([spreads[j]["e"] for j in sample.months.index])
    same0 = max(
        float(
            np.abs(
                scenarios[0][(labels[k], NAMES[c])][0]["ret"].to_numpy(float) - unwind[k][c]["r"]
            ).max()
        )
        for k in flags
        for c in ("나", "다", "라")
    )
    same0 = max(
        [
            same0,
            float(
                np.abs(
                    net_theta[0]["θ"]["det"]["ret"].to_numpy(float) - exits["ret"].to_numpy(float)
                ).max()
            ),
        ]
        + [float(np.abs(net_theta[0][k]["r"] - theta[k]["r"]).max()) for k in flags]
    )
    judge0 = max(
        abs(
            float(net_unwind[0][k][c]["row"]["p(무작위 국면)"])
            - float(unwind[k][c]["row"]["p(무작위 국면)"])
        )
        for k in flags
        for c in ("나", "다", "라")
    )
    DEC = all(
        bool(
            (
                scenarios[n][key][0][["rest", "exit", "i_exit"]].astype(float).to_numpy()
                == scenarios[0][key][0][["rest", "exit", "i_exit"]].astype(float).to_numpy()
            ).all()
        )
        for n in ticks
        for key in scenarios[0]
    )
    LIN = max(
        float(
            np.abs(
                scenarios[n][key][0]["ret"].to_numpy(float)
                - (
                    scenarios[0][key][0]["ret"].to_numpy(float)
                    - n * cost_of(scenarios[0][key][0], paths, spreads).sum(axis=1).to_numpy(float)
                )
            ).max()
        )
        for n in ticks
        for key in scenarios[0]
    )
    MONO = all(
        bool(
            (
                scenarios[ticks[i]][key][0]["ret"].to_numpy(float)
                <= scenarios[ticks[i - 1]][key][0]["ret"].to_numpy(float) + 1e-15
            ).all()
        )
        for i in range(1, len(ticks))
        for key in scenarios[0]
    )
    REST0 = all(
        bool(
            np.abs(scenarios[n][key][0]["ret"].to_numpy(float) - cash)[
                scenarios[n][key][0]["rest"].to_numpy(bool)
            ].max(initial=0.0)
            < 1e-15
        )
        for n in ticks
        for key in scenarios[0]
    )
    HOLD = max(float(np.abs((base - net_base[n]) - n * e_pt / kp).max()) for n in ticks)
    checks_c = pd.DataFrame(
        [
            {"확인": "0틱의 주기 수익률이 위 13칸과 같다(1e-12)", "통과": bool(same0 < 1e-12)},
            {"확인": "0틱의 무작위 국면 p가 위 9칸과 같다", "통과": bool(judge0 == 0.0)},
            {
                "확인": "쉰 주기·되산 주기·청산일이 세 시나리오에서 같다(비용이 판단을 바꾸지 않는다)",
                "통과": DEC,
            },
            {
                "확인": "n틱 수익률 = 0틱 수익률 − n × (진입 비용 + 청산 비용)(1e-12)",
                "통과": bool(LIN < 1e-12),
            },
            {"확인": "틱이 늘면 모든 주기의 수익률이 같거나 줄어든다", "통과": MONO},
            {"확인": "쉰 주기의 수익률은 어느 시나리오에서나 현금 수익률이다", "통과": REST0},
            {"확인": "(가)의 비용은 진입 비용뿐이다(1e-12)", "통과": bool(HOLD < 1e-12)},
        ]
    )
    report.add(checks_c, "tab_rg_44_비용_확인포인트", index=False)
