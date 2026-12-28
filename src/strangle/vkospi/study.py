"""VKOSPI 두 예측 지평의 실험 설계. 추정 모형은 외부에서 계산한 결과를 읽는다."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..metrics import daily_returns, metrics
from ..portfolio import leg_panel
from ..report import Report
from .diagnostics import fire_day_moves, open_check
from .entry_study import reverse_control, run_entry
from .preopen import apply_preopen, prep_cycles
from .preopen_study import comparison_plot, run_preopen
from .selection import build_portfolio, portfolio_summary
from .signals import fire_days, pred_change, signal_leak


def prepare(tables: dict, cfg: dict, report: Report):
    """5%와 10% 포트폴리오를 각각 재구성하고 공통 월물의 수익률을 대조한다."""
    cash = tables["daily"]["cash"]
    opt = tables["opt"]
    cyc = tables["cyc"]
    px = tables["px"]
    portfolios, rows = {}, {}
    for k in cfg["portfolio"]["otm"]:
        name = f"{round(100 * k)}% OTM"
        tab, daily, picks, all_tab = build_portfolio(opt, px, cash, cyc, cfg["portfolio"], float(k))
        panel = leg_panel(opt, px, tab, cyc)
        portfolios[name] = {
            "k": k,
            "tab": tab,
            "daily": daily,
            "picks": picks,
            "panel": panel,
            "cyc": prep_cycles(tab, panel),
        }
        rows[name] = portfolio_summary(tab, picks, all_tab)
    tab_pf = pd.DataFrame(rows)
    main7 = tables["main7"]
    t5 = portfolios["5% OTM"]["tab"]
    cm = t5.index.intersection(main7.index)
    V7_DIFF = float((t5.loc[cm, "ret"] - main7.loc[cm, "ret"]).abs().max())
    matches_base = bool(len(cm) == len(main7) and V7_DIFF < 1e-12)
    report.add(tab_pf, "tab_vkstrat_01_포트폴리오")
    moved = pd.concat(
        {
            n: p["picks"].loc[p["tab"].index][
                lambda d: (d["moved_C"] != "") | (d["moved_P"] != "")
            ][["roll", "S0", "ideal_C", "K_C", "moved_C", "ideal_P", "K_P", "moved_P"]]
            for n, p in portfolios.items()
        }
    )
    report.add(moved, "tab_vkstrat_02_행사가_옮긴_주기")
    hold = {}
    for n, p in portfolios.items():
        t = p["tab"]
        hold[n] = metrics(
            t["ret"].to_numpy(float),
            t["r_cd"].to_numpy(float),
            None,
            daily_returns(p["daily"]["r_kp"], cash, t, np.zeros(len(t))),
        )
    tab_hold = pd.DataFrame(hold)
    report.add(tab_hold, "tab_vkstrat_03_항상매도_성과")

    for n, p in portfolios.items():
        report.paths[f"portfolio_{n}"] = p["tab"]
        report.paths[f"strikes_{n}"] = p["picks"]
    return portfolios, tab_hold, matches_base, len(cm)


def forecasts(tables: dict, cfg: dict, report: Report, portfolios: dict):
    """두 예측 지평별 변화량을 만들고 시점과 장중 설명력을 점검한다."""
    primary = cfg["forecast"]["main_model"]
    pre = cfg["rule1"]
    diff = cfg["rule2"]
    fc1, fc21 = tables["fc1"], tables["fc21"]
    one_day = {m: pred_change(fc1, m) for m in [primary] + list(pre["models_at_base"])}
    monthly = {m: pred_change(fc21, m) for m in diff["models"]}
    first, last = (
        min(p["tab"]["roll"].min() for p in portfolios.values()),
        max(p["tab"]["expiry"].max() for p in portfolios.values()),
    )
    vk_ohlc = tables["daily"][["vk_open", "vk_close"]].rename(
        columns={"vk_open": "open", "vk_close": "close"}
    )
    skip = cfg["outliers"]
    tab_open = pd.concat(
        {m: open_check(vk_ohlc, one_day[m], first, last, skip) for m in [primary, "HAR-IV+VIX"]}
    )
    events = {q: fire_days(one_day[primary], float(q), int(pre["min_obs"])) for q in pre["q_grid"]}
    tab_fire = pd.concat(
        {f"q = {q}": fire_day_moves(vk_ohlc, events[q], first, last) for q in pre["q_grid"]}
    )
    leak = signal_leak(
        monthly[primary],
        one_day[primary],
        portfolios["5% OTM"]["tab"],
        cfg["leak_test"]["dates"],
        float(pre["q_base"]),
        int(pre["min_obs"]),
        int(cfg["leak_test"]["seed"]),
    )
    no_leak = bool(leak["같은가"].all() and leak["다음 날은 달라지는가"].all())
    report.add(tab_open, "tab_vkstrat_04_예측이_맞히는_구간")
    report.add(tab_fire, "tab_vkstrat_05_발동일의_VKOSPI_변화")
    report.add(leak, "tab_vkstrat_06_신호_누수점검", index=False)

    return one_day, monthly, no_leak


def replication_checks(
    report: Report,
    calendar: pd.DatetimeIndex,
    portfolios: dict,
    entry_results: dict,
    judge2: pd.DataFrame,
    tab_r1: pd.DataFrame,
    tab_hold: pd.DataFrame,
    matches_base: bool,
    common_count: int,
    no_leak: bool,
):
    """원본 제출본의 46개 기준값과 경계 조건을 대조한다."""
    reference = json.loads(
        (Path(__file__).parents[1] / "configs" / "vkospi_reference.json").read_text(
            encoding="utf-8"
        )
    )
    got = np.r_[
        judge2["차이"].to_numpy(float),
        tab_r1["차이"].to_numpy(float),
        tab_hold.loc["Sortino"].to_numpy(float),
    ]
    max_error = (
        float(np.abs(got - np.asarray(reference, float)).max())
        if len(got) == len(reference)
        else float("inf")
    )
    reproduced = bool(max_error < 1e-6)
    zero = np.zeros(len(calendar), bool)
    HOLD_OK = all(
        float((apply_preopen(p["cyc"], zero, False)["ret"] - p["tab"]["ret"]).abs().max()) < 1e-12
        for p in portfolios.values()
    )
    CASH_OK = all(
        float((apply_preopen(p["cyc"], ~zero, True)["ret"] - p["tab"]["r_cd"]).abs().max()) < 1e-12
        for p in portfolios.values()
    )
    IDENT = all(
        float((p["tab"]["ret_nav"] - p["tab"]["ret"]).abs().max()) < 1e-8
        for p in portfolios.values()
    )
    checks = pd.DataFrame(
        [
            {
                "확인": f"5% 포트폴리오 = v7 B0(공통 {common_count}주기의 수익률 차이 1e-12 이내)",
                "통과": matches_base,
            },
            {
                "확인": "엔진 항등식: 일별 NAV를 곱한 주기 수익률 = Π/K_p + r_CD(1e-8)",
                "통과": IDENT,
            },
            {"확인": "규칙 1 엔진: 발동이 한 번도 없으면 항상 보유와 같다(1e-12)", "통과": HOLD_OK},
            {
                "확인": "규칙 1 엔진: 매일 발동하면 모든 주기가 현금 수익률이다(1e-12)",
                "통과": CASH_OK,
            },
            {
                "확인": "신호 누수 점검: 롤일 이후의 예측을 바꿔도 그 날의 두 판단이 같다(롤일 셋)",
                "통과": no_leak,
            },
            {
                "확인": "모든 평가 주기에 규칙 2의 판단이 있다(예측 결측 없음)",
                "통과": bool(
                    all(
                        np.isfinite(z).all()
                        for n in portfolios
                        for z in entry_results[n]["rests"].values()
                    )
                ),
            },
            {
                "확인": f"제출본의 기준 숫자 {len(reference)}개(Sortino 차이 등)와 같다(최대 차이 {max_error:.1e}, 기준 1e-6)",
                "통과": reproduced,
            },
        ]
    )
    report.add(checks, "tab_vkstrat_17_확인포인트", index=False)


def run(tables: dict, cfg: dict, *, figures: bool = False) -> Report:
    """Run both rules and post-hoc controls against the same portfolio build."""
    report = Report()
    portfolios, hold, matches, common = prepare(tables, cfg, report)
    one_day, monthly, no_leak = forecasts(tables, cfg, report, portfolios)
    results, judgments = run_entry(tables, cfg, report, portfolios, monthly, figures)
    reverse_control(tables, cfg, report, portfolios, results)
    preopen = run_preopen(cfg, report, portfolios, one_day, figures)
    if figures:
        comparison_plot(cfg, report, portfolios, results, preopen)
    replication_checks(
        report,
        tables["daily"].index,
        portfolios,
        results,
        judgments,
        preopen,
        hold,
        matches,
        common,
        no_leak,
    )
    return report
