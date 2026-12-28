"""개장 전 축소의 모델별·분위수별 조합을 평가한다."""

from __future__ import annotations

import functools

import pandas as pd

from ..inference import verdict
from ..metrics import period_rows
from ..report import Report
from . import plots
from .preopen import eval_preopen
from .signals import fire_days


def run_preopen(cfg: dict, report: Report, portfolios: dict, one_day: dict, figures: bool):
    """개장 전 청산·재진입 두 방식에 전체 지정 격자를 적용한다."""
    primary = cfg["forecast"]["main_model"]
    pre = cfg["rule1"]
    judgment = cfg["judgment"]

    @functools.cache
    def fire_cal(model, q):
        return fire_days(one_day[model], float(q), int(pre["min_obs"]))["fire"].to_numpy(bool)

    preopen_results, rows = {}, {}
    for n, p in portfolios.items():
        for variant, reenter in (("청산", False), ("하루 비우기", True)):
            todo = [(primary, q) for q in pre["q_grid"]] + [
                (m, pre["q_base"]) for m in pre["models_at_base"]
            ]
            for model, q in todo:
                e = eval_preopen(
                    p["tab"],
                    p["cyc"],
                    fire_cal(model, q),
                    reenter,
                    judgment,
                    cfg["placebo"]["reps"],
                    cfg["placebo"]["seed"],
                )
                preopen_results[(n, variant, model, q)] = e
                v = verdict(
                    e["row"]["90% 하한"],
                    e["row"]["p(무작위 발동일)"],
                    1 - e["row"]["비운 날 비율"],
                    judgment,
                )
                rows[(n, variant, model, f"q={q}")] = e["row"] | {"판정": v["판정"]}
    tab_r1 = pd.DataFrame(rows).T.rename_axis(["포트폴리오", "판", "모형", "임계"])
    report.add(tab_r1, "tab_vkstrat_13_규칙1_전체")
    base_q = pre["q_base"]
    more = [
        "덜 든 효과(귀무 중앙값 − 보유)",
        "시점 효과(규칙 − 귀무 중앙값)",
        "CAGR 차이",
        "MDD 차이(주기 말)",
        "되산 뒤 들고 있었으면 나았던 비율",
        "놓친 손익 합(%)",
        "진입을 건너뛴 주기",
        "미룬 날(체결 없음)",
    ]
    tab_r1b = tab_r1.xs(primary, level="모형")[more]
    report.add(tab_r1b, "tab_vkstrat_14_규칙1_분해")
    per1 = pd.concat(
        {
            n: period_rows(
                portfolios[n]["tab"],
                {
                    "항상 보유": portfolios[n]["tab"]["ret"].to_numpy(float),
                    "청산": preopen_results[(n, "청산", primary, base_q)]["res"]["ret"].to_numpy(
                        float
                    ),
                    "하루 비우기": preopen_results[(n, "하루 비우기", primary, base_q)]["res"][
                        "ret"
                    ].to_numpy(float),
                },
                cfg["periods"],
            )
            for n in portfolios
        }
    )
    report.add(per1, "tab_vkstrat_15_규칙1_구간별")
    tick = pd.DataFrame(
        {
            (n, v): {
                "추가 거래 다리(연 평균)": 12
                * preopen_results[(n, v, primary, base_q)]["res"]["extra_legs"].mean(),
                "다리당 1틱(0.01pt) 비용이면 연 수익률 차감(%p)": 100
                * 12
                * float(
                    (
                        preopen_results[(n, v, primary, base_q)]["res"]["extra_legs"]
                        * 0.01
                        / portfolios[n]["tab"]["K_p"]
                    ).mean()
                ),
                "규칙 − 보유의 연 수익률 차이(%p, 비용 0)": 100
                * float(preopen_results[(n, v, primary, base_q)]["ci"].loc["CAGR", "차이"]),
            }
            for n in portfolios
            for v in ("청산", "하루 비우기")
        }
    ).T
    report.add(tick, "tab_vkstrat_16_규칙1_거래량과_비용감")

    if figures:
        colors = {"항상 보유": plots.BASE, "청산": plots.C2, "하루 비우기": plots.C3}
        fig = plots.nav(
            {n: portfolios[n]["tab"] for n in portfolios},
            {
                n: {
                    "항상 보유": portfolios[n]["tab"]["ret"].to_numpy(float),
                    "청산": preopen_results[(n, "청산", primary, base_q)]["res"]["ret"].to_numpy(
                        float
                    ),
                    "하루 비우기": preopen_results[(n, "하루 비우기", primary, base_q)]["res"][
                        "ret"
                    ].to_numpy(float),
                }
                for n in portfolios
            },
            colors,
            f"규칙 1(개장 전 축소, {primary}, q = {base_q}): 주기 말 누적 NAV(시작 1, 가로축 = 만기일)",
        )
        report.figure(fig, "fig_vkstrat_03_규칙1_누적NAV")
        cases = {
            f"{n} · {v}": (
                preopen_results[(n, v, primary, base_q)]["null"]["sortino"],
                preopen_results[(n, v, primary, base_q)]["obs"]["sortino"],
                preopen_results[(n, v, primary, base_q)]["ci"].loc["Sortino", "B0"],
                c,
            )
            for n in portfolios
            for v, c in (("청산", plots.C2), ("하루 비우기", plots.C3))
        }
        fig = plots.placebo(
            cases, f"규칙 1({primary}, q = {base_q}): 무작위 발동일 귀무분포와 관측 Sortino"
        )
        report.figure(fig, "fig_vkstrat_04_규칙1_무작위발동일")

    report.paths["preopen"] = pd.concat(
        {key: e["res"] for key, e in preopen_results.items()},
        names=["portfolio", "variant", "model", "q", "j"],
    )
    return tab_r1


def comparison_plot(
    cfg: dict, report: Report, portfolios: dict, entry_results: dict, tab_r1: pd.DataFrame
):
    """두 규칙의 구간 추정치를 나란히 그린다."""
    primary = cfg["forecast"]["main_model"]
    F = {}
    for n in portfolios:
        d = entry_results[n]["judge"][["차이", "90% 하한", "90% 상한"]].astype(float).copy()
        d["군"] = ["참고(v7 VK)" if "참고" in i else "규칙 2(차이)" for i in d.index]
        g = tab_r1.loc[n][["차이", "90% 하한", "90% 상한"]].astype(float)
        g = g[(g.index.get_level_values("모형") == primary)]
        g.index = [f"PRE {v} {q}" for v, _, q in g.index]
        g["군"] = ["규칙 1(청산)" if "청산" in i else "규칙 1(하루 비우기)" for i in g.index]
        F[n] = pd.concat([d, g])
    fig = plots.forest(F, "Sortino 차이(규칙 - 항상 매도)와 90% 부트스트랩 구간")
    report.figure(fig, "fig_vkstrat_05_Sortino차이_구간")
