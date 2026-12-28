"""월물 진입과 반전 대조군을 평가한다."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..metrics import period_rows
from ..report import Report
from . import entry, plots
from .signals import diff_rest


def run_entry(
    tables: dict, cfg: dict, report: Report, portfolios: dict, monthly: dict, figures: bool
):
    """월물별 매도와 휴식을 정하고 동일 매도 비중의 대조군과 비교한다."""
    cash = tables["daily"]["cash"]
    primary = cfg["forecast"]["main_model"]
    diff = cfg["rule2"]
    judgment = cfg["judgment"]
    sig7 = tables["sig7"]
    entry_results = {}
    for n, p in portfolios.items():
        t = p["tab"]
        sig = {m: diff_rest(monthly[m], t, float(diff["threshold"])) for m in diff["models"]}
        rests = {f"DIFF {m}": sig[m]["rest"].to_numpy(float) for m in diff["models"]}
        vk7 = sig7["VK rest"].reindex(pd.DatetimeIndex(t["roll"])).to_numpy(float)
        if np.isfinite(vk7).all():
            rests["VK(v7 수준 규칙, 참고)"] = vk7
        if not all(np.isfinite(z).all() for z in rests.values()):
            raise ValueError(f"Missing entry signal in {n}")
        res = entry.run_rules(t, rests, judgment)
        entry_results[n] = {
            "sig": sig,
            "rests": rests,
            "res": res,
            "perf": entry.perf_table(t, rests, p["daily"]["r_kp"], cash),
            "judge": entry.judgment_table(res),
            "decomp": entry.decomp_table(t, rests, res),
            "quality": entry.quality_table(t, rests),
            "yearly": entry.yearly_table(t, rests),
        }
    COLS = [
        "진입 비율",
        "쉰 주기",
        "CAGR",
        "연변동성",
        "Sharpe",
        "Sortino",
        "MDD(주기 말)",
        "MDD(일별)",
        "CVaR 5%",
        "최악 주기",
        "승률(매도 주기)",
        "누적수익",
    ]
    perf2 = pd.concat({n: entry_results[n]["perf"][COLS] for n in portfolios})
    judge2 = pd.concat({n: entry_results[n]["judge"] for n in portfolios})
    report.add(perf2, "tab_vkstrat_07_규칙2_성과표")
    report.add(judge2, "tab_vkstrat_08_규칙2_판정")
    decomp2 = pd.concat(
        {n: entry_results[n]["decomp"].xs("Sortino", level="지표") for n in portfolios}
    )
    qual2 = pd.concat({n: entry_results[n]["quality"] for n in portfolios})
    year2 = pd.concat({n: entry_results[n]["yearly"] for n in portfolios})
    per2 = pd.concat(
        {
            n: period_rows(
                portfolios[n]["tab"],
                {"항상 매도": portfolios[n]["tab"]["ret"].to_numpy(float)}
                | {k: entry_results[n]["res"][k]["r"] for k in entry_results[n]["rests"]},
                cfg["periods"],
            )
            for n in portfolios
        }
    )
    report.add(decomp2, "tab_vkstrat_09_규칙2_덜판_시점_분해")
    report.add(qual2, "tab_vkstrat_10_규칙2_판단의질")
    report.add(year2, "tab_vkstrat_11_규칙2_연도별")
    report.add(per2, "tab_vkstrat_12_규칙2_구간별")

    if figures:
        colors = {
            "항상 매도": plots.BASE,
            f"DIFF {primary}": plots.C1,
            "DIFF PCA-HAR(BIC)": plots.C2,
            "DIFF HAR-IV": plots.C3,
        }
        fig = plots.nav(
            {n: portfolios[n]["tab"] for n in portfolios},
            {
                n: {"항상 매도": portfolios[n]["tab"]["ret"].to_numpy(float)}
                | {k: entry_results[n]["res"][k]["r"] for k in list(colors)[1:]}
                for n in portfolios
            },
            colors,
            "규칙 2(차이 규칙): 주기 말 누적 NAV(시작 1, 가로축 = 만기일)",
        )
        report.figure(fig, "fig_vkstrat_01_규칙2_누적NAV")
        fig = plots.timeline(
            portfolios["5% OTM"]["tab"],
            entry_results["5% OTM"]["sig"][primary],
            f"규칙 2({primary}): 롤일의 예측과 그 주기의 손익 — 5% OTM",
        )
        report.figure(fig, "fig_vkstrat_02_규칙2_예측과_주기손익")

    for n, result in entry_results.items():
        report.paths[f"entry_{n}"] = pd.concat(
            {
                model: signal.assign(ret=result["res"][f"DIFF {model}"]["r"])
                for model, signal in result["sig"].items()
            },
            names=["model", "j"],
        )
    return entry_results, judge2


def reverse_control(tables: dict, cfg: dict, report: Report, portfolios: dict, entry_results: dict):
    """사후 진단용 신호 반전과 수준 규칙을 분리해 본다."""
    vk = tables["daily"]["vk"]
    primary = cfg["forecast"]["main_model"]
    diff = cfg["rule2"]
    judgment = cfg["judgment"]
    sig7 = tables["sig7"]
    diag, worst, rev = {}, {}, {}
    for n, p in portfolios.items():
        t, sg = p["tab"], entry_results[n]["sig"][primary]
        vk7 = sig7["VK rest"].reindex(pd.DatetimeIndex(t["roll"])).to_numpy(float)
        lv = np.log(vk).reindex(pd.DatetimeIndex(sg["origin"])).to_numpy(float)
        z, r = sg["rest"].to_numpy(float), t["ret"].to_numpy(float)
        diag[n] = {
            "상관(예측 변화, ln VKOSPI 수준)": float(np.corrcoef(sg["pred"], lv)[0, 1]),
            "둘 다 쉼": int(((z == 1) & (vk7 == 1)).sum()),
            "DIFF만 쉼": int(((z == 1) & (vk7 == 0)).sum()),
            "VK만 쉼": int(((z == 0) & (vk7 == 1)).sum()),
            "둘 다 매도": int(((z == 0) & (vk7 == 0)).sum()),
            "판단이 같은 주기 비율": float((z == vk7).mean()),
            "쉰 주기를 팔았다면 평균 수익률(%)": 100 * float(r[z == 1].mean()),
            "판 주기의 평균 수익률(%)": 100 * float(r[z == 0].mean()),
            "최악 8주기 가운데 판 주기": int((z[np.argsort(r)[:8]] == 0).sum()),
        }
        w = (
            t.assign(
                예측변화=sg["pred"],
                DIFF=np.where(z == 1, "쉼", "매도"),
                VK=np.where(vk7 == 1, "쉼", "매도"),
            )
            .sort_values("ret")
            .head(8)
        )
        worst[n] = (
            w[["roll", "expiry", "ret", "예측변화", "DIFF", "VK"]]
            .rename(columns={"roll": "롤일", "expiry": "만기", "ret": "항상 매도 수익률"})
            .reset_index(drop=True)
        )
        rr = {
            f"반전 {m}": 1 - entry_results[n]["sig"][m]["rest"].to_numpy(float)
            for m in diff["models"]
        }
        rev[n] = entry.judgment_table(entry.run_rules(t, rr, judgment))
    tab_diag, tab_worst, tab_rev = pd.DataFrame(diag), pd.concat(worst), pd.concat(rev)
    report.add(tab_diag, "tab_vkstrat_18_규칙2_사후진단_수준규칙과의_관계")
    report.add(tab_worst, "tab_vkstrat_19_규칙2_사후진단_최악주기")
    report.add(tab_rev, "tab_vkstrat_20_규칙2_사후진단_신호반전")
