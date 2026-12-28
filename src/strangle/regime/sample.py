"""원본의 월물 표와 일별 국면을 분리해 관리한다."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..data import by_cycle
from ..inference import boot_index
from ..metrics import daily_returns, metrics
from ..report import Report
from .evaluation import path_table
from .execution import CELL_NAMES as NAMES
from .execution import prep_cycles, span
from .markov import ms_daily, ms_params
from .plots import regimes
from .signals import (
    agreement,
    leak_check,
    log_returns,
    ms_regime,
    regime_summary,
    rv_regime,
    vr_regime,
)

THETA_NAMES = {"나": "(나θ) 세타 청산만", "라": "(라θ) 진입 필터 + 세타 청산"}
PERFORMANCE_COLUMNS = [
    "진입 비율",
    "쉰 주기",
    "되산 주기",
    "CAGR",
    "연변동성",
    "Sharpe",
    "Sortino",
    "MDD(주기 말)",
    "MDD(일별)",
    "Calmar",
    "CVaR 5%",
    "최악 주기",
    "왜도",
    "승률(전 주기)",
    "누적수익",
]


@dataclass(frozen=True)
class Sample:
    months: pd.DataFrame
    daily: pd.DataFrame
    panel: dict
    paths: list
    base: np.ndarray
    cash: np.ndarray
    hold: pd.Series
    draws: np.ndarray


@dataclass(frozen=True)
class Signals:
    flags: dict
    labels: dict
    returns: pd.Series
    probability: pd.Series
    matches_reference: bool
    passes_leak_check: bool
    complete: bool


def prepare(tables: dict, cfg: dict, report: Report):
    """월물 표를 가격 경로로 변환하고 비교 기준을 한 번만 평가한다."""
    months, daily = tables["ev"], tables["daily"]
    panel = by_cycle(tables["panel"])
    paths = prep_cycles(months, panel, daily.index)
    base, cash = months["ret"].to_numpy(float), months["r_cd"].to_numpy(float)
    bt = cfg["judgment"]["boot"]
    draws = boot_index(len(base), bt["block"], bt["reps"], bt["seed"])
    hold = pd.Series(
        metrics(
            base,
            cash,
            None,
            daily_returns(daily["r_kp"], daily["cash"], months, np.zeros(len(months))),
        ),
        name=NAMES["가"],
    )
    report.paths["months"] = months
    report.add(hold.to_frame(), "tab_rg_01_항상매도_성과")
    return Sample(months, daily, panel, paths, base, cash, hold, draws)


def estimate(sample: Sample, cycles: pd.DataFrame, cfg: dict, report: Report, figures: bool):
    """각 롤일 직전까지만 추정한 모형과 전일 판단을 검증한다."""
    months, daily, paths = sample.months, sample.daily, sample.paths
    start, end = span(paths)
    rolls = np.array([c["i0"] for c in paths])
    rg = cfg["regimes"]
    returns = log_returns(daily["close"])
    params = ms_params(returns, cycles, cfg["rs"])
    MS_DIFF = float(
        np.abs(
            params["pi"].reindex(pd.DatetimeIndex(months["roll"])).to_numpy(float)
            - months["pi_v7"].to_numpy(float)
        ).max()
    )  # pi_v7 = v7이 저장해 둔 값
    MS_OK = bool(MS_DIFF < 1e-9)
    probability = ms_daily(returns, cycles, params)
    models = {
        "HL-RV": rv_regime(
            returns, rg["HL-RV"]["window"], rg["HL-RV"]["quantile"], rg["HL-RV"]["min_obs"]
        ),
        "HL-MS": ms_regime(probability, rg["HL-MS"]["threshold"]),
        "TC-VR": vr_regime(
            returns, rg["TC-VR"]["q"], rg["TC-VR"]["window"], rg["TC-VR"]["threshold"]
        ),
    }
    flags = {k: v["bad"].to_numpy(float) for k, v in models.items()}
    short_labels = {k: rg[k]["label"] for k in flags}
    labels = {k: f"{k} · {short_labels[k]}" for k in flags}
    tab_reg = regime_summary(flags, start, end, rolls)
    tab_agree = agreement(flags, start, end)
    leak = leak_check(
        daily["close"],
        cycles,
        cfg,
        cfg["rs"],
        cfg["leak_test"]["dates"],
        int(cfg["leak_test"]["seed"]),
    )
    LEAK_OK = bool(leak["전날까지 같은가"].all() and leak["그날 값은 달라지는가"].all())
    NO_NAN = bool(all(np.isfinite(b[start : end + 1]).all() for b in flags.values()))
    report.add(tab_reg, "tab_rg_02_국면_요약")
    report.add(tab_agree, "tab_rg_03_국면_일치도")
    report.add(leak, "tab_rg_04_누수점검", index=False)
    tab_path = pd.concat({labels[k]: path_table(months, paths, flags[k], start) for k in flags})
    report.add(tab_path, "tab_rg_05_국면경로별_B0손익")

    if figures:
        fig = regimes(
            daily["close"],
            flags,
            short_labels,
            start,
            end,
            months,
            "코스피200과 세 가지 국면(파랑 = 나쁜 국면인 날)",
        )
        report.figure(fig, "fig_rg_01_국면")

    report.paths["markov"] = params
    report.paths["signals"] = pd.DataFrame(flags, index=daily.index)
    return Signals(flags, labels, returns, probability, MS_OK, LEAK_OK, NO_NAN)
