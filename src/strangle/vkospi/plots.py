"""신호와 손익, NAV 및 구간 추정 그림."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

C1, C2, C3 = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, BASE = "#191919", "#666666", "#e6e6e6", "#8a8a8a"


def _style(ax, grid="y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis=grid, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def nav(tabs: dict, series: dict, colors: dict, title: str):
    """tabs: {포트폴리오 이름: 주기 표}, series: {포트폴리오 이름: {전략: 주기 수익률}}. 주기 말 누적 NAV(시작 1)."""
    fig, axes = plt.subplots(1, len(tabs), figsize=(6.2 * len(tabs), 3.8))
    for ax, (pn, tab) in zip(np.atleast_1d(axes), tabs.items()):
        x = pd.DatetimeIndex(tab["expiry"])
        ends = {}
        for name, r in series[pn].items():
            v = np.cumprod(1 + np.asarray(r, float))
            ax.plot(
                x, v, color=colors[name], linewidth=2.2 if colors[name] != BASE else 1.8, label=name
            )
            ends[name] = v[-1]
        lo, hi = ax.get_ylim()
        gap, prev = 0.045 * (hi - lo), -np.inf  # 끝 숫자가 겹치지 않게 아래부터 벌린다
        for name, e in sorted(ends.items(), key=lambda kv: kv[1]):
            y = max(e, prev + gap)
            ax.annotate(
                f"{e:.2f}",
                (x[-1], y),
                textcoords="offset points",
                xytext=(14, 0),
                fontsize=8,
                color=INK,
                va="center",
            )
            ax.plot(
                [x[-1] + pd.Timedelta(days=25)],
                [y],
                "o",
                color=colors[name],
                markersize=4,
                clip_on=False,
            )
            prev = y
        ax.axhline(1, color=INK2, linewidth=0.8)
        ax.set_title(pn, fontsize=10, color=INK, loc="left")
        ax.margins(x=0.06)
        _style(ax)
    np.atleast_1d(axes)[0].legend(fontsize=8, frameon=False, loc="upper left")
    fig.suptitle(title, fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig


def timeline(tab: pd.DataFrame, sig: pd.DataFrame, title: str):
    """위: 롤일의 예측 변화(막대, 쉰 주기 = 주황). 아래: 그 주기를 항상 팔았을 때의 수익률."""
    x, rest = pd.DatetimeIndex(tab["roll"]), sig["rest"].to_numpy(float) == 1
    col = np.where(rest, C2, C1)
    fig, (a, b) = plt.subplots(2, 1, figsize=(11, 5.2), sharex=True)
    a.bar(x, 100 * sig["pred"].to_numpy(float), width=18, color=col)
    a.axhline(0, color=INK2, linewidth=1)
    a.set_title(
        "롤일 개장 전의 예측: 21일 평균 VKOSPI - 현재 VKOSPI (로그 × 100). 0보다 크면 쉰다",
        fontsize=9.5,
        color=INK,
        loc="left",
    )
    b.bar(x, 100 * tab["ret"].to_numpy(float), width=18, color=col)
    b.axhline(0, color=INK2, linewidth=1)
    b.set_title(
        "그 주기를 팔았을 때의 수익률(%, 항상 매도 기준)", fontsize=9.5, color=INK, loc="left"
    )
    for ax in (a, b):
        _style(ax)
    a.legend(
        handles=[Patch(color=C1, label="판 주기"), Patch(color=C2, label="쉰 주기")],
        fontsize=8,
        frameon=False,
        ncol=2,
        loc="upper left",
    )
    fig.suptitle(title, fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return fig


def forest(rows: dict, title: str):
    """rows: {포트폴리오 이름: DataFrame(색인 = 규칙, 열 차이·90% 하한·90% 상한·군)}. 점 = Sortino 차이, 선 = 90% 구간."""
    fam = {"규칙 2(차이)": C1, "규칙 1(청산)": C2, "규칙 1(하루 비우기)": C3, "참고(v7 VK)": BASE}
    n = max(len(d) for d in rows.values())
    fig, axes = plt.subplots(1, len(rows), figsize=(6.4 * len(rows), 0.3 * n + 1.8), sharey=True)
    for ax, (pn, d) in zip(np.atleast_1d(axes), rows.items()):
        y = np.arange(len(d))[::-1]
        for yy, (_, r) in zip(y, d.iterrows()):
            ax.plot(
                [r["90% 하한"], r["90% 상한"]],
                [yy, yy],
                color=fam[r["군"]],
                linewidth=2,
                solid_capstyle="round",
            )
            ax.plot(
                r["차이"],
                yy,
                "o",
                color=fam[r["군"]],
                markersize=7,
                markeredgecolor="white",
                markeredgewidth=1.2,
            )
        ax.axvline(0, color=INK2, linewidth=1)
        ax.set_yticks(y, d.index, fontsize=8.5)
        ax.set_title(pn, fontsize=10, color=INK, loc="left")
        _style(ax, "x")
    used = [f for f in fam if any((d["군"] == f).any() for d in rows.values())]
    fig.legend(
        handles=[Line2D([], [], color=fam[f], lw=2, marker="o", label=f) for f in used],
        loc="upper right",
        ncol=len(used),
        fontsize=8,
        frameon=False,
    )
    fig.suptitle(title, fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig


def placebo(cases: dict, title: str):
    """cases: {패널 제목: (귀무 Sortino 배열, 관측, 보유)}. 히스토그램 + 관측(색 선)·보유(회색 점선)."""
    k = len(cases)
    fig, axes = plt.subplots(1, k, figsize=(3.6 * k, 3.0))
    for ax, (name, (null, obs, hold, color)) in zip(np.atleast_1d(axes), cases.items()):
        v = np.asarray(null, float)
        ax.hist(v[np.isfinite(v)], bins=30, color=BASE, alpha=0.45, linewidth=0)
        ax.axvline(hold, color=INK2, linewidth=1.2, linestyle="--")
        ax.axvline(obs, color=color, linewidth=2.2)
        ax.set_title(name, fontsize=8.5, color=INK, loc="left")
        _style(ax)
    fig.legend(
        handles=[
            Patch(color=BASE, alpha=0.45, label="무작위 발동일(원형 이동)"),
            Line2D([], [], color=C2, lw=2.2, label="규칙(청산)"),
            Line2D([], [], color=C3, lw=2.2, label="규칙(하루 비우기)"),
            Line2D([], [], color=INK2, lw=1.2, ls="--", label="항상 보유"),
        ],
        loc="upper right",
        ncol=4,
        fontsize=8,
        frameon=False,
    )
    fig.suptitle(title, fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    return fig
