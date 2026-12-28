"""국면 경로, NAV 및 구간 추정 그림."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

C1, C2, C3 = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, BASE = "#191919", "#666666", "#e6e6e6", "#8a8a8a"
BENCH = "#191919"  # 공표 지수(벤치마크): 무채색 진한 선


def _style(ax, grid="y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis=grid, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def nav(tabs: dict, series: dict, colors: dict, title: str):
    """tabs: {포트폴리오 이름: 주기 표}, series: {포트폴리오 이름: {전략: 주기 수익률}}. 주기 말 누적 NAV(시작 1)."""
    fig, axes = plt.subplots(1, len(tabs), figsize=(6.2 * len(tabs), 4.2))
    seen = {}
    for ax, (pn, tab) in zip(np.atleast_1d(axes), tabs.items()):
        x = pd.DatetimeIndex(tab["expiry"])
        ends = {}
        for name, r in series[pn].items():
            v = np.cumprod(1 + np.asarray(r, float))
            ax.plot(
                x,
                v,
                color=colors[name],
                linewidth=2.2 if colors[name] not in (BASE, BENCH) else 1.8,
                linestyle="--" if colors[name] == BENCH else "-",
                label=name,
            )
            ends[name] = v[-1]
            seen.setdefault(
                name,
                Line2D(
                    [],
                    [],
                    color=colors[name],
                    lw=2,
                    linestyle="--" if colors[name] == BENCH else "-",
                    label=name,
                ),
            )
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
    fig.legend(
        handles=list(seen.values()),
        loc="upper left",
        bbox_to_anchor=(0.005, 0.935),
        ncol=len(seen),
        fontsize=8,
        frameon=False,
    )  # 선과 겹치지 않게 제목 아래 한 줄
    fig.suptitle(title, fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    return fig


CELL_COLORS = {
    "(가) 항상 매도·만기": BASE,
    "(나) 언와인드만": C2,
    "(다) 진입 필터만": C1,
    "(라) 둘 다": C3,
}


def _runs(x: np.ndarray):
    """1이 이어지는 구간의 (시작, 끝) 위치."""
    d = np.diff(np.r_[0, (x == 1).astype(int), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1))


def regimes(
    close: pd.Series, B: dict, labels: dict, lo: int, hi: int, tab: pd.DataFrame, title: str
):
    """위: 코스피200 종가와 B0 손실이 큰 주기(최악 8개, 롤일~만기 음영). 아래: 국면마다 나쁜 국면인 날을 칠한 띠."""
    cal = close.index[lo : hi + 1]
    n = len(B)
    fig, axes = plt.subplots(
        n + 1,
        1,
        figsize=(11, 3.2 + 0.75 * n),
        sharex=True,
        gridspec_kw={"height_ratios": [3.2] + [0.75] * n},
    )
    ax = axes[0]
    ax.plot(cal, close.to_numpy(float)[lo : hi + 1], color=INK, linewidth=1.2)
    worst = tab.sort_values("ret").head(8)
    for _, p in worst.iterrows():
        ax.axvspan(p["roll"], p["expiry"], color=C2, alpha=0.22, linewidth=0)
    ax.set_yscale("log")
    ax.set_title(
        "코스피200 종가(로그 축). 주황 음영 = 항상 매도의 수익률이 가장 낮은 8주기",
        fontsize=9.5,
        color=INK,
        loc="left",
    )
    _style(ax)
    for a, (name, b) in zip(axes[1:], B.items()):
        x = np.asarray(b, float)[lo : hi + 1]
        for s, e in _runs(x):
            a.axvspan(cal[s], cal[e], color=C1, alpha=0.85, linewidth=0)
        a.set_yticks([])
        a.set_title(
            f"{name} — {labels[name]} ({np.nanmean(x):.0%}의 날)",
            fontsize=8.5,
            color=INK,
            loc="left",
            pad=2,
        )
        a.spines[["top", "right", "left"]].set_visible(False)
        a.spines["bottom"].set_color(GRID)
        a.tick_params(colors=INK2, labelsize=8)
    fig.suptitle(title, fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return fig


def forest(
    rows: dict,
    title: str,
    colors: dict | None = None,
    ref_label="참고(v7 3단계)",
    clip: float | None = None,
):
    """rows: {패널 이름: DataFrame(색인 = 줄 이름, 열 차이·90% 하한·90% 상한·칸)}. 점 = Sortino 차이, 선 = 90% 구간.

    clip을 주면 가로축을 그 값에서 자르고, 잘린 줄에는 화살표와 실제 숫자를 적는다(분모가 0에 가까워 구간이 터진 칸용)."""
    colors = CELL_COLORS if colors is None else colors
    n = max(len(d) for d in rows.values())
    fig, axes = plt.subplots(1, len(rows), figsize=(5.6 * len(rows), 0.36 * n + 1.8), sharex=True)
    for ax, (pn, d) in zip(np.atleast_1d(axes), rows.items()):
        y = np.arange(len(d))[::-1]
        for yy, (_, r) in zip(y, d.iterrows()):
            c = colors.get(r["칸"], BASE)
            lo, hi, mid = float(r["90% 하한"]), float(r["90% 상한"]), float(r["차이"])
            if clip is not None and hi > clip:
                if lo < clip:
                    ax.plot([lo, clip], [yy, yy], color=c, linewidth=2, solid_capstyle="round")
                ax.plot(clip, yy, ">", color=c, markersize=8, clip_on=False)
                ax.annotate(
                    f"{mid:+.2f} ({lo:+.2f} ~ {hi:+.2f})",
                    (clip, yy),
                    xytext=(-8, 7),
                    textcoords="offset points",
                    ha="right",
                    fontsize=8,
                    color=c,
                )
                if mid <= clip:
                    ax.plot(
                        mid,
                        yy,
                        "o",
                        color=c,
                        markersize=7,
                        markeredgecolor="white",
                        markeredgewidth=1.2,
                    )
                continue
            ax.plot([lo, hi], [yy, yy], color=c, linewidth=2, solid_capstyle="round")
            ax.plot(
                mid, yy, "o", color=c, markersize=7, markeredgecolor="white", markeredgewidth=1.2
            )
        if clip is not None:
            ax.set_xlim(right=clip)
        ax.axvline(0, color=INK2, linewidth=1)
        ax.set_yticks(y, d.index, fontsize=8.5)
        ax.set_title(pn, fontsize=10, color=INK, loc="left")
        _style(ax, "x")
    used = [k for k in colors if any((d["칸"] == k).any() for d in rows.values())]
    extra = (
        [Line2D([], [], color=BASE, lw=2, marker="o", label=ref_label)]
        if any((~d["칸"].isin(list(colors))).any() for d in rows.values())
        else []
    )
    fig.legend(
        handles=[Line2D([], [], color=colors[k], lw=2, marker="o", label=k) for k in used] + extra,
        loc="upper right",
        ncol=len(used) + len(extra),
        fontsize=8,
        frameon=False,
    )
    fig.suptitle(title, fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return fig


def placebo(cases: dict, title: str):
    """cases: {패널 제목: (귀무 Sortino 배열, 관측, (가)의 값, 색)}. 히스토그램 + 관측(색 선)·(가)(회색 점선)."""
    k = len(cases)
    cols = 3
    rws = int(np.ceil(k / cols))
    fig, axes = plt.subplots(rws, cols, figsize=(3.7 * cols, 2.5 * rws), squeeze=False)
    for ax, (name, (null, obs, hold, color)) in zip(axes.ravel(), cases.items()):
        v = np.asarray(null, float)
        ax.hist(v[np.isfinite(v)], bins=30, color=BASE, alpha=0.45, linewidth=0)
        ax.axvline(hold, color=INK2, linewidth=1.2, linestyle="--")
        ax.axvline(obs, color=color, linewidth=2.2)
        ax.set_title(name, fontsize=8.5, color=INK, loc="left")
        _style(ax)
    for ax in axes.ravel()[k:]:
        ax.set_visible(False)
    fig.legend(
        handles=[
            Patch(color=BASE, alpha=0.45, label="무작위 국면(원형 이동)"),
            Line2D([], [], color=INK, lw=2.2, label="관측(색 = 칸)"),
            Line2D([], [], color=INK2, lw=1.2, ls="--", label="(가) 항상 매도"),
        ],
        loc="upper right",
        ncol=3,
        fontsize=8,
        frameon=False,
    )
    fig.suptitle(title, fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return fig


def cost_lines(panels: dict, styles: dict, cash: float, title: str):
    """panels: {패널 이름: {줄 이름: Series(색인 = 틱 수, 값 = CAGR)}}. styles: 줄 이름 → (색, 선 모양). 점선 가로줄 = 현금의 CAGR."""
    fig, axes = plt.subplots(1, len(panels), figsize=(5.4 * len(panels), 3.9), sharey=True)
    for ax, (pn, lines) in zip(np.atleast_1d(axes), panels.items()):
        for name, sr in lines.items():
            c, ls = styles[name]
            ax.plot(
                sr.index.to_numpy(float),
                100 * sr.to_numpy(float),
                color=c,
                linestyle=ls,
                linewidth=2,
                marker="o",
                markersize=3.5,
            )
        ax.axhline(100 * cash, color=INK2, linewidth=1.2, linestyle=":")
        ax.set_title(pn, fontsize=10, color=INK, loc="left")
        ax.set_xlabel("다리당 편도 비용(틱)", fontsize=8.5, color=INK2)
        _style(ax, "y")
    np.atleast_1d(axes)[0].set_ylabel("CAGR(%)", fontsize=8.5, color=INK2)
    h = [Line2D([], [], color=c, linestyle=ls, lw=2, label=n) for n, (c, ls) in styles.items()] + [
        Line2D([], [], color=INK2, linestyle=":", lw=1.2, label="현금(CD 91일)")
    ]
    fig.legend(handles=h, loc="upper right", ncol=4, fontsize=7.5, frameon=False)
    fig.suptitle(title, fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    return fig
