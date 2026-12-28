"""국면 필터와 전환 청산의 단독·결합 효과 및 경로별 사후 진단."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..inference import boot_diff, boot_index, upper_tail_p, verdict
from ..metrics import daily_returns, metric_matrix, metrics
from .execution import (
    CELL_NAMES,
    CELLS,
    cell_detail,
    cell_matrix,
    daily_series,
    first_trigger,
    placebo_matrix,
    span,
)


def exit_row(
    det: pd.DataFrame,
    ci: pd.DataFrame,
    p: float,
    jcfg: dict,
    extra: dict | None = None,
    *,
    timing: dict | None = None,
) -> dict:
    sold = ~det["rest"].to_numpy(bool)
    ex = det["exit"].to_numpy(bool)
    f = det.loc[ex, "foregone"]
    held = float(det["hold_days"].sum() / det["days"].sum())
    v = verdict(ci.loc["Sortino", "하한"], p, held, jcfg)
    row = {
        "진입 비율": float(sold.mean()),
        "쉰 주기": int((~sold).sum()),
        "되산 주기": int(ex.sum()),
        "되산 비율(판 주기 중)": float(ex.sum() / sold.sum()) if sold.any() else np.nan,
        "보유일 비율": held,
        "Sortino(칸)": ci.loc["Sortino", "규칙"],
        "Sortino(가)": ci.loc["Sortino", "B0"],
        "차이": ci.loc["Sortino", "차이"],
        "90% 하한": ci.loc["Sortino", "하한"],
        "90% 상한": ci.loc["Sortino", "상한"],
        "p(무작위 국면)": p,
        "판정": v["판정"],
        "퇴화": v["퇴화"],
        **(timing or {}),
        "CAGR 차이": ci.loc["CAGR", "차이"],
        "CAGR 하한": ci.loc["CAGR", "하한"],
        "CAGR 상한": ci.loc["CAGR", "상한"],
        "MDD 차이(주기 말)": ci.loc["MDD(주기 말)", "차이"],
        "MDD 하한": ci.loc["MDD(주기 말)", "하한"],
        "MDD 상한": ci.loc["MDD(주기 말)", "상한"],
        "되산 뒤 들고 있었으면 나았던 비율": float((f > 0).mean()) if len(f) else np.nan,
        "놓친 손익 합(%)": 100 * float(det["foregone"].sum()),
        "되산 주기 평균 보유일": float(det.loc[ex, "hold_days"].mean()) if ex.any() else np.nan,
        "되산 주기 남은 달력일 중앙값": float(det.loc[ex, "cal_days_left"].median())
        if ex.any()
        else np.nan,
        "청산가 대체 다리": int(det["alt"].sum()),
        "추가 거래 다리(주기 평균)": float((det["legs"] - 2).mean()),
    }
    return row | (extra or {})


def evaluate_regime(
    cyc: list,
    B,
    rb,
    rc,
    jcfg: dict,
    pcfg: dict,
    cells=("나", "다", "라"),
    confirm=1,
    same_close=False,
) -> dict:
    """한 국면 정의로 칸들을 돌리고 (가) 대비 판정을 낸다. 반환: 칸 → {det, r, ci, null, obs, p, row}."""
    rb, rc = np.asarray(rb, float), np.asarray(rc, float)
    off, hi = span(cyc)
    L = hi - off + 1
    if np.isnan(np.asarray(B, float)[off : off + L]).any():
        raise ValueError("평가 구간에 국면 결측이 있다")
    bt = jcfg["boot"]
    idx = boot_index(len(rb), bt["block"], int(bt["reps"]), int(bt["seed"]))
    Zn = placebo_matrix(B, off, L, int(pcfg["reps"]), int(pcfg["seed"]))
    b0 = {k: float(v[0]) for k, v in metric_matrix(rb, rc).items()}
    out = {}
    for cell in cells:
        entry, unwind = CELLS[cell]
        det = cell_detail(cyc, B, off, entry, unwind, confirm, same_close)
        r = det["ret"].to_numpy(float)
        ci = boot_diff(r, rb, rc, idx, float(bt["level"]))
        null = metric_matrix(
            cell_matrix(cyc, Zn, off, entry, unwind, confirm, same_close)["ret"], rc
        )
        obs = {k: float(v[0]) for k, v in metric_matrix(r, rc).items()}
        p = {k: upper_tail_p(null[k], obs[k]) for k in obs}
        med = {k: float(np.nanmedian(null[k])) for k in obs}
        row = exit_row(
            det,
            ci,
            p["sortino"],
            jcfg,
            timing={
                "덜 든 효과(귀무 중앙값 − 가)": med["sortino"] - b0["sortino"],
                "시점 효과(칸 − 귀무 중앙값)": obs["sortino"] - med["sortino"],
            },
        )
        out[cell] = {"det": det, "r": r, "ci": ci, "null": null, "obs": obs, "p": p, "row": row}
    return out


def increment_table(res: dict, rb, rc, jcfg: dict) -> pd.DataFrame:
    """2×2 분해(Sortino). 청산 효과 (나)−(가), 진입 효과 (다)−(가), 결합 (라)−(가), 상호작용, 그리고 (라)−(다)·(라)−(나)의 90% 구간."""
    rb, rc = np.asarray(rb, float), np.asarray(rc, float)
    bt = jcfg["boot"]
    idx = boot_index(len(rb), bt["block"], int(bt["reps"]), int(bt["seed"]))
    s = {"가": float(metric_matrix(rb, rc)["sortino"][0])} | {
        k: res[k]["obs"]["sortino"] for k in ("나", "다", "라")
    }
    row = {f"Sortino {CELL_NAMES[k]}": v for k, v in s.items()}
    row |= {
        "언와인드 효과 (나)−(가)": s["나"] - s["가"],
        "진입 효과 (다)−(가)": s["다"] - s["가"],
        "결합 (라)−(가)": s["라"] - s["가"],
        "상호작용 (라)−(나)−(다)+(가)": s["라"] - s["나"] - s["다"] + s["가"],
    }
    for lab, base in (
        ("진입 필터 위의 언와인드 (라)−(다)", "다"),
        ("언와인드 위의 진입 필터 (라)−(나)", "나"),
    ):
        ci = boot_diff(res["라"]["r"], res[base]["r"], rc, idx, float(bt["level"]))
        row |= {
            lab: ci.loc["Sortino", "차이"],
            f"{lab} 하한": ci.loc["Sortino", "하한"],
            f"{lab} 상한": ci.loc["Sortino", "상한"],
        }
    return pd.Series(row)


def perf_table(
    tab: pd.DataFrame, cyc: list, res: dict, daily_b0: pd.Series, cash: pd.Series, cal
) -> pd.DataFrame:
    """네 칸의 성과표(v7 지표). 일별 MDD는 되산 뒤 현금으로 둔 일별 NAV 기준."""
    rb, rc = tab["ret"].to_numpy(float), tab["r_cd"].to_numpy(float)
    rows = {
        CELL_NAMES["가"]: metrics(
            rb, rc, None, daily_returns(daily_b0, cash, tab, np.zeros(len(tab)))
        )
    }
    for k in ("나", "다", "라"):
        d = res[k]["det"]
        m = metrics(
            d["ret"].to_numpy(float), rc, d["rest"].to_numpy(float), daily_series(cyc, d, cash, cal)
        )
        m["되산 주기"] = int(d["exit"].sum())
        rows[CELL_NAMES[k]] = m
    out = pd.DataFrame(rows).T
    out["되산 주기"] = out["되산 주기"].fillna(0).astype(int)
    return out


def path_table(tab: pd.DataFrame, cyc: list, B, off: int) -> pd.DataFrame:
    """가설 점검: B0(항상 매도)의 손익을 '진입 때의 국면 × 보유 중 전환 여부'로 나눈다. 손실 비중 = 현금 초과수익의 음수 부분 합에서 차지하는 몫."""
    x = np.asarray(B, float)
    r, rc = tab["ret"].to_numpy(float), tab["r_cd"].to_numpy(float)
    ex = r - rc
    lab = []
    for c in cyc:
        k0 = c["i0"]
        t = int(first_trigger(x[k0 - 1 : k0], x[None, k0 : k0 + c["n"]], c["n"] - 1, 1)[0])
        lab.append(
            ("나쁜 국면에서 진입" if x[k0 - 1] == 1 else "좋은 국면에서 진입")
            + (" · 보유 중 전환 있음" if t >= 0 else " · 전환 없음")
        )
    lab = np.array(lab)
    tot_loss = np.minimum(ex, 0).sum()
    rows = {}
    order = [
        "좋은 국면에서 진입 · 전환 없음",
        "좋은 국면에서 진입 · 보유 중 전환 있음",
        "나쁜 국면에서 진입 · 전환 없음",
        "나쁜 국면에서 진입 · 보유 중 전환 있음",
    ]
    for g in order + ["전체"]:
        m = np.ones(len(r), bool) if g == "전체" else lab == g
        if not m.any():
            rows[g] = {"주기": 0}
            continue
        rows[g] = {
            "주기": int(m.sum()),
            "B0 평균 수익률(%)": 100 * float(r[m].mean()),
            "중앙값(%)": 100 * float(np.median(r[m])),
            "최악(%)": 100 * float(r[m].min()),
            "손실 주기": int((ex[m] < 0).sum()),
            "손실 주기 비율": float((ex[m] < 0).mean()),
            "전체 손실에서의 비중": float(np.minimum(ex[m], 0).sum() / tot_loss)
            if tot_loss < 0
            else np.nan,
            "만기 손익분기 이탈률": float(tab["Y_exp"].to_numpy(float)[m].mean()),
            "최악 8주기 가운데": int(np.isin(np.argsort(r)[:8], np.flatnonzero(m)).sum()),
        }
    return pd.DataFrame(rows).T


def unwind_diagnosis(
    tab: pd.DataFrame, cyc: list, det: pd.DataFrame, B, ret: pd.Series, refs: dict, jcfg: dict
) -> dict:
    """(나) 언와인드만 칸의 이득이 어디서 왔는지 본다. 규칙이 아니라 원인 진단이다.

    refs: 이름 → v7 3단계 apply_rule의 결과(같은 주기). 반환: 묶음별 표, 집중도 표, v7 청산 규칙과의 겹침 표, 발동일 요약."""
    rb, rc, r = tab["ret"].to_numpy(float), tab["r_cd"].to_numpy(float), det["ret"].to_numpy(float)
    x = np.asarray(B, float)
    ex = det["exit"].to_numpy(bool)
    ent = np.where(x[[c["i0"] - 1 for c in cyc]] == 1, "나쁜 국면에서 진입", "좋은 국면에서 진입")
    g = pd.DataFrame(
        {"진입": ent, "언와인드": np.where(ex, "되삼", "만기 보유"), "r": 100 * r, "rb": 100 * rb}
    )
    grp = g.groupby(["진입", "언와인드"]).agg(
        **{
            "주기": ("r", "size"),
            "(나) 평균 수익률(%)": ("r", "mean"),
            "(가) 평균 수익률(%)": ("rb", "mean"),
            "(나) 최악(%)": ("r", "min"),
            "(가) 최악(%)": ("rb", "min"),
        }
    )
    grp["차이 합(%p)"] = g.assign(d=g["r"] - g["rb"]).groupby(["진입", "언와인드"])["d"].sum()
    d = r - rb
    o = np.argsort(-d)
    conc = {}
    for k in (0, 1, 2, 3):
        m = np.ones(len(r), bool)
        m[o[:k]] = False
        a, b = (
            float(metric_matrix(r[m], rc[m])["sortino"][0]),
            float(metric_matrix(rb[m], rc[m])["sortino"][0]),
        )
        conc["전체" if k == 0 else f"기여 상위 {k}개 주기 제외"] = {
            "주기": int(m.sum()),
            "Sortino(나)": a,
            "Sortino(가)": b,
            "차이": a - b,
            "뺀 주기(롤일)": ", ".join(str(tab["roll"].iloc[i].date()) for i in o[:k]),
        }
    conc = pd.DataFrame(conc).T
    conc["상위 3개 주기의 기여 비중"] = float(d[o[:3]].sum() / d.sum()) if d.sum() > 0 else np.nan
    bt = jcfg["boot"]
    idx = boot_index(len(rb), bt["block"], int(bt["reps"]), int(bt["seed"]))
    ov = {}
    for name, oo in refs.items():
        e7, rr = oo["exit"].to_numpy(bool), oo["ret"].to_numpy(float)
        both = ex & e7
        a1, a2 = det["i_exit"].to_numpy(float)[both], oo["i_exit"].to_numpy(float)[both]
        ci = boot_diff(r, rr, rc, idx, float(bt["level"]))
        ov[name] = {
            "그 규칙이 되산 주기": int(e7.sum()),
            "둘 다 되삼": int(both.sum()),
            "국면만 되삼": int((ex & ~e7).sum()),
            "그 규칙만 되삼": int((e7 & ~ex).sum()),
            "국면이 먼저": int((a1 < a2).sum()),
            "같은 날": int((a1 == a2).sum()),
            "국면이 나중": int((a1 > a2).sum()),
            "기여(칸 − 가)의 상관": float(np.corrcoef(d, rr - rb)[0, 1]) if d.std() > 0 else np.nan,
            "Sortino(그 규칙)": ci.loc["Sortino", "B0"],
            "Sortino 차이((나) − 그 규칙)": ci.loc["Sortino", "차이"],
            "90% 하한": ci.loc["Sortino", "하한"],
            "90% 상한": ci.loc["Sortino", "상한"],
        }
    y = 100 * ret.to_numpy(float)
    mv = np.array(
        [y[c["i0"] + int(det.loc[c["j"], "i_check"])] for c in cyc if det.loc[c["j"], "exit"]]
    )
    day = {
        "되산 주기": int(ex.sum()),
        "발동일 지수 수익률 절댓값 평균(%)": float(np.abs(mv).mean()) if len(mv) else np.nan,
        "발동일 지수 수익률 중앙값(%)": float(np.median(mv)) if len(mv) else np.nan,
        "발동일에 지수가 내린 비율": float((mv < 0).mean()) if len(mv) else np.nan,
        "발동일 |지수 수익률| > 1.5% 비율": float((np.abs(mv) > 1.5).mean()) if len(mv) else np.nan,
        "전체 거래일 |지수 수익률| > 1.5% 비율": float(
            np.nanmean(np.abs(y[span(cyc)[0] : span(cyc)[1] + 1]) > 1.5)
        ),
    }
    return {"group": grp, "conc": conc, "overlap": pd.DataFrame(ov).T, "day": pd.Series(day)}
