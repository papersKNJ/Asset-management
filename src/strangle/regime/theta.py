"""진입 시점의 하루 세타를 고정해 누적 손익과 비교한다. 경과 일수는 달력일이다."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..inference import boot_diff, boot_index, evaluate, upper_tail_p
from ..metrics import metric_matrix
from ..pricing import bs_price, implied_vol, leg_theta
from .evaluation import exit_row
from .execution import placebo_matrix, span


def entry_theta(tab: pd.DataFrame, cd_rate: dict, vk_prev: dict | None = None) -> pd.DataFrame:
    """주기별 진입 세타(pt/달력일). 식은 v4·v6의 세타 청산과 같다(volkit.v6.theta.leg_theta).

    θ = Σ_{콜·풋} [BS(S0, K, τ0, r, σ) − BS(S0, K, τ0 − 1/365, r, σ)],  S0 = 롤일 지수 시가, τ0 = (만기일 − 롤일) 달력일/365,
    r = 롤일 전 거래일 CD 91일(cd_rate[j], 소수), 배당 0, σ = 다리별 KRX 공시 IV → 진입가에서 역산 → VKOSPI_{T−1}(vk_prev[j], %)."""

    rows = {}
    for j, p in tab.iterrows():
        S0, r = float(p["S0"]), float(cd_rate[j])
        days = int((p["expiry"] - p["roll"]).days)
        tau = days / 365
        row = {"S0": S0, "tau_days": days, "r": r, "prem": float(p["C0"] + p["P0"])}
        th = bs = 0.0
        for tag, K, px, iv, cp in (
            ("c", p["K_c"], p["C0"], p["iv_c"], 1),
            ("p", p["K_p"], p["P0"], p["iv_p"], -1),
        ):
            sig, src = (float(iv) / 100, "KRX") if np.isfinite(iv) and iv > 0 else (np.nan, "없음")
            if not np.isfinite(sig):
                own = float(implied_vol(float(px), S0, float(K), tau, r, 0.0, cp))
                if np.isfinite(own):
                    sig, src = own, "역산"
                elif vk_prev is not None and np.isfinite(vk_prev.get(j, np.nan)):
                    sig, src = float(vk_prev[j]) / 100, "VKOSPI"
            t_leg = (
                leg_theta(S0, float(K), tau, r, sig, cp)
                if np.isfinite(sig) and tau > 1 / 365
                else np.nan
            )
            row |= {f"sigma_{tag}": sig, f"src_{tag}": src, f"theta_{tag}": t_leg}
            th += t_leg
            bs += (
                float(bs_price(S0, float(K), tau, r, 0.0, sig, cp)) if np.isfinite(sig) else np.nan
            )
        rows[j] = row | {
            "theta": th,
            "prem_bs": bs,
            "theta_x_days": th * days,
            "days_to_earn_prem": row["prem"] / th if th > 0 else np.nan,
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def theta_exit(cyc: list, theta: pd.Series, same_close=False) -> pd.DataFrame:
    """세타 청산을 모든 주기에 적용한 주기별 표(cell_detail과 같은 열 + target, skipped).

    확인일 t(진입 다음 거래일 ~ 만기 전날)의 종가에 (프리미엄 − 평가가격) ≥ θ × 경과 달력일이면 다음 거래일 시가에 되산다.
    두 다리 중 하나라도 그날 거래량이 0이면 확인을 건너뛴다(v7 3단계와 같다)."""
    rows = {}
    for c in cyc:
        th = float(theta.loc[c["j"]])
        e = c["n"] - 1
        el = (c["days"] - c["days"][0]).days.to_numpy(float)
        gain = (
            c.get("prem_trig", c["prem"]) - c["mark"]
        )  # 조건은 비용을 넣지 않은 누적 손익으로 본다(prem_trig는 비용 시나리오에서만 있다)
        hold = c["prem"] - c["pay"]
        t_hit, skipped = -1, 0
        for t in range(1, e):
            if c["vol0"][t]:
                skipped += 1
                continue
            if np.isfinite(th) and gain[t] >= th * el[t]:
                t_hit = t
                break
        ex = t_hit >= 0
        ie = (t_hit if same_close else t_hit + 1) if ex else e
        pnl = (
            (c["prem"] - (c["mark"][t_hit] if same_close else c["xfill"][t_hit + 1]))
            if ex
            else hold
        )
        rows[c["j"]] = {
            "ret": c["r_cd"] + pnl / c["Kp"],
            "rest": False,
            "exit": ex,
            "i_check": t_hit if ex else np.nan,
            "i_exit": ie,
            "pnl": pnl,
            "pnl_hold": hold,
            "foregone": (hold - pnl) / c["Kp"] if ex else 0.0,
            "alt": int(0 if (same_close or not ex) else c["xalt"][t_hit + 1]),
            "hold_days": ie,
            "days": e,
            "cal_days_left": int((c["expiry"] - c["days"][ie]).days) if ex else 0,
            "legs": 4 if ex else 2,
            "cal_days_at_check": el[t_hit] if ex else np.nan,
            "target": th * el[t_hit] if ex else np.nan,
            "gain_at_check": gain[t_hit] if ex else np.nan,
            "skipped": skipped,
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def with_entry(det: pd.DataFrame, rest, rc) -> pd.DataFrame:
    """청산 규칙의 주기별 표에 진입 필터를 얹는다. 쉰 주기는 현금이고 청산도 없다."""
    z = np.asarray(rest, float) == 1
    out = det.copy()
    out["rest"] = z
    out.loc[z, "ret"] = np.asarray(rc, float)[z]
    out.loc[z, ["exit"]] = False
    out.loc[z, ["pnl", "foregone", "hold_days", "alt", "legs", "cal_days_left"]] = 0
    out.loc[z, "i_check"] = np.nan
    return out


def evaluate_theta(cyc: list, det: pd.DataFrame, B: dict, rb, rc, jcfg: dict, pcfg: dict) -> dict:
    """세타 청산 2×2. 반환: 'θ' → (나θ), 국면 이름 → (라θ). 각 값은 {det, r, ci, row}이고 (라θ)에는 null, inc(= (라θ) − (나θ) 판정)도 있다.

    (나θ): (가) 대비 구간만(무작위 귀무 없음). (라θ): (가) 대비 구간 + 진입 판단에 쓰는 국면 수열을 원형 이동시킨 귀무의 p."""
    rb, rc = np.asarray(rb, float), np.asarray(rc, float)
    bt = jcfg["boot"]
    idx = boot_index(len(rb), bt["block"], int(bt["reps"]), int(bt["seed"]))
    rt = det["ret"].to_numpy(float)
    b0 = float(metric_matrix(rb, rc)["sortino"][0])
    ci = boot_diff(rt, rb, rc, idx, float(bt["level"]))
    out = {"θ": {"det": det, "r": rt, "ci": ci, "row": exit_row(det, ci, np.nan, jcfg)}}
    off, hi = span(cyc)
    L = hi - off + 1
    col = np.array([c["i0"] - off - 1 for c in cyc])
    for name, b in B.items():
        x = np.asarray(b, float)
        rest = (x[off + col] == 1).astype(float)
        d = with_entry(det, rest, rc)
        r = d["ret"].to_numpy(float)
        ci = boot_diff(r, rb, rc, idx, float(bt["level"]))
        Zn = placebo_matrix(x, off, L, int(pcfg["reps"]), int(pcfg["seed"]))
        null = metric_matrix(np.where(Zn[:, col] == 1, rc[None, :], rt[None, :]), rc)
        obs = float(metric_matrix(r, rc)["sortino"][0])
        med = float(np.nanmedian(null["sortino"]))
        inc = evaluate(rt, rc, rest, jcfg)  # 기준 = (나θ)
        extra = {
            "덜 든 효과(귀무 중앙값 − 가)": med - b0,
            "시점 효과(칸 − 귀무 중앙값)": obs - med,
            "(라θ) − (나θ)": inc["ci"].loc["Sortino", "차이"],
            "(라θ) − (나θ) 하한": inc["ci"].loc["Sortino", "하한"],
            "(라θ) − (나θ) 상한": inc["ci"].loc["Sortino", "상한"],
            "p(v7 무작위 휴식, 기준 나θ)": inc["p"],
        }
        out[name] = {
            "det": d,
            "r": r,
            "ci": ci,
            "null": null,
            "inc": inc,
            "row": exit_row(d, ci, upper_tail_p(null["sortino"], obs), jcfg, extra),
        }
    return out


def theta_summary(det: pd.DataFrame, th: pd.DataFrame) -> pd.Series:
    """세타 청산의 발동 요약(진입 필터 없이 모든 주기에 적용한 표 기준)."""
    ex = det["exit"].to_numpy(bool)
    f = det.loc[ex, "foregone"]
    return pd.Series(
        {
            "주기": len(det),
            "되산 주기": int(ex.sum()),
            "되산 비율": float(ex.mean()),
            "확인일까지 달력일 중앙값": float(det.loc[ex, "cal_days_at_check"].median()),
            "첫 확인일(롤 다음 날)에 발동한 비율": float((det.loc[ex, "i_check"] == 1).mean()),
            "청산일의 남은 달력일 중앙값": float(det.loc[ex, "cal_days_left"].median()),
            "되산 주기 평균 보유일(거래일)": float(det.loc[ex, "hold_days"].mean()),
            "발동 때 목표(θ × 경과일) ÷ 프리미엄 중앙값": float(
                (det.loc[ex, "target"] / th.loc[det.index[ex], "prem"]).median()
            ),
            "발동 때 실제 번 몫(누적 손익 ÷ 프리미엄) 중앙값": float(
                (det.loc[ex, "gain_at_check"] / th.loc[det.index[ex], "prem"]).median()
            ),
            "청산 손익 ÷ 프리미엄 중앙값": float(
                (det.loc[ex, "pnl"] / th.loc[det.index[ex], "prem"]).median()
            ),
            "되산 뒤 들고 있었으면 나았던 비율": float((f > 0).mean()),
            "놓친 손익 합(%)": 100 * float(det["foregone"].sum()),
            "놓친 손익 중앙값(%)": 100 * float(f.median()),
            "놓친 손익 최소(%, 음수 = 청산이 막은 손실)": 100 * float(f.min()),
            "건너뛴 확인일(거래량 0)": int(det["skipped"].sum()),
            "청산가 대체 다리": int(det["alt"].sum()),
            "θ ÷ 프리미엄 중앙값(하루에 버는 몫)": float((th["theta"] / th["prem"]).median()),
            "θ × 만기까지 달력일 ÷ 프리미엄 중앙값": float(
                (th["theta_x_days"] / th["prem"]).median()
            ),
            "프리미엄을 θ로 다 버는 데 걸리는 달력일 중앙값": float(
                th["days_to_earn_prem"].median()
            ),
            "만기까지 달력일 중앙값": float(th["tau_days"].median()),
        }
    )


def theta_diagnosis(
    tab: pd.DataFrame, cyc: list, det: pd.DataFrame, cells: dict, B: dict, jcfg: dict
) -> dict:
    """세타 청산 칸의 수치가 어디서 왔는지 본다. 규칙이 아니라 원인 진단이다(사후).

    det: 진입 필터 없이 세타 청산을 모든 주기에 적용한 표((나θ)). cells: 칸 이름 → 주기별 표((나θ)와 (라θ) 셋).
    반환: timing(발동 시점별), entry(국면 진입 상태 × 발동), conc(칸별 집중도·하방 표본), top(기여가 큰 주기)."""
    rb, rc, r = tab["ret"].to_numpy(float), tab["r_cd"].to_numpy(float), det["ret"].to_numpy(float)
    ex, ic = det["exit"].to_numpy(bool), det["i_check"].to_numpy(float)
    when = np.where(
        ~ex,
        "발동 없음(만기 보유)",
        np.where(ic == 1, "첫 확인일(롤 다음 날)에 발동", "그 뒤에 발동"),
    )
    agg = dict(
        **{
            "주기": ("r", "size"),
            "(나θ) 평균 수익률(%)": ("r", "mean"),
            "(가) 평균 수익률(%)": ("rb", "mean"),
            "(나θ) 최악(%)": ("r", "min"),
            "(가) 최악(%)": ("rb", "min"),
            "(가)가 손실인 주기": ("neg", "sum"),
            "차이 합(%p)": ("d", "sum"),
        }
    )
    g = pd.DataFrame(
        {"발동": when, "r": 100 * r, "rb": 100 * rb, "d": 100 * (r - rb), "neg": rb < rc}
    )
    timing = g.groupby("발동").agg(**agg)
    ent = {}
    for name, b in B.items():
        x = np.asarray(b, float)
        st = np.where(
            x[[c["i0"] - 1 for c in cyc]] == 1,
            "나쁜 국면에서 진입(라θ는 쉼)",
            "좋은 국면에서 진입(라θ가 파는 주기)",
        )
        ent[name] = (
            g.assign(진입=st, 청산=np.where(ex, "되삼", "만기 보유"))
            .groupby(["진입", "청산"])
            .agg(**agg)
        )
    bt = jcfg["boot"]
    idx = boot_index(len(rb), bt["block"], int(bt["reps"]), int(bt["seed"]))
    conc, top = {}, {}
    for name, dd in cells.items():
        rr = dd["ret"].to_numpy(float)
        d = rr - rb
        o = np.argsort(-d)
        xs = rr - rc
        ci = boot_diff(rr, rb, rc, idx, float(bt["level"]))
        row = {
            "판 주기": int((~dd["rest"].to_numpy(bool)).sum()),
            "현금보다 못한 주기": int((xs < -1e-12).sum()),
            "가장 나쁜 초과수익(%)": 100 * float(xs.min()),
            "주기 평균 초과수익(%)": 100 * float(xs.mean()),
            "초과수익 표준편차(%)": 100 * float(xs.std(ddof=1)),
            "Sortino 차이": ci.loc["Sortino", "차이"],
            "Sharpe 차이": ci.loc["Sharpe", "차이"],
            "Sharpe 하한": ci.loc["Sharpe", "하한"],
            "Sharpe 상한": ci.loc["Sharpe", "상한"],
            "수익률 차이 합(%p)": 100 * float(d.sum()),
            "상위 3개 주기의 합(%p)": 100 * float(d[o[:3]].sum()),
        }
        for k in (1, 2, 3):
            m = np.ones(len(rr), bool)
            m[o[:k]] = False
            row[f"기여 상위 {k}개 제외 Sortino 차이"] = float(
                metric_matrix(rr[m], rc[m])["sortino"][0]
            ) - float(metric_matrix(rb[m], rc[m])["sortino"][0])
            row[f"기여 상위 {k}개 제외 Sharpe 차이"] = float(
                metric_matrix(rr[m], rc[m])["sharpe"][0]
            ) - float(metric_matrix(rb[m], rc[m])["sharpe"][0])
        row["뺀 주기(롤일)"] = ", ".join(str(tab["roll"].iloc[i].date()) for i in o[:3])
        conc[name] = row
        top[name] = pd.DataFrame(
            {
                "롤일": [tab["roll"].iloc[i].date() for i in o[:5]],
                "(가) 수익률(%)": 100 * rb[o[:5]],
                "칸 수익률(%)": 100 * rr[o[:5]],
                "차이(%p)": 100 * d[o[:5]],
                "쉼": dd["rest"].to_numpy(bool)[o[:5]],
                "되삼": dd["exit"].to_numpy(bool)[o[:5]],
                "보유 거래일": dd["hold_days"].to_numpy(float)[o[:5]],
            }
        )
    return {"timing": timing, "entry": ent, "conc": pd.DataFrame(conc).T, "top": top}
