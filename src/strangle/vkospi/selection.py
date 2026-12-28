"""롤일 거래 여부를 반영한 최근방 행사가 선정. 당일 종가 가용성은 사후적 가정이다."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import portfolio


def choose_tradable(
    opt: pd.DataFrame, cycles: pd.DataFrame, px: pd.DataFrame, otm: float, step: float
):
    """롤일에 거래된(시가 또는 종가가 있는) 행사가 가운데 목표가에 가장 가까운 것을 고른다(같은 거리면 바깥쪽).

    반환: (엔진에 넣을 시세, 고른 내역 표). 시세는 롤일·그 결제월·그 권리의 다른 행사가 행만 뺀 것이라,
    엔진의 행사가 규칙(pick_strike)이 고른 행사가를 그대로 집는다. 다른 날의 시세는 건드리지 않는다."""
    O = px["open"].to_numpy(float)
    first = opt["date"].min()
    rolls = cycles[(cycles["roll"] >= first) & cycles["complete"]]
    sub = opt[opt["date"].isin(set(rolls["roll"]))]
    chains = {k: g for k, g in sub.groupby(["date", "expiry_code"])}
    keep, rows = [], {}
    for j, p in rolls.iterrows():
        g = chains.get((p["roll"], p["code"]))
        if g is None:
            continue
        S0 = O[int(p["i_roll"])]
        row = {"roll": p["roll"], "S0": S0}
        for cp, tgt, sign in (("C", S0 * (1 + otm), 1.0), ("P", S0 * (1 - otm), -1.0)):
            gg = g[g["cp"] == cp]
            ideal = portfolio.pick_strike(gg["strike"].to_numpy(float), tgt, cp, step)["strike"]
            ok = gg[gg["open"].notna() | gg["close"].notna()]
            row |= {
                f"target_{cp}": tgt,
                f"ideal_{cp}": ideal,
                f"n_listed_{cp}": len(gg),
                f"n_traded_{cp}": len(ok),
            }
            if not len(ok):
                row |= {f"K_{cp}": np.nan, f"moved_{cp}": "거래된 행사가 없음"}
                continue
            ks = ok["strike"].to_numpy(float)
            d = np.abs(ks - tgt)
            best = ks[np.isclose(d, d.min(), atol=1e-7)]
            K = float(best.max() if sign > 0 else best.min())  # 같은 거리면 바깥쪽
            row |= {
                f"K_{cp}": K,
                f"moved_{cp}": ""
                if np.isclose(K, ideal)
                else ("바깥쪽" if sign * (K - ideal) > 0 else "안쪽"),
                f"otm_{cp}": sign * (K / S0 - 1),
            }
            keep.append({"date": p["roll"], "expiry_code": p["code"], "cp": cp, "_keep": K})
        rows[j] = row
    kd = pd.DataFrame(keep, columns=["date", "expiry_code", "cp", "_keep"])
    if kd.empty:
        raise ValueError("No tradable strikes in the requested cycles")
    m = opt.merge(kd, on=["date", "expiry_code", "cp"], how="left")
    drop = m["_keep"].notna().to_numpy() & ~np.isclose(
        m["strike"].to_numpy(float), m["_keep"].fillna(-1).to_numpy(float), atol=1e-7
    )
    return opt[~drop].reset_index(drop=True), pd.DataFrame.from_dict(
        rows, orient="index"
    ).rename_axis("j")


def build_portfolio(opt, px, cash, cycles, bcfg: dict, otm: float):
    """OTM k 양매도. 반환: (평가 주기 표(status ok), 일별 표, 고른 내역 표, 전체 주기 표)."""
    opt_f, picks = choose_tradable(opt, cycles, px, otm, float(bcfg["strike_step"]))
    tab, daily = portfolio.build_b0(opt_f, px, cash, cycles, bcfg | {"otm_pct": otm})
    ok = tab[tab["status"] == "ok"].copy()
    ok["i_roll"] = cycles.loc[ok.index, "i_roll"].astype(int)
    ok["i_exp"] = cycles.loc[ok.index, "i_exp"].astype(int)
    return ok, daily, picks, tab


def portfolio_summary(tab: pd.DataFrame, picks: pd.DataFrame, all_tab: pd.DataFrame) -> dict:
    pk = picks.loc[picks.index.intersection(tab.index)]
    st = all_tab["status"].value_counts()
    return {
        "평가 주기": len(tab),
        "첫 롤일": tab["roll"].min().date(),
        "마지막 만기": tab["expiry"].max().date(),
        "제외 주기(체결 불가 등)": int(
            sum(v for k, v in st.items() if k not in ("ok", "incomplete"))
        ),
        "행사가 옮김: 콜(주기)": int((pk["moved_C"] != "").sum()),
        "행사가 옮김: 풋(주기)": int((pk["moved_P"] != "").sum()),
        "그중 안쪽으로: 콜": int((pk["moved_C"] == "안쪽").sum()),
        "그중 안쪽으로: 풋": int((pk["moved_P"] == "안쪽").sum()),
        "실제 OTM 평균: 콜(%)": 100 * float(pk["otm_C"].mean()),
        "실제 OTM 평균: 풋(%)": 100 * float(pk["otm_P"].mean()),
        "실제 OTM 최소: 콜(%)": 100 * float(pk["otm_C"].min()),
        "실제 OTM 최소: 풋(%)": 100 * float(pk["otm_P"].min()),
        "시가 없어 종가로 체결(다리)": int(
            (tab["src_c"] == "close").sum() + (tab["src_p"] == "close").sum()
        ),
        "프리미엄 ÷ K_p 평균(%)": 100 * float((tab["prem"] / tab["K_p"]).mean()),
        "만기 손익 < 0인 주기": int((tab["pnl"] < 0).sum()),
    }
