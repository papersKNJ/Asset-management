"""필터·세타·교호항이 설명하는 월물별 초과수익과 손실 부분."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..inference import boot_index
from ..report import Report
from .execution import CELL_NAMES as NAMES
from .plots import C1, C2, C3, forest
from .regression import cond_reg, factorial_reg
from .sample import THETA_NAMES, Sample, Signals


def run_attribution(
    sample: Sample,
    signals: Signals,
    cfg: dict,
    report: Report,
    unwind: dict,
    theta: dict,
    figures: bool,
):
    """주기 고정효과 회귀 계수를 짝 차이와 대조한다."""
    months = sample.months
    cash = sample.cash
    base = sample.base
    flags, labels = signals.flags, signals.labels
    judgment = cfg["judgment"]
    bt = judgment["boot"]
    rgc = cfg["regression"]
    terms = ("β1 국면 진입 필터", "β2 세타 청산", "β3 필터 × 세타")
    roll_r = pd.DatetimeIndex(months["roll"])
    samples = {
        q["name"]: np.asarray(
            (roll_r >= pd.Timestamp(str(q["from"]))) & (roll_r <= pd.Timestamp(str(q["to"])))
        )
        for q in rgc["samples"]
    }
    sample_draws = {
        sn: boot_index(int(m.sum()), bt["block"], int(bt["reps"]), int(bt["seed"]))
        for sn, m in samples.items()
    }
    outcomes = {"초과수익": False, "손실 쪽": True}
    r_th = theta["θ"]["r"]
    models, rrow, mrow = {}, {}, {}
    for k in flags:
        r_f, r_b = unwind[k]["다"]["r"], theta[k]["r"]
        for ln, down in outcomes.items():
            for sn, m in samples.items():
                o = factorial_reg(
                    base[m],
                    r_th[m],
                    r_f[m],
                    r_b[m],
                    cash[m],
                    sample_draws[sn],
                    downside=down,
                    level=float(bt["level"]),
                    names=terms,
                )
                models[(k, ln, sn)] = o
                for nm, r in o.iterrows():
                    rrow[(labels[k], ln, sn, nm)] = dict(r) | {
                        "주기": o.attrs["n"],
                        "쌓은 행": o.attrs["rows"],
                    }
                mrow[(labels[k], ln, sn)] = dict(
                    zip(
                        [NAMES["가"], THETA_NAMES["나"], NAMES["다"], THETA_NAMES["라"]],
                        o.attrs["cells"],
                    )
                ) | {"주기": o.attrs["n"]}
    reg = pd.DataFrame(rrow).T.rename_axis(["국면", "종속변수", "표본", "계수 이름"])[
        [
            "주기",
            "쌓은 행",
            "계수",
            "표준오차",
            "t",
            "p",
            "90% 하한",
            "90% 상한",
            "연 환산(%p)",
            "짝 차이 평균",
        ]
    ]
    cellmean = pd.DataFrame(mrow).T.rename_axis(["국면", "종속변수", "표본"])
    report.add(reg, "tab_rg_60_요인회귀_계수")
    report.add(cellmean, "tab_rg_61_요인회귀_칸평균")

    if figures:
        RCOL = {terms[0]: C1, terms[1]: C2, terms[2]: C3}
        for no, ln in (("09", "초과수익"), ("10", "손실 쪽")):
            F = {}
            for k in flags:
                sel = (reg.index.get_level_values("국면") == labels[k]) & (
                    reg.index.get_level_values("종속변수") == ln
                )
                d = (
                    reg[sel]
                    .droplevel(["국면", "종속변수"])[["계수", "90% 하한", "90% 상한"]]
                    .astype(float)
                    .rename(columns={"계수": "차이"})
                )
                d["칸"] = d.index.get_level_values("계수 이름")
                d.index = [f"{nm} · {sn}" for sn, nm in d.index]
                F[labels[k]] = d
            fig = forest(
                F, f"요인 회귀의 계수와 90% 부트스트랩 구간: 종속변수 = {ln}(주기당 %)", RCOL
            )
            report.figure(fig, f"fig_rg_{no}_요인회귀_{ln.replace(' ', '')}")
    crow = {}
    for k in flags:
        bad = unwind[k]["다"]["det"]["rest"].to_numpy(float)
        for yn, yv in (("(가)의 초과수익", base - cash), ("세타 이득 (나θ) − (가)", r_th - base)):
            for sn, m in samples.items():
                crow[(labels[k], yn, sn)] = cond_reg(yv[m], bad[m])
    cond = pd.DataFrame(crow).T.rename_axis(["국면", "종속변수", "표본"])
    report.add(cond, "tab_rg_62_요인회귀_국면조건부")
    full = lambda k, ln: models[(k, ln, "전체")]
    ID_PAIR = max(float((o["계수"] - o["짝 차이 평균"]).abs().max()) for o in models.values())
    ID_SUM = max(
        abs(float(full(k, "초과수익")["계수"].sum()) - 100 * float((theta[k]["r"] - base).mean()))
        for k in flags
    )
    ID_B2 = max(
        abs(float(full(k, "초과수익").loc[terms[1], "계수"]) - 100 * float((r_th - base).mean()))
        for k in flags
    )
    ID_B1 = max(
        abs(
            float(full(k, "초과수익").loc[terms[0], "계수"])
            + float(cond.loc[(labels[k], "(가)의 초과수익", "전체"), "평균[y × 나쁜 국면](%)"])
        )
        for k in flags
    )
    ID_B3 = max(
        abs(
            float(full(k, "초과수익").loc[terms[2], "계수"])
            + float(
                cond.loc[(labels[k], "세타 이득 (나θ) − (가)", "전체"), "평균[y × 나쁜 국면](%)"]
            )
        )
        for k in flags
    )
    ID_CELL = max(
        abs(
            float(cellmean.loc[(labels[k], "초과수익", "전체"), THETA_NAMES["라"]])
            - 100 * float((theta[k]["r"] - cash).mean())
        )
        for k in flags
    )
    checks_r = pd.DataFrame(
        [
            {"확인": "계수 = 짝 차이의 평균(완전 요인 설계, 1e-10)", "통과": bool(ID_PAIR < 1e-10)},
            {"확인": "β1 + β2 + β3 = (라θ) − (가)의 평균(1e-10)", "통과": bool(ID_SUM < 1e-10)},
            {
                "확인": "β2 = (나θ) − (가)의 평균이고 세 국면에 같다(1e-10)",
                "통과": bool(ID_B2 < 1e-10),
            },
            {"확인": "β1 = −평균[(가)의 초과수익 × 나쁜 국면](1e-10)", "통과": bool(ID_B1 < 1e-10)},
            {"확인": "β3 = −평균[세타 이득 × 나쁜 국면](1e-10)", "통과": bool(ID_B3 < 1e-10)},
            {
                "확인": "칸 평균이 [Step 8]의 주기 수익률에서 바로 낸 값과 같다(1e-10)",
                "통과": bool(ID_CELL < 1e-10),
            },
            {
                "확인": f"쌓은 행 = 주기 × 4이고 표본이 전체 {len(months)}주기, 2026년 제외 {int(samples['2026년 제외'].sum())}주기다",
                "통과": bool(
                    (reg["쌓은 행"] == 4 * reg["주기"]).all()
                    and int(samples["전체"].sum()) == len(months)
                    and int(samples["2026년 제외"].sum()) == int((roll_r < "2026-01-01").sum())
                ),
            },
            {
                "확인": "쉰 주기 더미가 [Step 4]의 진입 비율과 맞는다(1e-12)",
                "통과": all(
                    abs(
                        1
                        - float(unwind[k]["다"]["det"]["rest"].mean())
                        - float(unwind[k]["다"]["row"]["진입 비율"])
                    )
                    < 1e-12
                    for k in flags
                ),
            },
        ]
    )
    report.add(checks_r, "tab_rg_63_요인회귀_확인포인트", index=False)
