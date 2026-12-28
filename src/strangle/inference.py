"""짝 표본 정상 부트스트랩과 무작위 휴식 대조군. 지표별 유효 반복 수를 보존한다."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .metrics import KEYS, metric_matrix, rule_returns


def boot_index(n: int, block: float, reps: int, seed: int) -> np.ndarray:
    """정상 부트스트랩(Politis–Romano)으로 뽑은 주기 번호 (reps × n). 같은 번호를 규칙·B0·현금에 함께 써서 짝을 지킨다."""
    from arch.bootstrap import StationaryBootstrap

    bs = StationaryBootstrap(block, np.arange(n), seed=seed)
    return np.array([np.asarray(d[0][0]) for d in bs.bootstrap(reps)]).astype(int)


def boot_diff(r, rb, rc, idx, level=0.90) -> pd.DataFrame:
    """규칙 − B0의 지표 차이와 백분위 구간. 무한대·NaN인 반복은 빼고 유효 반복 수를 적는다."""
    r, rb, rc = (np.asarray(a, float) for a in (r, rb, rc))
    A, B = metric_matrix(r[idx], rc[idx]), metric_matrix(rb[idx], rc[idx])
    a0, b0 = metric_matrix(r, rc), metric_matrix(rb, rc)
    rows = {}
    for name, k in KEYS.items():
        with np.errstate(invalid="ignore"):
            d = A[k] - B[k]  # 무한대끼리의 차(NaN)는 아래에서 뺀다
        d = d[np.isfinite(d)]
        lo, hi = (
            np.quantile(d, [(1 - level) / 2, 1 - (1 - level) / 2]) if len(d) else (np.nan, np.nan)
        )
        rows[name] = {
            "규칙": float(a0[k][0]),
            "B0": float(b0[k][0]),
            "차이": float(a0[k][0] - b0[k][0]),
            "하한": float(lo),
            "상한": float(hi),
            "유효 반복": len(d),
        }
    return pd.DataFrame(rows).T


def upper_tail_p(null, obs) -> float:
    """p = (1 + #{귀무 ≥ 관측}) / (1 + 귀무 수). 정의 안 되는 귀무 값은 뺀다."""
    null = np.asarray(null, float)
    null = null[~np.isnan(null)]
    if np.isnan(obs) or not len(null):
        return np.nan
    return float((1 + np.sum(null >= obs - 1e-12)) / (1 + len(null)))


def random_rest(rb, rc, rest, perms=10000, seed=0, r_off=None) -> dict:
    """무작위 휴식 대조. 진입·휴식 수열을 (가) 원형 이동 1 … n−1 전부, (나) 무작위 순열 perms회로 바꾼 귀무분포.

    반환: obs(지표 dict), shift·perm(지표별 귀무 배열), p_shift·p_perm(지표별 p), shift_median(지표별 중앙값)."""
    rb, rc, rest = (np.asarray(a, float) for a in (rb, rc, rest))
    ro = (
        rc if r_off is None else np.asarray(r_off, float)
    )  # 쉰 주기의 수익률(기본 현금. 2A에서 국고채)
    n = len(rb)
    obs = {k: float(v[0]) for k, v in metric_matrix(rule_returns(rb, ro, rest), rc).items()}
    Zs = np.array([np.roll(rest, m) for m in range(1, n)]) if n > 1 else rest[None, :]
    rng = np.random.default_rng(seed)
    Zp = rng.permuted(np.tile(rest, (perms, 1)), axis=1)
    out = {"obs": obs}
    for tag, Z in (("shift", Zs), ("perm", Zp)):
        out[tag] = metric_matrix(np.where(Z == 1, ro, rb), rc)
        out[f"p_{tag}"] = {k: upper_tail_p(out[tag][k], obs[k]) for k in obs}
    med = lambda v: (
        float(np.median(v[~np.isnan(v)])) if (~np.isnan(v)).any() else np.nan
    )  # 전부 정의 안 되면 NaN(예: 낙폭이 없는 Calmar)
    out["shift_median"] = {k: med(np.asarray(out["shift"][k], float)) for k in obs}
    return out


def verdict(lo: float, p: float, entry: float, jcfg: dict) -> dict:
    """원 연구의 판정: 구간 하한 > 0이고 p < 기준이면 '개선', 하나만 맞으면 '시사', 아니면 '개선으로 보지 않음'. 진입 비율이 범위 밖이면 퇴화."""
    a = bool(np.isfinite(lo) and lo > 0)
    b = bool(np.isfinite(p) and p < float(jcfg["p_level"]))
    d0, d1 = jcfg["degenerate"]
    return {
        "구간 하한 > 0": a,
        f"p < {jcfg['p_level']}": b,
        "판정": "개선" if a and b else ("시사" if a or b else "개선으로 보지 않음"),
        "퇴화": bool(entry < d0 or entry > d1),
    }


def evaluate(rb, rc, rest, jcfg: dict, r_off=None) -> dict:
    """한 규칙의 판정 묶음. 반환: n, entry, ci(지표 차이와 구간), rand(무작위 휴식), p(판정용 p), verdict.

    r_off = 쉰 주기의 수익률(기본 현금 rc). 초과수익은 언제나 rc 기준이다."""
    rb, rc, rest = (np.asarray(a, float) for a in (rb, rc, rest))
    ro = rc if r_off is None else np.asarray(r_off, float)
    n = len(rb)
    r = rule_returns(rb, ro, rest)
    bt = jcfg["boot"]
    ci = boot_diff(
        r, rb, rc, boot_index(n, bt["block"], int(bt["reps"]), int(bt["seed"])), float(bt["level"])
    )
    rand = random_rest(rb, rc, rest, int(jcfg["random"]["perms"]), int(jcfg["random"]["seed"]), ro)
    ps, pp = rand["p_shift"]["sortino"], rand["p_perm"]["sortino"]
    p = max(ps, pp)
    entry = float((rest == 0).mean())
    return {
        "n": n,
        "entry": entry,
        "r": r,
        "ci": ci,
        "rand": rand,
        "p_shift": ps,
        "p_perm": pp,
        "p": p,
        "verdict": verdict(ci.loc["Sortino", "하한"], p, entry, jcfg),
    }
