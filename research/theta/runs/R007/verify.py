"""R007 timestamp evidence and paired checks."""

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

out = Path(__file__).parent
root = Path(sys.argv[1]) / "data"
t = pd.read_csv(out / "targets.csv", index_col="roll")
p = pd.read_csv(out.parent / "R006/paths.csv").query("day==0").set_index("roll")
r = pd.read_csv(out / "risk.csv").query("day==0").set_index("roll")
o = pd.read_parquet(
    root / "interim/k200_options.parquet",
    columns=["kind", "date", "expiry", "cp", "strike", "isu_cd"],
)
o = o[(o.kind == "monthly") & o.date.isin(pd.to_datetime(p.index))].set_index(
    ["date", "expiry", "cp", "strike"]
)
assert o.index.is_unique
rows = []
for roll, a in p.iterrows():
    path = root / "raw/drv__opt_bydd_trd" / (roll.replace("-", "") + ".parquet")
    raw = pd.read_parquet(path)
    raw = raw[raw.ISU_NM.str.endswith("(정규)")].set_index("ISU_CD")
    for cp, k in [("C", a.Kc), ("P", a.Kp)]:
        code = o.at[(pd.Timestamp(roll), pd.Timestamp(a.expiry), cp, k), "isu_cd"]
        z = raw.loc[code]
        pub = float(z.IMP_VOLT)
        assert abs(pub - 100 * t.loc[roll, cp + "pub"]) < 1e-8
        rows.append(
            [
                roll,
                cp,
                code,
                pub,
                100 * t.loc[roll, cp + "open"],
                100 * r.loc[roll, cp + "close"],
                hashlib.sha256(path.read_bytes()).hexdigest(),
            ]
        )
v = pd.DataFrame(
    rows, columns=["roll", "cp", "code", "published", "open_iv", "close_iv", "raw_hash"]
)
v.to_csv(out / "iv_timing.csv", index=False)
op = abs(v.published - v.open_iv)
cl = abs(v.published - v.close_iv)
print(
    "observed,close closer, median open close errors",
    cl.count(),
    (cl < op).sum(),
    op.median(),
    cl.median(),
)
l = pd.read_csv(out / "ledger.csv")
q = l[l.group == "X"]
print(
    "worst5 common", q[q.strategy != "XXX"].groupby("strategy").bp.nsmallest(5).values.reshape(4, 5)
)
# Paired stationary bootstrap of realised returns with targets held fixed
rng = np.random.default_rng(7001)
idx = rng.integers(133, size=(10000, 133))
for j in range(1, 133):
    idx[:, j] = np.where(rng.random(10000) < 1 / 3, idx[:, j], (idx[:, j - 1] + 1) % 133)


def stats(t):
    ret = t.ret.values[idx]
    excess = t.bp.values[idx]
    dn = np.sqrt((np.minimum(excess, 0) ** 2).mean(axis=1))
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.where(dn > 1e-9, np.sqrt(12) * excess.mean(axis=1) / dn, np.nan)
    return ((1 + ret).prod(axis=1) ** (12 / 133) - 1) * 100, s


ci = []
for group, df in l.groupby("group"):
    base, sort = stats(df[df.strategy == "S0"])
    for name in ["S1", "S2", "S3"]:
        ca, so = stats(df[df.strategy == name])
        ci.append(
            [
                group,
                name,
                *np.percentile(ca - base, [2.5, 97.5]),
                *np.nanpercentile(so - sort, [2.5, 97.5]),
                np.isfinite(so - sort).sum(),
            ]
        )
pd.DataFrame(
    ci,
    columns=["group", "strategy", "cagr_low", "cagr_high", "sortino_low", "sortino_high", "finite"],
).to_csv(out / "ci.csv", index=False)
print(ci[-3:])
print("code", hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
