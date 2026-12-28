"""Rebuild the original side-rg2x2 inputs. Never read the target spreadsheet."""

import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
sys.path[:0] = [str(root / "src"), str(root / ".venv/Lib/site-packages")]
import numpy as np
import pandas as pd
from volkit import rg2x2 as rg
from volkit.v7 import common, data, engine, stage3

out = Path(__file__).resolve().parents[1] / "runs/R002"
cfg = common.load_cfg()
inp = data.load_inputs(cfg)
cal = inp["cal"]
px = inp["px"]
cy = data.cycle_table(cal)
ret = rg.log_returns(px.close)
par = rg.ms_params(ret, cy, cfg["rs"])
pi = rg.ms_daily(ret, cy, par)
B = np.array([rg.rv_regime(ret)["bad"], rg.ms_regime(pi)["bad"], rg.vr_regime(ret)["bad"]])
print("refitted", par.pi.count(), flush=True)
opt = data.load_options_monthly()
full, _ = engine.build_b0(opt, px, inp["cash"], cy, cfg["benchmark"])
ev = full.loc[full.status == "ok"].copy()
assert len(ev) == 133 and str(ev.roll.min().date()) == "2015-08-17"
panel = stage3.leg_panel(opt, px, ev, cy)
C = rg.prep_cycles(ev, panel, cal)
lo, hi = rg.span(C)
cd = inp["rates"]["CD(91일)"].reindex(cal).ffill().shift() / 100
th = rg.entry_theta(ev, {j: cd.loc[t] for j, t in ev.roll.items()})
assert np.isfinite(th.theta).all()
z = B[:, lo : hi + 1]
assert np.isfinite(z).all()
pd.DataFrame(z.T, index=cal[lo : hi + 1], columns=list("ABC")).to_csv(
    out / "states.csv", index_label="date"
)
rows = []
for c in C:
    j = c["j"]
    x = ev.loc[j]
    for i, t in enumerate(c["days"]):
        rows.append(
            [
                x.roll,
                t,
                c["i0"] - lo + i,
                x.K_c,
                x.K_p,
                x.C0,
                x.P0,
                c["r_cd"],
                c["pay"],
                c["mark"][i],
                c["xfill"][i],
                c["xalt"][i],
                int(c["vol0"][i]),
                th.loc[j, "theta"],
            ]
        )
pd.DataFrame(
    rows,
    columns=[
        "roll",
        "date",
        "pos",
        "Kc",
        "Kp",
        "call",
        "put",
        "cd",
        "pay",
        "mark",
        "fill",
        "alt",
        "skip",
        "theta",
    ],
).to_csv(out / "paths.csv", index=False)
print(len(ev), len(rows), z.shape)
