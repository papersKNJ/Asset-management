"""R012. Refit the affected R010 and R011 histories on a fixed monthly calendar."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from .r002 import save
from .r012 import inputs,build,MAIN,AUG


def configs(t):
    yield "base","main",{}
    for fee in [0,2,5]:
        yield "fee",str(fee),dict(fee=fee)
    for b in [.25,4.]:
        yield "penalty",str(b),dict(penalty=b)
    for day in t.loc[t.ready,"expiry"]:
        yield "omit",day,dict(omit=(day,))
    for year in sorted(t.expiry.str[:4].unique()):
        yield "year",year,dict(omit=tuple(t.expiry[t.expiry.str.startswith(year)]))


def main(out):
    t,o,ref,_,_=inputs(out)
    rows=[]
    cases=[]
    for kind,key,kw in configs(t):
        for g in build(t,o,ref,**kw):
            f=g[g.forecast]
            a=g[g.test_loss]
            v=f[["stage","horizon","expiry","p","upper","l0","raw","L_linear","L_positive",
                 "ev_linear","ev_positive","call_linear","call_positive","paired","high","y","loss"]]
            cases.append(v.assign(kind=kind,key=key))
            for m in MAIN:
                call=g["call_"+m]
                b=g[call&g.paired]
                rows.append(dict(kind=kind,key=key,stage=g.stage.iat[0],horizon=g.horizon.iat[0],
                    method=m,calendar=len(g),n=len(f),orders=call.sum(),fills=len(b),wins=b.y.gt(0).sum(),
                    bp=g["gain_"+m].mean(),no_aug_bp=(g["gain_"+m]*g.expiry.ne(AUG)).mean(),
                    brier=((f.p-f.high.astype(float))**2).mean(),n_loss=len(a),
                    mae=(a["L_"+m]-a.loss).abs().mean(),minimum=f["L_"+m].min(),
                    zeros=f["L_"+m].eq(0).sum(),dates="|".join(b.expiry)))
    s=pd.DataFrame(rows)
    save(s,out,"sensitivity")
    save(pd.concat(cases,ignore_index=True),out,"sensitivity_predictions")
    print(s[s.horizon==10].groupby(["kind","stage","method"]).bp.agg(["size","min","max"]).round(4))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("out",type=Path)
    main(ap.parse_args().out)
