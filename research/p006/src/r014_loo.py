"""Post-analysis: leave one more evaluation date out after removal of Aug 2022 and May 2026."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from .r002 import save
from .r012 import build
from .r013 import bounds,OMIT,SOURCES
from .r014 import SHORT,decide,direction


def main(out):
    t=pd.read_csv("runs/R010/signals.csv")
    s=pd.read_csv("runs/R002/daily.csv").query("m==5").sort_values("date").set_index("date").spot
    t["spread"]=(t.k3_iv+t.k4_iv-t.k1_iv-t.k2_iv)/2
    t["skew"]=t.spread/(100*np.log((t.k3+t.k4)/(t.k1+t.k2)))
    ret=100*np.log(s).diff()
    for days in (5,10,15,20):
        t["rv"+str(days)]=t.signal.map(ret.rolling(days).std()*np.sqrt(252))
    t["rv"]=t.rv20
    for days,key in ((5,"mom"),(10,"mom10")):
        t[key]=t.signal.map(ret.rolling(days).sum())
    o={k:pd.read_csv("runs/R010/outcomes_"+k+".csv") for k in ("E","L")}
    ref={k:None for k in o}  # nonempty omit forces R010 to fit from scratch
    days=t.loc[t.ready,"expiry"].iloc[8:]
    days=days[~days.isin(OMIT["both"])]
    assert len(days)==14
    rows=[]
    for drop in days:
        for f in build(t,o,ref,omit=(*OMIT["both"],drop)):
            g=bounds(f)
            q=g[g.forecast]
            assert len(g)==134 and len(q)==13 and not q.expiry.isin([*OMIT["both"],drop]).any()
            for src in SOURCES:
                _,loss,_,call=decide(direction(q),q["L_"+src].to_numpy(),q.l0.to_numpy(),
                                    q.p.to_numpy(),q.other.to_numpy(),np.asarray(SHORT))
                for j,(lo,hi) in enumerate(SHORT):
                    filled=call[j]&q.paired.to_numpy()
                    rows.append(dict(drop=drop,calendar=len(g),eligible=len(q),stage=g.stage.iat[0],
                           horizon=g.horizon.iat[0],source=src,low_pct=lo,high_pct=hi,
                           fills=filled.sum(),mean_bp=q.y[filled].sum()/134,
                           vs_original_bp=q.y[filled].sum()/134-g["gain_"+src].mean(),
                           mae=np.nanmean(abs(loss[j]-q.loss.to_numpy())),dates="|".join(q.expiry[filled])))
    df=pd.DataFrame(rows)
    save(df,out,"leave_one")
    print(df.query("horizon==15 and source=='linear' and low_pct==0 and high_pct==50")[
           ["drop","stage","fills","mean_bp","vs_original_bp","dates"]].round(5).to_string(index=False))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("out",type=Path)
    main(ap.parse_args().out)
