"""R014 audit from K200 observations, R010 option inputs and R007 cash/settlement ledger."""
import argparse
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd
from .r001 import sha
from .verify_r012 import fit_independent,recompute_prior


def main(v,out):
    inputs=Path("runs/R013/verification_inputs.sha256").read_text()
    for line in inputs.splitlines():
        expected,k=line.split(maxsplit=1)
        path=v/k[2:] if k.startswith("V/") else Path(k)
        assert sha(path)==expected
    (out/"verification_inputs.sha256").write_text(inputs,encoding="utf8",newline="\n")
    spot=pd.read_parquet(v/"data/interim/k200_ohlc.parquet").close
    t=pd.read_csv("runs/R010/signals.csv").set_index("base")
    r=pd.read_csv("runs/R007/cycles.csv").set_index(["stage","base"])
    c=pd.read_csv(out/"cycles.csv").set_index(["scenario","stage","horizon","expiry"])
    p=pd.read_csv(out/"predictions.csv")
    lookup={tuple(getattr(z,f) for f in ("scenario","stage","horizon","expiry","source","low_pct","high_pct")):z for z in p.itertuples()}
    s=pd.read_csv(out/"performance.csv").set_index(["scenario","stage","horizon","source","low_pct","high_pct"])
    err={k:[] for k in ("prior","p","start","bounds","severity","ev","realized_bp","mae","mean_bp")}
    counts=0
    limits={"base":set(),"aug":{"2022-08-11"},"may":{"2026-05-14"},"both":{"2022-08-11","2026-05-14"}}
    for scenario,omit in limits.items():
        for st in ("E","L"):
            prior_x,prior_p,prior_l,breach,losses,history,errors=[],[],[],[],[],[],[]
            book={}
            for base,u in t.iterrows():
                if not u.ready or u.expiry in omit:
                    assert not c.loc[(scenario,st,10,u.expiry),"forecast"]
                    continue
                z=r.loc[(st,base)]
                assert z.signal==u.signal and z.signal<z.order_date<u.expiry
                assert spot.index[spot.index.get_loc(u.signal)+(1 if st=="E" else 3)].strftime("%Y-%m-%d")==z.order_date
                closes=spot.loc[:u.signal].iloc[-21:].to_numpy()
                ret=np.diff(np.log(closes))
                x=[(u.k3_iv+u.k4_iv-u.k1_iv-u.k2_iv)/(200*np.log((u.k3+u.k4)/(u.k1+u.k2))),
                   100*ret[-5:].sum()]+[100*ret[-n:].std(ddof=1)*np.sqrt(252) for n in (5,10,15,20)]
                raw,U,p0,L0,A=recompute_prior(u,errors,history)
                prior_x.append(x)
                prior_p.append(p0)
                prior_l.append(L0)
                # The pending decision is created before any current settlement is used.
                pending=[]
                if len(history)>=8:
                    for j,n in enumerate((5,10,15,20),2):
                        key=(scenario,st,n,u.expiry)
                        row=c.loc[key]
                        X=np.array(prior_x)[:,[0,1,j]]
                        d=np.array(losses)
                        hist=X[:-1][np.isfinite(d)]
                        mn,mx=np.min(hist,0),np.max(hist,0)
                        outside=(X[-1]<mn)|(X[-1]>mx)
                        assert row.out_n==outside.sum() and row.out_rv==int(outside[2])
                        assert row.out_skew==int(outside[0]) and row.out_mom==int(outside[1])
                        for k,lo,hi in zip(("skew","mom","rv"),mn,mx):
                            err["bounds"].extend([abs(lo-row["lo_"+k]),abs(hi-row["hi_"+k])])
                        counts+=1
                        prob,lin,pos=fit_independent(X,np.array(breach,float),d,np.array(prior_p),np.array(prior_l))
                        err["prior"].extend(np.abs([row.upper-U,row.p0-p0,row.l0-L0,row.other-A]))
                        err["p"].append(abs(prob-row.p))
                        for src,x1 in (("linear",max(lin,0)),("positive",pos)):
                            err["start"].append(abs(x1-row["L_"+src]))
                            mode="below" if X[-1,-1]<mn[-1] else ("above" if X[-1,-1]>mx[-1] else "inside")
                            assert row.direction==mode
                            for lower,upper in product((0,10,25,50,75,100),repeat=2):
                                v0=lookup[key+(src,lower,upper)]
                                weight={"below":lower,"above":upper,"inside":0}[mode]
                                m=x1+(L0-x1)*weight/100.
                                ev=A-prob*(A+m)
                                switch=m<A*(1/prob-1)
                                err["severity"].append(abs(v0.estimate-m))
                                err["ev"].append(abs(v0.ev-ev))
                                assert v0.call==switch and abs(v0.weight-weight/100)<1e-10
                                pending.append(((n,src,lower,upper),v0,switch,m))
                term=spot.at[u.expiry]
                Y=z.cash_bp+z.settle_bp
                assert abs(Y-1e4*(z.roll-z.buy))<1e-8
                D=max(-Y,0.) if term>U and z.paired else np.nan
                for spec,v0,switch,m in pending:
                    abs_err,gains=book.setdefault(spec,([],[]))
                    assert (term>U)==v0.high and bool(z.paired)==v0.paired
                    if np.isfinite(D):
                        abs_err.append(abs(D-m))
                        assert abs(v0.mae_component-abs_err[-1])<1e-6
                    else:
                        assert np.isnan(v0.mae_component)
                    gains.append(Y if switch else 0.)
                    err["realized_bp"].append(abs(v0.gain_bp-gains[-1]))
                history.append((term/closes[-1]-1)/u.v)
                if z.paired:
                    errors.append((z.cash_bp-raw)/u.unit)
                breach.append(term>U)
                losses.append(D)
            for k,(ae,gains) in book.items():
                row=s.loc[(scenario,st,*k)]
                assert row.calendar==134 and row.scored==len(ae)
                err["mae"].append(abs(np.mean(ae)-row.mae))
                err["mean_bp"].append(abs(sum(gains)/134-row.mean_bp))
            print(scenario,st,len(history),"signals",len(book),"policy rows")
    assert counts==480 and len(err["severity"])==34560
    for name,values in err.items():
        print(name,len(values),"max abs difference",max(values))
        assert np.isfinite(values).all() and max(values)<(1e-8 if name in ("p","bounds") else 1e-6)
    print("PASS")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("v",type=Path)
    ap.add_argument("out",type=Path)
    args=ap.parse_args()
    main(args.v,args.out)
