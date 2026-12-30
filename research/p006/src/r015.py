"""P006 R015: sequential upper-breach probabilities; all policies use the same R010 severity."""
from pathlib import Path
from itertools import product
import argparse
import pandas as pd
import numpy as np
from scipy.special import expit,logit
from scipy.optimize import brentq
from .r001 import sha
from .r002 import save
from .r011 import baseline,fit
from .r014 import SCENARIOS as SHARED,KEY
from .r013 import AUG,MAY,OMIT

OCT="2025-10-02"
SCENARIOS={**SHARED,"oct":(1,(OCT,)),"triple":(1,(AUG,MAY,OCT))}
GROUP=["stage","horizon","model"]
ZONE=("below","inside","above")
MODELS=("r010","pooled","free","asym","low_only","high_only","weak","strong","cold",
        "r012","r012_asym")
FIXED={f"odds_{lo}_{hi}":(x,y) for (lo,x),(hi,y) in product(
    [("1",1.),("3q",.75),("half",.5),("q",.25)],[("1",1.),("4over3",4/3),("2",2.),("4",4.)])}
ALL=MODELS+tuple(FIXED)
COMPACT=("r010","pooled","free","asym","weak","strong","cold","r012","r012_asym",
         "odds_half_2","odds_q_4")


def inputs(out):
    hashes=[]
    def read(n,name):
        f=Path(f"runs/R{n:03d}")/(name+".csv")
        known={k:h for h,k in (line.split(maxsplit=1) for line in (f.parent/"manifest.sha256").read_text().splitlines())}
        assert sha(f)==known[f.as_posix()]
        hashes.append(sha(f)+"  "+f.as_posix())
        return pd.read_csv(f)
    t=read(10,"signals")
    ref={k:g.reset_index(drop=True) for k,g in read(10,"predictions").groupby("stage")}
    o={k:read(10,"outcomes_"+k) for k in ("E","L")}
    s=read(2,"daily").query("m==5").sort_values("date").set_index("date").spot
    fees=read(6,"scenario_cycles").query("screen=='base' and carry=='base'")
    old=read(14,"cycles")
    (out/"inputs.sha256").write_text("\n".join(hashes)+"\n",encoding="utf8",newline="\n")
    t["spread"]=(t.k3_iv+t.k4_iv-t.k1_iv-t.k2_iv)/2
    t["skew"]=t.spread/(100*np.log((t.k3+t.k4)/(t.k1+t.k2)))
    ret=100*np.log(s).diff()
    for n in (5,10,15,20):
        t["rv"+str(n)]=t.signal.map(ret.rolling(n).std()*np.sqrt(252))
    t["rv"]=t.rv20
    for n,k in ((5,"mom"),(10,"mom10")):
        t[k]=t.signal.map(ret.rolling(n).sum())
    return t,ref,o,fees,old


def shift(p,y,penalty=1.):
    """Independent regularized logit offsets. Empty history implies no update."""
    if len(p)==0:
        return 0.
    base=logit(p)
    return brentq(lambda b: np.sum(expit(base+b)-y)+penalty*b,-100.,100.,xtol=1e-13)


def classify(x,prior):
    if len(prior)<2:
        return "unseeded",np.nan,np.nan
    lo,hi=min(prior),max(prior)
    return ("below" if x<lo else "above" if x>hi else "inside"),lo,hi


def adjustments(p0,pr,hist,tag):
    # Each historical observation retains its own direction at its signal date.
    side=tag in ("below","above")
    z=np.array([x[0] for x in hist],dtype=str)
    label=np.array([x[1] for x in hist],float)
    r0=np.array([x[2] for x in hist],float)
    r12=np.array([x[3] for x in hist],float)
    post=np.array([x[4] for x in hist],bool)
    same=z==tag
    ext=np.isin(z,["below","above"])
    def estimate(ix,k=1.,offset=r0):
        return shift(offset[ix],label[ix],k) if side else 0.
    def clamp(b):
        return min(b,0.) if tag=="below" else max(b,0.) if tag=="above" else 0.
    b=estimate(same)
    ab=clamp(b)
    shifts=dict(r010=0.,pooled=estimate(ext),free=b,asym=ab,
                low_only=ab if tag=="below" else 0.,high_only=ab if tag=="above" else 0.,
                weak=clamp(estimate(same,4.)),strong=clamp(estimate(same,.25)),
                cold=clamp(estimate(same&post)),r012=0.,r012_asym=clamp(estimate(same,offset=r12)))
    assert tuple(shifts)==MODELS
    for name,(lo,hi) in FIXED.items():
        shifts[name]=np.log(lo if tag=="below" else hi if tag=="above" else 1.)
    result={m:expit(logit(pr if m.startswith("r012") else p0)+b0) for m,b0 in shifts.items()}
    return dict(same_n=same.sum(),same_events=int(label[same].sum()),same_expected=r0[same].sum(),
                outside_n=ext.sum(),prior_b=b,asym_b=ab,prior_dates="|".join(h[5] for h in hist if h[0]==tag),
                **{"prob_"+m:p for m,p in result.items()})


def walk(d,a,vol):
    """Never expose current H, trades or settlement to the probability and decision calculations."""
    X=np.column_stack([d["skew"],d.mom,vol])
    valid=(d.ready&~d.omitted).to_numpy()
    hist,all_rows,past_rv,past_dates,rows=[],[],[],[],[]
    for i in np.flatnonzero(valid):
        t=d.iloc[i]
        assert not all_rows or all_rows[-1][0]<t.signal
        assert t.forecast==(len(all_rows)>=8)
        zone,lo,hi=classify(vol.iat[i],past_rv)
        x0=logit(t.p0)
        if all_rows:
            x,y,p=zip(*(u[1:] for u in all_rows))
            b,_=fit(np.asarray(x),X[i],np.asarray(y,float),logit(p))
            pr=expit(x0+b)
        else:
            pr=t.p0
        data=dict(pos=i,direction=zone,lo_rv=lo,hi_rv=hi,n_range=len(past_rv),
                  range_dates="|".join(past_dates),n_prior=len(all_rows),
                  last_expiry=all_rows[-1][0] if all_rows else None,p12=pr)
        if t.forecast:
            assert zone in ZONE
            data.update(adjustments(t.p0,pr,hist,zone))
            data["cutoff"]=t.other/(t.other+t.l0) if t.other>0 else 0.
        rows.append(data)
        # Release labels only after the forecast. Unfilled signals still have an index outcome.
        event=int(a.high.iat[i])
        all_rows.append((t.expiry,X[i],event,t.p0))
        if zone!="unseeded":
            hist.append((zone,event,t.p0,pr,t.forecast,t.expiry))
        if event and a.paired.iat[i]:
            past_rv.append(vol.iat[i])
            past_dates.append(t.expiry)
    keep=["stage","base","expiry","signal","ready","omitted","forecast","upper","other","l0","p0"]
    return d[keep].assign(rv_input=vol).join(pd.DataFrame(rows).set_index("pos"))


def forecasts(g):
    q=g[g.forecast].copy()
    cols=[*KEY,"fee_bp","base","expiry","signal","order_date","rv_input","direction","lo_rv","hi_rv",
          "n_range","same_n","same_events","same_expected","prior_dates","p0","p12","other","l0","cutoff",
          "upper","terminal","paired","high","y"]
    v=q[["prob_"+m for m in ALL]].to_numpy().T
    a=q[cols].iloc[np.tile(np.arange(len(q)),len(ALL))].reset_index(drop=True)
    a["model"]=np.repeat(ALL,len(q))
    a["p"]=v.ravel()
    a["odds_ratio"]=np.exp(logit(a.p)-logit(a.p0))
    assert a.p.between(0,1,inclusive="neither").all() and (a.l0>0).all()
    a["ev"]=(1-a.p)*a.other-a.p*a.l0
    a["call"]=a.ev>0
    np.testing.assert_array_equal(a.call,a.p<a.cutoff)
    a["filled"]=a.call&a.paired
    a["gain_bp"]=a.call*a.y
    a["brier"]=(a.p-a.high.astype(float))**2
    a["logloss"]=-np.log(np.where(a.high,a.p,1-a.p))
    return a


def calendar(t,ref,o,fees,old):
    for sc,(fee,omit) in SCENARIOS.items():
        for st,obs in o.items():
            d,a=baseline(t,obs,st,ref[st],fee=fee,omit=omit)
            u=fees.query("stage==@st and fee_bp==@fee").sort_values("base").reset_index(drop=True)
            assert u.base.equals(t.base)
            a["buy"]=u.prior.where(t.ready,u.H)
            a["roll"]=u.roll5.where(t.ready,u.H)
            np.testing.assert_allclose((a.roll-a.buy)*1e4,a.y,atol=1e-8,rtol=0)
            for n in (5,10,15,20):
                g=walk(d,a,t["rv"+str(n)]).assign(horizon=n,scenario=sc,fee_bp=fee)
                g=g.merge(a[["base","order_date","stock","days","roll","buy","y","paired","terminal","high"]],
                          on="base",validate="1:1")
                q=g[g.forecast]
                check=old[(old.scenario==sc)&(old.stage==st)&(old.horizon==n)&old.forecast]
                assert len(g)==134 and len(q)==16-len(omit)
                if sc in SHARED:
                    for k in ("expiry","direction","high","paired"):
                        assert q[k].tolist()==check[k].tolist()
                    for k in ("p0","upper","l0","other","p12","lo_rv","hi_rv","y","buy","roll"):
                        np.testing.assert_allclose(q[k],check[k if k!="p12" else "p"],rtol=0,atol=1e-8)
                yield g


def small():
    assert classify(1,[1,2])[0]==classify(2,[1,2])[0]=="inside"
    assert classify(2,[1])[0]=="unseeded"
    balanced=[("below",i,.5,.5,False,str(i)) for i in (0,1)]
    assert abs(adjustments(.5,.5,balanced,"below")["prob_free"]-.5)<1e-12
    u=adjustments(.5,.5,balanced[:1],"below")
    assert 0<u["prob_asym"]<.5 and abs(u["prob_asym"]+u["asym_b"])<1e-10
    assert adjustments(.5,.5,balanced[1:],"below")["prob_asym"]==.5
    assert adjustments(.5,.5,[],"above")["prob_free"]==.5
    print("PASS synthetic boundaries, no prior, likelihood root and wrong-sign constraint")


def main(out):
    c=pd.concat(calendar(*inputs(out)),ignore_index=True)
    a=pd.concat([forecasts(g) for _,g in c.groupby(KEY,sort=False)],ignore_index=True)
    assert not c.duplicated(KEY+["expiry"]).any()
    assert not a.duplicated(KEY+["expiry","model"]).any()
    save(c,out,"cycles")
    save(a,out,"predictions")
    print("R014 matched",len(c),len(a))
    print(c.query("forecast and scenario=='base' and stage=='L' and horizon==15")[
        ["expiry","direction","same_n","same_events","p0","prob_free","prob_asym","cutoff","high"]].round(4).to_string(index=False))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("out",type=Path)
    ap.add_argument("--small",action="store_true")
    args=ap.parse_args()
    if args.small:
        small()
    else:
        main(args.out)
