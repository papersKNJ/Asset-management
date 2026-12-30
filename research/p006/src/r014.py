"""P006/R014. Directional shrinkage of conditional severity, with point-in-time training ranges."""
from itertools import product
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from .r001 import sha
from .r002 import save
from .r012 import build
from .r013 import inputs as shared,bounds,AUG,MAY,OMIT,SOURCES

LEVELS=(0,10,25,50,75,100)
GRID=np.array(list(product(LEVELS,repeat=2)))
PRIMARY=((0,50),(0,100))
SHORT=((0,0),*PRIMARY,(10,50),(10,100),(50,50),(100,100),(100,0))
SCENARIOS={"base":(1,()),**{k:(1,v) for k,v in OMIT.items()},
           **{("both_fee" if both else "fee")+str(f):(f,OMIT["both"] if both else ())
              for f,both in product((0,2,5),(False,True))}}
KEY=["scenario","stage","horizon"]
SPEC=["stage","horizon","source","low_pct","high_pct"]


def inputs(out):
    t,o,ref,_,fees=shared(out)
    root=Path("runs/R013")
    hashes={k:h for h,k in (l.split(maxsplit=1) for l in (root/"manifest.sha256").read_text().splitlines())}
    old=[]
    for name in ("cycles","comparison"):
        f=root/(name+".csv")
        assert sha(f)==hashes[f.as_posix()]
        with (out/"inputs.sha256").open("a",encoding="utf8",newline="\n") as handle:
            handle.write(sha(f)+"  "+f.as_posix()+"\n")
        old.append(pd.read_csv(f))
    return t,o,ref,fees,*old


def direction(q):
    x,lo,hi=q.rv_input,q.lo_rv,q.hi_rv
    assert (lo<=hi).all() and np.isfinite(x).all()
    return np.select([x<lo,x>hi],["below","above"],default="inside")


def calendar(t,o,ref,fees,old,scenario):
    fee,skip=SCENARIOS[scenario]
    # Recompute R010 history and the two fitted R012 models for each omitted set and cost.
    for g in build(t,o,ref,fee=fee,omit=skip):
        st,n=g.stage.iat[0],g.horizon.iat[0]
        assert len(g)==134 and g.expiry.is_unique and g.forecast.sum()==16-len(skip)
        g=bounds(g)
        g["scenario"]=scenario
        g["fee_bp"]=fee
        f=fees.query("stage==@st and fee_bp==@fee").sort_values("base").reset_index(drop=True)
        assert f.base.equals(g.base) and (g.paired==(g.ready&f.executed&f.prior_done)).all()
        g["order_date"]=f.order_date
        g["roll"]=f.roll5.where(g.ready,f.H)
        g["buy"]=f.prior.where(g.ready,f.H)
        np.testing.assert_allclose(1e4*(g.roll-g.buy),g.y,atol=1e-8,rtol=0)
        g["direction"]="inactive"
        g.loc[g.forecast,"direction"]=direction(g[g.forecast])
        assert (g.direction.isin(["below","above"])==g.out_rv.eq(1)).all()
        if scenario in ("base","aug","may","both","fee0","fee2","fee5"):
            u=old[(old.scenario==scenario)&(old.stage==st)&(old.horizon==n)]
            assert g.expiry.tolist()==u.expiry.tolist()
            for k in ("l0","upper","p","other","L_linear","L_positive","lo_rv","hi_rv",
                      "test_loss","loss","y","buy","roll"):
                np.testing.assert_allclose(g[k],u[k],atol=1e-8,rtol=0,equal_nan=True)
        yield g


def decide(zone,start,anchor,prob,other,grid=GRID):
    # Only features and predicted quantities up to t are passed here.
    side=np.asarray(zone)[None,:]
    lo,hi=grid[:,0:1]/100,grid[:,1:2]/100
    w=np.where(side=="below",lo,np.where(side=="above",hi,0.))
    loss=(1-w)*start+w*anchor
    ev=other*(1-prob)-prob*loss
    assert np.isfinite(ev).all() and (loss>=0).all()
    return w,loss,ev,ev>0


def predictions(g,src):
    q=g[g.forecast]
    start=q["L_"+src].to_numpy()
    diff=q.l0.to_numpy()-start
    boundary=np.divide(q.break_even_loss.to_numpy()-start,diff,out=np.full(len(q),np.nan),where=diff!=0)
    W,L,EV,C=decide(q.direction,start,q.l0.to_numpy(),q.p.to_numpy(),q.other.to_numpy())
    np.testing.assert_array_equal(C[0],q["call_"+src])
    ix=np.tile(np.arange(len(q)),len(GRID))
    keep=[*KEY,"base","expiry","signal","order_date","fee_bp","direction","n_severe","lo_rv","rv_input","hi_rv",
          "p","other","l0","break_even_loss","paired","high","loss","y","upper","terminal"]
    a=q[keep].iloc[ix].reset_index(drop=True)
    a["source"]=src
    a["low_pct"],a["high_pct"]=np.repeat(GRID,len(q),axis=0).T
    a["start"]=start[ix]
    a["cross_pct"]=boundary[ix]*100
    a["weight"]=W.ravel()
    a["estimate"]=L.ravel()
    a["ev"]=EV.ravel()
    a["call"]=C.ravel()
    a["filled"]=a.call&a.paired
    a["gain_bp"]=a.y*a.call
    a["mae_component"]=abs(a.estimate-a.loss)
    return a


def small():
    x=pd.DataFrame({"rv_input":[9.,10.,20.,21.],"lo_rv":10.,"hi_rv":20.})
    z=direction(x)
    assert list(z)==["below","inside","inside","above"]
    w,l,e,a=decide(z,np.full(4,20.),np.full(4,100.),np.full(4,.25),np.full(4,20.),
                   np.array([[0,50],[10,100],[100,0]]))
    np.testing.assert_allclose(l,[[20,20,20,60],[28,20,20,100],[100,20,20,20]])
    np.testing.assert_array_equal(a,[[1,1,1,0],[1,1,1,0],[0,1,1,1]])
    assert e[0,-1]==0
    print("PASS synthetic 4 signals: both edges inside, asymmetric weights, break-even 60 buys back.")


def main(out):
    t,o,ref,f,old,_=inputs(out)
    cycles=[]
    preds=[]
    for tag in SCENARIOS:
        for g in calendar(t,o,ref,f,old,tag):
            cycles.append(g)
            for src in SOURCES:
                preds.append(predictions(g,src))
    c=pd.concat(cycles,ignore_index=True)
    a=pd.concat(preds,ignore_index=True)
    assert not c.duplicated([*KEY,"base"]).any()
    assert not a.duplicated(["scenario",*SPEC,"base"]).any()
    save(c,out,"cycles")
    save(a,out,"predictions")
    print("R013 ledgers matched. Calendar and decisions",len(c),len(a))
    print(a.query("scenario in ('base','both') and horizon==15 and stage=='L' and source=='linear' and low_pct==0 and high_pct==50")[
        ["scenario","expiry","direction","start","estimate","break_even_loss","ev","call","gain_bp"]].round(4).to_string(index=False))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("out",type=Path)
    ap.add_argument("--small",action="store_true")
    args=ap.parse_args()
    if args.small:
        small()
    else:
        main(args.out)
