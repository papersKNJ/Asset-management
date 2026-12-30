"""R016 paired scoring, calendar-based uncertainty and decision audit."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from .r002 import save
from .r004_match import risk
from .r016 import KEY,OCT

SEED=6016
REPS=5000


def weights(block):
    start=np.random.default_rng(SEED).integers(134,size=(REPS,(134+block-1)//block))
    indices=((start[:,:,None]+np.arange(block))%134).reshape(REPS,-1)[:,:134]
    w=np.zeros((REPS,134))
    np.add.at(w,(np.arange(REPS)[:,None],indices),1)
    return w


def auc(p,hit):
    return np.mean((p[:,hit,None]>p[:,None,~hit])+.5*(p[:,hit,None]==p[:,None,~hit]),axis=(1,2))


def distribution(w,idx,values,denom=None):
    # Each policy uses the same calendar, even for estimates conditional on a rare signal.
    sub=w[:,idx]
    n=sub.sum(1) if denom is None else np.full(len(w),float(denom))
    ok=n>0
    out=np.full((len(w),len(values)),np.nan)
    out[ok]=(sub[ok]@values.T)/n[ok,None]
    return out


def score(c,a):
    summaries,groups,intervals=[],[],[]
    wt={block:weights(block) for block in (3,6,12)}
    cal={k:g.reset_index(drop=True) for k,g in c.groupby(KEY)}
    for (sc,st,h,spec),q in a.groupby([*KEY,"spec"],sort=False):
        g=cal[sc,st,h]
        models=q.model.unique()
        assert models[0]=="control" and len(g)==134
        for tag in [sc]+(["direct_oct"] if sc=="base" else []):
            ix=np.flatnonzero(g.forecast&((g.expiry!=OCT)|(tag!="direct_oct")))
            dates=g.expiry.to_numpy()[ix]
            def array(col):
                return q.pivot(index="model",columns="expiry",values=col).loc[models,dates].to_numpy()
            p=array("p")
            order=array("call")
            hit=g.high.to_numpy()[ix]
            fill=order&g.paired.to_numpy()[ix]
            gain=order*g.y.to_numpy()[ix]
            bs=(p-hit[None,:].astype(float))**2
            ll=-np.log(np.where(hit,p,1.-p))
            buy=g.buy.to_numpy()
            ret=np.tile(buy,(len(models),1))
            ret[:,ix]=np.where(order,g.roll.to_numpy()[ix],buy[ix])
            np.testing.assert_allclose((ret[:,ix]-buy[ix])*1e4,gain,atol=1e-8,rtol=0)
            np.testing.assert_allclose(gain,fill*g.y.to_numpy()[ix],atol=1e-8,rtol=0)
            net=gain.sum(1)/134
            meta=dict(scenario=tag,stage=st,horizon=h,fee_bp=g.fee_bp.iat[0],spec=spec)
            dl=bs[0]-bs
            changed=order!=order[0]
            base=dict(**meta,model=models,calendar=134,n=len(ix),events=hit.sum(),actual=hit.mean(),
                 mean_p=p.mean(1),brier=bs.mean(1),brier_gain=dl.mean(1),
                 logloss=ll.mean(1),ll_gain=(ll[0]-ll).mean(1),auc=auc(p,hit),
                 orders=order.sum(1),fills=fill.sum(1),wins=(gain>0).sum(1),
                 pos_bp=np.clip(gain,0,None).sum(1),neg_bp=np.clip(gain,None,0).sum(1),
                 vs_buy_bp=net,vs_ctrl_bp=net-net[0],changed=changed.sum(1),
                 switch_dates=["|".join(dates[row]) for row in changed],
                 dates=["|".join(dates[row]) for row in fill],oct_bp=gain[:,dates==OCT].sum(1)/134,
                 **risk(g.stock.to_numpy(),ret))
            summaries.append(pd.DataFrame(base))
            low=g.low.to_numpy()[ix]
            for name,mask in [("below",low),("rest",~low)]:
                assert mask.any()
                diff=(p-p[0])[:,mask]
                groups.append(pd.DataFrame(dict(**meta,model=models,group=name,n=mask.sum(),
                     events=hit[mask].sum(),rate=hit[mask].mean(),mean_p=p[:,mask].mean(1),
                     mean_ctrl=p[0,mask].mean(),lowered=(diff< -1e-10).sum(1),raised=(diff>1e-10).sum(1),
                     delta=diff.mean(1),isolated=array("isolated")[:,mask].mean(1),
                     neg_beta=(array("beta")[:,mask]< -1e-10).sum(1),
                     brier=bs[:,mask].mean(1),brier_gain=dl[:,mask].mean(1),
                     contribution=dl[:,mask].sum(1)/len(ix),orders=order[:,mask].sum(1),
                     fills=fill[:,mask].sum(1),vs_buy_bp=gain[:,mask].sum(1)/134,
                     dates="|".join(dates[mask]),event_dates="|".join(dates[mask&hit]))))
            if spec!="main" or tag not in ("base","oct","direct_oct"):
                continue
            for block,w in wt.items():
                for metric,values,den in [("brier_gain",dl,None),("vs_buy_bp",gain,134),
                                          ("vs_ctrl_bp",gain-gain[0],134)]:
                    sim=distribution(w,ix,values,den)
                    lo,hi=np.nanquantile(sim,[.025,.975],axis=0)
                    intervals.append(pd.DataFrame(dict(**meta,model=models,block=block,seed=SEED,reps=len(w),
                        metric=metric,estimate=values.sum(1)/(den or len(ix)),lower=lo,upper=hi,
                        valid=np.isfinite(sim).sum(0))))
    return tuple(pd.concat(rows,ignore_index=True) for rows in (summaries,groups,intervals))


def main(out):
    c=pd.read_csv(out/"cycles.csv")
    a=pd.read_csv(out/"predictions.csv")
    s,z,v=score(c,a)
    save(s,out,"performance")
    save(z,out,"groups")
    save(v,out,"bootstrap")
    joined=None
    for tag in ["base","direct_oct","oct"]:
        f=s[s.scenario==tag].set_index(["stage","horizon","spec","model"])[
            ["n","brier","brier_gain","fills","vs_buy_bp","vs_ctrl_bp","dates"]].add_prefix(tag+"_")
        joined=f if joined is None else joined.join(f)
    joined["direct_bp"]=joined.base_vs_buy_bp-joined.direct_oct_vs_buy_bp
    joined["refit_bp"]=joined.oct_vs_buy_bp-joined.direct_oct_vs_buy_bp
    save(joined.reset_index(),out,"influence")
    print(s.query("scenario in ('base','oct') and spec=='main' and horizon==15")[
        ["scenario","stage","model","brier","brier_gain","auc","logloss","fills","wins","vs_buy_bp","vs_ctrl_bp"]].round(5).to_string(index=False))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("out",type=Path)
    main(ap.parse_args().out)
