"""R015: score calibrated probabilities and decisions on the original 134-expiry calendar."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from .r002 import save
from .r004_match import risk
from .r015 import ALL,COMPACT,GROUP,KEY,ZONE,AUG,MAY,OCT,OMIT,FIXED

SEED=6015
REPS=5000
DROP={**OMIT,"oct":(OCT,),"triple":(AUG,MAY,OCT)}
REPORT=("base","direct_both","both","triple")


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


def bootstrap(g,ids,probs,bs,gains,wt,tag):
    keys=[ALL.index(m) for m in COMPACT]
    hit=g.high.to_numpy()[ids].astype(float)
    zone=g.direction.to_numpy()[ids]
    for size,w in wt.items():
        if size!=6 and tag not in ("base","both"):
            continue
        def pack(metric,arr,estimate,models):
            lo,hi=np.nanquantile(arr,[.025,.975],axis=0)
            return pd.DataFrame(dict(model=models,block=size,seed=SEED,reps=len(w),
                metric=metric,estimate=estimate,low=lo,high=hi,valid=np.isfinite(arr).sum(0),
                invalid=np.isnan(arr).sum(0)))
        values=gains[keys]
        yield pack("vs_buy_bp",distribution(w,ids,values,134),values.sum(1)/134,COMPACT)
        for j,label in [(0,"r010"),(1,"pooled")]:
            dif=bs[j]-bs[keys]
            yield pack("brier_gain_"+label,distribution(w,ids,dif),dif.mean(1),COMPACT)
        rates=[]
        avgs=[]
        for z in ("below","above"):
            keep=zone==z
            stats=np.vstack([hit,hit-probs[0]])[:,keep]
            rates.append(distribution(w,ids[keep],stats))
            avgs.append(stats.mean(1))
        yield pack("above_minus_below",rates[1]-rates[0],avgs[1]-avgs[0],["observed","residual_r010"])


def evaluate(c,a):
    summary,groups,intervals=[],[],[]
    w={n:weights(n) for n in (3,6,12)}
    calendars={k:g.reset_index(drop=True) for k,g in c.groupby(KEY)}
    for (sc,st,h),q in a.groupby(KEY,sort=False):
        g=calendars[sc,st,h]
        use=np.flatnonzero(g.forecast)
        dates=g.expiry.to_numpy()
        assert len(g)==134 and np.array_equal(q.expiry,np.tile(dates[use],len(ALL)))
        assert np.array_equal(q.model,np.repeat(ALL,len(use)))
        P=q.p.to_numpy().reshape(len(ALL),-1)
        CALL=q.call.to_numpy().reshape(len(ALL),-1)
        tags=[(sc,())]+([("direct_"+k,v) for k,v in DROP.items()] if sc=="base" else [])
        for tag,omit in tags:
            active=~np.isin(dates[use],omit)
            ix=use[active]
            meta=dict(scenario=tag,stage=st,horizon=h,fee_bp=g.fee_bp.iat[0])
            p=P[:,active]
            hit=g.high.to_numpy()[ix]
            labels=g.direction.to_numpy()[ix]
            c0=CALL[:,active]
            fill=c0&g.paired.to_numpy()[ix]
            gain=c0*g.y.to_numpy()[ix]
            bs=(p-hit[None,:].astype(float))**2
            ll=-np.log(np.where(hit,p,1.-p))
            buy=g.buy.to_numpy()
            ret=np.tile(buy,(len(ALL),1))
            ret[:,ix]=np.where(c0,g.roll.to_numpy()[ix],buy[ix])
            np.testing.assert_allclose((ret[:,ix]-buy[ix])*1e4,gain,atol=1e-8,rtol=0)
            np.testing.assert_allclose(gain.sum(1),(fill*g.y.to_numpy()[ix]).sum(1),atol=1e-8,rtol=0)
            net=gain.sum(1)/134
            best=gain.max(1).clip(min=0)
            base=dict(**meta,model=ALL,calendar=134,n=len(ix),events=hit.sum(),actual=hit.mean(),
                      mean_p=p.mean(1),brier=bs.mean(1),gain_r010=(bs[0]-bs).mean(1),
                      gain_pooled=(bs[1]-bs).mean(1),logloss=ll.mean(1),auc=auc(p,hit),
                      orders=c0.sum(1),fills=fill.sum(1),wins=(gain>0).sum(1),
                      pos_bp=np.clip(gain,0,None).sum(1),neg_bp=np.clip(gain,None,0).sum(1),
                      vs_buy_bp=net,vs_r010_bp=net-net[0],top_bp=best/134,no_top_bp=net-best/134,
                      top_date=np.where(best>0,dates[ix][gain.argmax(1)],""),
                      dates=["|".join(dates[ix][row]) for row in fill],
                      odds_below=[FIXED.get(m,(np.nan,np.nan))[0] for m in ALL],
                      odds_above=[FIXED.get(m,(np.nan,np.nan))[1] for m in ALL],
                      **risk(g.stock.to_numpy(),ret))
            for name,d in (("aug",AUG),("may",MAY),("oct",OCT)):
                base[name+"_bp"]=gain[:,dates[ix]==d].sum(1)/134
            summary.append(pd.DataFrame(base))
            if tag in REPORT or tag in ("aug","may","oct"):
                for z in ZONE:
                    mask=labels==z
                    assert mask.any()
                    jj=ix[mask]
                    hz=hit[mask]
                    probs=p[:,mask]
                    groups.append(pd.DataFrame(dict(**meta,model=ALL,direction=z,n=mask.sum(),events=hz.sum(),
                         rate=hz.mean(),mean_p=probs.mean(1),mean_p0=probs[0].mean(),residual=hz.mean()-probs[0].mean(),
                         lowered=(probs<probs[0]-1e-10).sum(1),raised=(probs>probs[0]+1e-10).sum(1),
                         brier=bs[:,mask].mean(1),gain_r010=(bs[0,mask]-bs[:,mask]).mean(1),
                         brier_contribution=(bs[0,mask]-bs[:,mask]).sum(1)/len(ix),
                         orders=c0[:,mask].sum(1),fills=fill[:,mask].sum(1),vs_buy_bp=gain[:,mask].sum(1)/134,
                         dates="|".join(dates[jj]),event_dates="|".join(dates[jj][hz]))))
            if tag in REPORT:
                for table in bootstrap(g,ix,p,bs,gain,w,tag):
                    intervals.append(table.assign(**meta))
    return tuple(pd.concat(frames,ignore_index=True) for frames in (summary,groups,intervals))


def impact(s):
    out=[]
    for drop in DROP:
        def part(name,pre):
            q=s[s.scenario==name].set_index(GROUP)
            return q[["n","brier","gain_r010","fills","vs_buy_bp","dates"]].add_prefix(pre+"_")
        r=part("base","full").join(part("direct_"+drop,"direct")).join(part(drop,"refit"))
        r["calendar"]=134
        r["removed"]=drop
        r["direct_bp"]=r.full_vs_buy_bp-r.direct_vs_buy_bp
        r["retrain_bp"]=r.refit_vs_buy_bp-r.direct_vs_buy_bp
        out.append(r.reset_index())
    return pd.concat(out,ignore_index=True)


def main(out):
    c=pd.read_csv(out/"cycles.csv")
    a=pd.read_csv(out/"predictions.csv")
    s,z,v=evaluate(c,a)
    save(s,out,"performance")
    save(z,out,"direction")
    save(v,out,"bootstrap")
    save(impact(s),out,"influence")
    save(a[(a.scenario=="base")&a.expiry.isin([AUG,MAY,OCT])],out,"events")
    print(s.query("scenario in ('base','both') and horizon==15 and model in ('r010','pooled','free','asym','strong')")[
       ["scenario","stage","model","brier","gain_r010","auc","logloss","fills","wins","vs_buy_bp","no_top_bp"]].round(5).to_string(index=False))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("out",type=Path)
    main(ap.parse_args().out)
