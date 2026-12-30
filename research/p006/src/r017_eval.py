"""R017 paired calendar returns and conditional scoring."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from .r002 import save
from .r004_match import risk
from .r016_eval import auc,distribution
from .r017 import KEY,MODELS,DROP,SEP,DEC

SEED=6017
REPS=5000


def weights(block):
    start=np.random.default_rng(SEED).integers(134,size=(REPS,(134+block-1)//block))
    indices=((start[:,:,None]+np.arange(block))%134).reshape(REPS,-1)[:,:134]
    w=np.zeros((REPS,134))
    np.add.at(w,(np.arange(REPS)[:,None],indices),1)
    return w


def score(c,a):
    summaries,intervals=[],[]
    wt={n:weights(n) for n in [3,6,12]}
    calendars={k:g.reset_index(drop=True) for k,g in c.groupby(KEY)}
    for (sc,st),q in a.groupby(KEY,sort=False):
        g=calendars[sc,st]
        assert len(g)==134 and list(q.model.unique())==MODELS
        for tag,omit in [(sc,())]+([("direct_"+k,v) for k,v in DROP.items()] if sc=="base" else []):
            ix=np.flatnonzero(g.forecast&~g.expiry.isin(omit))
            dates=g.expiry.to_numpy()[ix]
            meta=dict(scenario=tag,stage=st,fee_bp=g.fee_bp.iat[0])
            def arr(col):
                return q.pivot(index="model",columns="expiry",values=col).loc[MODELS,dates].to_numpy()
            low=g.under.to_numpy()[ix]
            hi=g.high.to_numpy()[ix]
            paired=g.paired.to_numpy()[ix]
            event=low&paired
            assert event.sum()>0
            p=arr("p_low")
            l=arr("L")
            order=arr("call")
            fill=order&paired
            gain=arr("gain_bp")
            bs=arr("brier")
            bs3=arr("brier3")
            err=arr("err_bp")[:,event]
            tail=arr("tail_err_bp")[:,paired]
            ret=np.tile(g.buy.to_numpy(),(len(MODELS),1))
            ret[:,ix]=np.where(order,g.roll.to_numpy()[ix],ret[:,ix])
            np.testing.assert_allclose((ret[:,ix]-g.buy.to_numpy()[ix])*1e4,gain,atol=1e-8,rtol=0)
            np.testing.assert_allclose(gain,fill*g.y.to_numpy()[ix],atol=1e-8,rtol=0)
            net=gain.sum(1)/134
            date_list=lambda A:["|".join(dates[r]) for r in A]
            row=dict(**meta,model=MODELS,calendar=len(g),n=len(ix),n_low=sum(low),n_inside=sum(~low&~hi),
               n_high=sum(hi),n_loss=sum(event),n_positive_low=(g.y.to_numpy()[ix][event]>0).sum(),
               actual_low_rate=low.mean(),p_low=p.mean(1),mean_p_event=p[:,low].mean(1),
               mean_p_nonevent=p[:,~low].mean(1),mean_q=arr("q")[:,~hi].mean(1),
               brier=bs.mean(1),brier_gain=(bs[1]-bs).mean(1),brier3=bs3.mean(1),
               brier3_gain=(bs3[1]-bs3).mean(1),cond_bs=arr("cond_bs")[:,~hi].mean(1),
               logloss=arr("logloss").mean(1),auc=auc(p,low),
               actual_loss=g.loss_bp.to_numpy()[ix][event].mean(),mean_loss=l[:,event].mean(1),
               mae=np.abs(err).mean(1),rmse=np.sqrt((err**2).mean(1)),bias=err.mean(1),
               mae_gain=(np.abs(err[1])-np.abs(err)).mean(1),
               mean_low_cost=arr("low_cost")[:,paired].mean(1),
               actual_low_cost=g.loss_bp.fillna(0).to_numpy()[ix][paired].mean(),
               tail_mae=np.abs(tail).mean(1),tail_rmse=np.sqrt((tail**2).mean(1)),
               orders=order.sum(1),fills=fill.sum(1),wins=(gain>0).sum(1),selected_low=(fill&low).sum(1),
               selected_high=(fill&hi).sum(1),pos_bp=np.clip(gain,0,None).sum(1),neg_bp=np.clip(gain,None,0).sum(1),
               vs_buy_bp=net,vs_upper_bp=net-net[1],changed=(order!=order[1]).sum(1),
               sep_bp=gain[:,dates==SEP].sum(1)/134,dec_bp=gain[:,dates==DEC].sum(1)/134,
               dates=date_list(fill),added=date_list(order&~order[1]),removed=date_list(~order&order[1]),
               **risk(g.stock.to_numpy(),ret))
            summaries.append(pd.DataFrame(row))
            if tag not in ["base","both","sep","dec","direct_both"]:
                continue
            for block,w in wt.items():
                if block!=6 and tag not in ("base","both"):
                    continue
                for metric,vals,j,den in [
                     ("vs_buy_bp",gain,ix,134),("vs_upper_bp",gain-gain[1],ix,134),
                     ("brier_gain",bs[1]-bs,ix,None),("brier3_gain",bs3[1]-bs3,ix,None),
                     ("mae_gain",np.abs(err[1])-np.abs(err),ix[event],None)]:
                    sim=distribution(w,j,vals,den)
                    lo,up=np.nanquantile(sim,[.025,.975],axis=0)
                    intervals.append(pd.DataFrame(dict(**meta,block=block,model=MODELS,
                        metric=metric,seed=SEED,reps=REPS,estimate=vals.sum(1)/(den or len(j)),
                        lower=lo,upper=up,valid=np.isfinite(sim).sum(0),invalid=np.isnan(sim).sum(0))))
    return pd.concat(summaries,ignore_index=True),pd.concat(intervals,ignore_index=True)


def impact(s):
    frames=[]
    for name in DROP:
        def part(sc,pre):
            return s[s.scenario==sc].set_index(["stage","model"])[
               ["n","n_low","brier","mae","vs_buy_bp","vs_upper_bp","orders","dates"]].add_prefix(pre+"_")
        f=part("base","full").join(part("direct_"+name,"direct")).join(part(name,"refit"))
        f["direct_effect_bp"]=f.full_vs_buy_bp-f.direct_vs_buy_bp
        f["retrain_effect_bp"]=f.refit_vs_buy_bp-f.direct_vs_buy_bp
        frames.append(f.reset_index().assign(excluded=name))
    return pd.concat(frames,ignore_index=True)


def main(out):
    c=pd.read_csv(out/"cycles.csv")
    a=pd.read_csv(out/"predictions.csv")
    s,v=score(c,a)
    save(s,out,"performance")
    save(v,out,"bootstrap")
    save(impact(s),out,"influence")
    save(a[a.expiry.isin([SEP,DEC])&a.scenario.isin(["base","sep","dec"])],out,"events")
    print(s.query("scenario in ('base','both') and model in ('r010','upper','prob','loss','joint','orig_upper')")[
        ["scenario","stage","model","brier","cond_bs","mae","rmse","orders","wins","vs_buy_bp","vs_upper_bp"]].round(5).to_string(index=False))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("out",type=Path)
    main(ap.parse_args().out)
