"""Conditional loss diagnostics and full-calendar paired policy differences for R014."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from .r002 import save
from .r004_match import risk
from .r014 import KEY,SPEC,GRID,AUG,MAY,OMIT,SHORT

N=5000
SEED=6014


def weights(block):
    rng=np.random.default_rng(SEED)
    starts=rng.integers(134,size=(N,(134+block-1)//block))
    idx=((starts[:,:,None]+np.arange(block))%134).reshape(N,-1)[:,:134]
    w=np.zeros((N,134))
    np.add.at(w,(np.arange(N)[:,None],idx),1)
    return w


def bootstrap(gain,ids,block,w):
    draws=w@gain[ids].T/134
    target=gain[ids].mean(axis=1)
    # First row is the unadjusted comparator.
    for name,arr,center in (("vs_buy",draws,target),
                            ("vs_original",draws-draws[:,:1],target-target[0])):
        lo,hi=np.quantile(arr,[.025,.975],axis=0)
        yield pd.DataFrame(dict(block=block,reps=N,seed=SEED,metric=name,estimate=center,low=lo,high=hi,
                                valid=np.isfinite(arr).sum(axis=0),zero_share=(arr==0.).mean(axis=0),
                                low_pct=GRID[ids,0],high_pct=GRID[ids,1]))


def evaluate(c,a):
    summary,parts,intervals=[],[],[]
    w={k:weights(k) for k in (3,6,12)}
    ids=np.array([list(map(tuple,GRID)).index(z) for z in SHORT])
    ledger={k:g.reset_index(drop=True) for k,g in c.groupby(KEY)}
    for (sc,st,h,src),q in a.groupby(KEY+["source"],sort=False):
        g=ledger[sc,st,h]
        assert len(g)==134 and g.expiry.is_unique
        dates=g.expiry.to_numpy()
        ind=np.flatnonzero(g.forecast)
        assert np.array_equal(q.expiry,np.tile(dates[ind],len(GRID)))
        assert np.array_equal(q[["low_pct","high_pct"]].to_numpy(),np.repeat(GRID,len(ind),axis=0))
        def expand(field,fill):
            data=np.full((len(GRID),134),fill)
            data[:,ind]=q[field].to_numpy().reshape(len(GRID),-1)
            return data
        called=expand("call",False)
        values=expand("estimate",np.nan)
        ev=expand("ev",np.nan)
        assert np.array_equal(called[0],g["call_"+src])
        tags=[(sc,())]+([("direct_"+k,v) for k,v in OMIT.items()] if sc=="base" else [])
        for tag,omit in tags:
            active=~np.isin(dates,omit)
            f=active & g.forecast.to_numpy()
            chosen=called & active
            filled=chosen & g.paired.to_numpy()
            gain=chosen*g.y.to_numpy()
            buy=g.buy.to_numpy()
            returns=np.where(chosen,g.roll.to_numpy(),buy)
            np.testing.assert_allclose((returns-buy)*1e4,gain,atol=1e-8,rtol=0)
            np.testing.assert_allclose(gain.sum(1),(g.y.to_numpy()*filled).sum(1),atol=1e-8,rtol=0)
            net=gain.mean(1)
            valid=active & g.test_loss.to_numpy()
            loss_err=values[:,valid]-g.loss.to_numpy()[valid]
            mae=abs(loss_err).mean(1)
            best=gain.max(1).clip(min=0)
            state=dict(scenario=tag,stage=st,horizon=h,source=src,fee_bp=g.fee_bp.iat[0])
            args=dict(**state,low_pct=GRID[:,0],high_pct=GRID[:,1])
            res=dict(**args,calendar=len(g),eligible=f.sum(),orders=chosen.sum(1),fills=filled.sum(1),
                wins=(gain>0).sum(1),pos_bp=np.clip(gain,0,None).sum(1),neg_bp=np.clip(gain,None,0).sum(1),
                mean_bp=net,vs_original_bp=net-net[0],vs_symmetric_replace_bp=net-net[-1],
                decisions_changed=(chosen!=chosen[0]).sum(1),changed_fills=(filled!=filled[0]).sum(1),
                top_bp=best/134,no_top_bp=net-best/134,
                top_date=np.where(best>0,dates[gain.argmax(1)],""),
                dates=["|".join(dates[row]) for row in filled],scored=valid.sum(),mae=mae,
                mae_gain=mae[0]-mae,rmse=np.sqrt((loss_err**2).mean(1)),
                **risk(g.stock.to_numpy(),returns))
            for d,name in ((AUG,"aug"),(MAY,"may")):
                i=np.flatnonzero(dates==d)[0]
                res[name+"_eligible"]=f[i]
                res[name+"_call"]=chosen[:,i]
                res[name+"_fill"]=filled[:,i]
                res[name+"_bp"]=gain[:,i]/134
            res["both_targets"]=(st=="L")&res["aug_fill"]&res["may_eligible"]&~res["may_call"]
            summary.append(pd.DataFrame(res))
            if tag in ("base","both","direct_both","aug","may"):
                for zone in ("below","inside","above"):
                    z=f & (g.direction.to_numpy()==zone)
                    test=z & valid
                    err=values[:,test]-g.loss.to_numpy()[test]
                    parts.append(pd.DataFrame(dict(**args,direction=zone,n=z.sum(),
                           paired=g.paired[z].sum(),breaches=g.high[z].sum(),scored=test.sum(),
                           orders=chosen[:,z].sum(1),fills=filled[:,z].sum(1),
                           mean_bp=gain[:,z].sum(1)/134,vs_original_bp=(gain[:,z]-gain[0,z]).sum(1)/134,
                           mae=abs(err).mean(1) if test.any() else np.nan,
                           mean_ev=ev[:,z].mean(1) if z.any() else np.nan)))
            if tag in ("base","both","direct_both"):
                for k in w:
                    for v in bootstrap(gain,ids,k,w[k]):
                        intervals.append(v.assign(**state))
    return pd.concat(summary,ignore_index=True),pd.concat(parts,ignore_index=True),pd.concat(intervals,ignore_index=True)


def attribution(s):
    metrics=["mean_bp","vs_original_bp","fills","dates","mae","no_top_bp"]
    def which(tag,prefix):
        q=s[s.scenario==tag].set_index(SPEC)
        return q[metrics].add_prefix(prefix+"_")
    full=which("base","full")
    rows=[]
    for name in OMIT:
        d=full.join(which("direct_"+name,"direct")).join(which(name,"refit")).reset_index()
        d["removed"]=name
        d["calendar"]=134
        d["event_bp"]=d.full_mean_bp-d.direct_mean_bp
        d["training_bp"]=d.refit_mean_bp-d.direct_mean_bp
        rows.append(d)
    return pd.concat(rows,ignore_index=True)


def benchmark(s):
    old=pd.read_csv("runs/R013/comparison.csv")
    for lo,hi,rule in ((0,0,"original"),(100,100,"rv_only")):
        k=["scenario","stage","horizon","source"]
        check=old[old.rule==rule]
        d=check.merge(s[(s.low_pct==lo)&(s.high_pct==hi)],on=k,validate="1:1")
        assert len(d)==len(check)==160
        for col in ("eligible","orders","fills","wins","mean_bp","mae","rmse","up","down","es95"):
            np.testing.assert_allclose(d[col+"_x"],d[col+"_y"],atol=1e-8,rtol=0)
    print("R013 unadjusted & RV-only replacement: 320 rows matched.")


def main(out):
    c=pd.read_csv(out/"cycles.csv")
    a=pd.read_csv(out/"predictions.csv")
    s,z,b=evaluate(c,a)
    benchmark(s)
    save(s,out,"performance")
    save(z,out,"by_direction")
    save(b,out,"bootstrap")
    save(attribution(s),out,"influence")
    save(a[(a.expiry.isin([AUG,MAY]))&(a.scenario=="base")],out,"events")
    print(s.query("scenario in ('base','both') and source=='linear' and stage=='L' and horizon==15 and low_pct in (0,10) and high_pct in (0,25,50,100)")[
         ["scenario","low_pct","high_pct","fills","mean_bp","vs_original_bp","mae","no_top_bp","both_targets"]].round(5).to_string(index=False))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("out",type=Path)
    main(ap.parse_args().out)
