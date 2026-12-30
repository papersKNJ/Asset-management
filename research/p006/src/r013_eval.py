"""R013 loss scoring, strategy returns, case deletion, and fixed-forecast inference."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from .r002 import save
from .r004_match import risk
from .r013 import KEY,OMIT,RULES,AUG,MAY

GROUP=["stage","horizon","source","rule"]
SEED=6013
N=5000


def blocks(block,n=134):
    start=np.random.default_rng(SEED).integers(n,size=(N,(n+block-1)//block))
    z=((start[:,:,None]+np.arange(block))%n).reshape(N,-1)[:,:n]
    w=np.zeros((N,n))
    np.add.at(w,(np.arange(N)[:,None],z),1.)
    return w


def paths(c,a):
    calendar={k:g.reset_index(drop=True) for k,g in c.groupby(KEY)}
    for key,q in a.groupby(KEY+["source","rule"],sort=False):
        scenario,st,h,src,rule=key
        g=calendar[(scenario,st,h)]
        ids=g.index[g.forecast].to_numpy()
        assert list(q.expiry)==g.expiry.iloc[ids].tolist()
        flags=np.zeros(134,bool)
        flags[ids]=q.call.to_numpy()
        full=np.zeros(134)
        full[ids]=q.gain_bp.to_numpy()
        old=g["gain_"+src].to_numpy()
        assert np.allclose(g.y.to_numpy()*flags,full,atol=1e-8,rtol=0)
        fee=g.fee_bp.iat[0]
        for tag,omit in [(scenario,())]+([("direct_"+k,v) for k,v in OMIT.items()] if scenario=="base" else []):
            available=~g.expiry.isin(omit).to_numpy()
            sub=q[available[ids]]
            fill=flags&available&g.paired.to_numpy()
            chosen=flags&available
            gain=full*available
            buy=g.buy.to_numpy()
            realized=np.where(chosen,g.roll.to_numpy(),buy)
            np.testing.assert_allclose((realized-buy)*1e4,gain,atol=1e-8,rtol=0)
            assert abs(gain.sum()-g.y.to_numpy()[fill].sum())<1e-8
            err=(sub.L-sub.loss).dropna()
            pred=(sub.start-sub.loss).dropna()
            assert len(err)==sub.test_loss.sum()
            base=old*available
            yield dict(scenario=tag,stage=st,horizon=h,source=src,rule=rule,fee_bp=fee,
                calendar=len(g),eligible=len(sub),outside=sub.out_n.gt(0).sum(),
                outside_rv=sub.out_rv.sum(),outside_scored=(sub.out_n.gt(0)&sub.test_loss).sum(),
                replaced=sub.weight.eq(1).sum(),zeros=sub.L.eq(0).sum(),
                breaches=sub.high.sum(),scored=len(err),mean_loss=sub.loss.mean(),
                bias=err.mean(),mae=err.abs().mean(),rmse=np.sqrt((err**2).mean()),
                mae_gain=pred.abs().mean()-err.abs().mean(),rmse_gain=np.sqrt((pred**2).mean())-np.sqrt((err**2).mean()),
                mae_vs_anchor=(sub.l0-sub.loss).abs().mean()-err.abs().mean(),
                tail_mae=sub.tail_ae.mean(),orders=chosen.sum(),fills=fill.sum(),wins=(gain>0).sum(),
                win_sum=gain[gain>0].sum(),loss_sum=-gain[gain<0].sum(),mean_bp=gain.mean(),
                mean_vs_start=(gain-base).mean(),dates="|".join(g.expiry[fill]),
                **risk(g.stock.to_numpy(),realized))


def effects(s):
    result=[]
    f=s.set_index(["scenario",*GROUP])
    for st,h,src,rule in s.loc[s.scenario=="base",GROUP].itertuples(index=False,name=None):
        key=(st,h,src,rule)
        b=f.loc[("base",*key)]
        for k in OMIT:
            d=f.loc[("direct_"+k,*key)]
            r=f.loc[(k,*key)]
            ans=dict(zip(GROUP,key),removed=k,calendar=134,scored=b.scored,direct_scored=d.scored,
                  refit_scored=r.scored,base_mae=b.mae,direct_mae=d.mae,refit_mae=r.mae,
                  refit_mae_gain=r.mae_gain,base_bp=b.mean_bp,contribution_bp=b.mean_bp-d.mean_bp,
                  direct_bp=d.mean_bp,training_bp=r.mean_bp-d.mean_bp,refit_bp=r.mean_bp,
                  base_fills=b.fills,direct_fills=d.fills,refit_fills=r.fills,refit_dates=r.dates)
            result.append(ans)
    return pd.DataFrame(result)


def intervals(c,a):
    # One common resample for all comparators. For loss errors only the scored dates enter.
    weights={n:blocks(n) for n in (3,6,12)}
    rows=[]
    calendar=list(c.expiry.unique())
    assert len(calendar)==134
    for key,q in a[a.scenario.isin(["base",*OMIT])].groupby(KEY+["source"],sort=False):
        scenario,st,h,src=key
        label=dict(scenario=scenario,stage=st,horizon=h,source=src)
        wide=lambda field:q.pivot(index="expiry",columns="rule",values=field).reindex(index=calendar,columns=RULES)
        g=wide("gain_bp").fillna(0).to_numpy()
        e=wide("ae")
        ok=e.notna().all(axis=1).to_numpy()
        assert e.isna().all(axis=1).sum()+ok.sum()==134
        err=e.fillna(0).to_numpy()
        for n,w in weights.items():
            if scenario!="base" and n!=6:
                continue
            den=w[:,ok].sum(1)
            ge=w@g/134
            me=(w[den>0]@err)/den[den>0,None]
            for metric,bb,value in [
                ("mae",me,err.sum(0)/ok.sum()),
                ("mae_gain",me[:,0:1]-me,(err[:,0:1]-err).sum(0)/ok.sum()),
                ("mean_bp",ge,g.mean(0)),
                ("mean_vs_start",ge-ge[:,0:1],(g-g[:,0:1]).mean(0))]:
                lo,hi=np.quantile(bb,[.025,.975],axis=0)
                for j,rule in enumerate(RULES):
                    rows.append(dict(**label,rule=rule,block=n,metric=metric,estimate=value[j],
                                low=lo[j],high=hi[j],valid=len(bb),reps=N,seed=SEED))
    return pd.DataFrame(rows)


def local(c,a):
    f=c[(c.scenario=="base")&c.forecast].copy()
    f["outside"]=f.apply(lambda t:"·".join(k for k,j in zip(["IV 스큐","모멘텀","RV"],["skew","mom","rv"]) if t["out_"+j]) or "범위 안",axis=1)
    b=a[(a.scenario=="base")&(a.rule.isin(["original","mix50","outside","anchor"]))]
    z=b.merge(f[["stage","horizon","expiry","order_date","outside","upper","terminal","rv_input","lo_rv","hi_rv","n_severe"]],
              on=["stage","horizon","expiry"],validate="m:1")
    return pd.DataFrame({"만기":z.expiry,"신호일":z.signal,"주문일":z.order_date,"시점":z.stage.map({"E":"조기","L":"지연"}),
         "기간(거래일)":z.horizon,"출발식":z.source.map({"positive":"양수","linear":"선형"}),
         "규칙":z.rule.map({"original":"원식","mix50":"50% 축소","outside":"범위 밖 대체","anchor":"기준값 100%"}),
         "손실 학습 수":z.n_severe,"범위 이탈":z.outside,"연율 RV(%)":z.rv_input,"학습 RV 최소(%)":z.lo_rv,
         "학습 RV 최대(%)":z.hi_rv,"예상 상단":z.upper,"초과 확률(%)":z.p*100,"기준 손실(bp)":z.l0,
         "적용 손실(bp)":z.L,"손익분기 손실(bp)":z.threshold,"예상 차이(bp)":z.ev,
         "선택":np.where(z.call,"롤업","부분 환매"),"공통 체결":np.where(z.paired,"체결","미체결"),
         "만기 지수":z.terminal,"상단 초과":np.where(z.high,"초과","미초과"),"실제 초과 손실(bp)":z.loss,
         "절대오차(bp)":z.ae,"롤업-환매(bp)":z.y,"선택-환매(bp)":z.gain_bp}).round(6)


def main(out):
    c=pd.read_csv(out/"cycles.csv")
    a=pd.read_csv(out/"predictions.csv")
    s=pd.DataFrame(paths(c,a))
    save(s,out,"comparison")
    save(effects(s),out,"influence")
    save(intervals(c,a),out,"bootstrap")
    save(local(c,a),out,"by_expiry")
    event=a[a.scenario.eq("base")&a.expiry.isin((AUG,MAY))]
    cols=["expiry","stage","horizon"]
    save(event.merge(c[c.scenario=="base"][cols+["out_skew","out_mom","rv_input","lo_rv","hi_rv","n_severe"]],
                     on=cols,validate="m:1"),out,"events")
    print(s.query("scenario=='base' and horizon==10 and source=='linear'")[["stage","rule","mae","rmse","mae_gain",
          "tail_mae","orders","fills","mean_bp","mean_vs_start"]].round(3).to_string(index=False))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("out",type=Path)
    main(ap.parse_args().out)
