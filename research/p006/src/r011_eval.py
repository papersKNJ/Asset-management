"""R011. Score each decision in the same calendar as R010."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from .r002 import save
from .r004 import summary
from .r007_eval import auc
from .r011 import MODELS,X


def corr(y,p):
    if len(y)<2 or np.ptp(y)==0 or np.ptp(p)==0:
        return np.nan
    return np.corrcoef(rankdata(y),rankdata(p))[0,1]


def stats(g,k):
    h=g[g.forecast]
    t=h[h.test_loss]
    w=h[h.paired]
    positive=t.loss.gt(0)
    y=h.high.to_numpy(int)
    p=h["p_"+k].to_numpy()
    loss=t["L_"+k]
    err=loss-t.loss
    joint=w["cost_"+k]-w.tail_loss
    return dict(stage=h.stage.iat[0],model=k,n=len(h),hits=int(y.sum()),base_rate=y.mean(),
          mean_p=p.mean(),brier=np.square(p-y).mean(),auc=auc(y.astype(bool),p),calls=(p>.5).sum(),
          tp=sum((p>.5)&(y==1)),n_severe=len(t),n_positive=int(positive.sum()),mean_loss=t.loss.mean(),
          predicted=loss.mean(),mae=err.abs().mean(),rmse=np.sqrt(np.square(err).mean()),
          rho=corr(t.loss,loss),mae_positive=err[positive].abs().mean(),
          n_pairs=len(w),tail_pred=w["cost_"+k].mean(),tail_actual=w.tail_loss.mean(),
          tail_mae=joint.abs().mean(),tail_rmse=np.sqrt(np.square(joint).mean()))


def grouped(g):
    rows=[]
    for f in X:
        for above,h in g[g.forecast].groupby("above_"+f):
            rows.append(dict(stage=g.stage.iat[0],variable=f,above=above,n=len(h),events=h.high.sum(),
                     freq=h.high.mean(),filled_high=h.observed.sum(),mean_loss=h.loss.mean(),
                     paired=h.paired.sum(),mean_tail=h.tail_loss.mean(),sum_y=h.y.sum(),avg_month=h.y.sum()/134))
    return rows


def policy(g,name,call):
    stage=g.stage.iat[0]
    x=g[call&g.paired]
    held=g[g.test_pair&~call]
    r=np.where(call,g.roll,g.buy)
    v=(r-g.buy.to_numpy())*1e4
    np.testing.assert_allclose(v,call*g.y,rtol=0,atol=1e-8)
    return dict(stage=stage,rule=name,orders=call.sum(),fills=len(x),wins=x.y.gt(0).sum(),
          high=x.high.sum(),gained=x.y.clip(lower=0).sum(),lost=-x.y.clip(upper=0).sum(),
          missed=held.y.clip(lower=0).sum(),avoided=-held.y.clip(upper=0).sum(),
          vs_buy_bp=v.mean(),vs_roll_bp=(v-g.y).mean(),vs_r010_bp=(v-g.gain_r010).mean(),
          dates="|".join(x.expiry),**summary(g.stock.to_numpy(),r,g.days.to_numpy()))


def extras(g):
    rows=[]
    h=g[g.forecast]
    for f in X:
        for flag in [False,True]:
            call=g.forecast&g["above_"+f].eq(flag)
            r=policy(g,f+("_above" if flag else "_below"),call)
            r["raw_auc"]=auc(h.high.to_numpy(),h[f].to_numpy())
            r["raw_rho"]=corr(h.loc[h.test_loss,"loss"],h.loc[h.test_loss,f])
            rows.append(r)
    # Unavailable at t. Knowing H and a nonnegative severity cannot make a high crossing attractive.
    safe=g.forecast&~g.high&g.other.gt(0)
    rows.append(policy(g,"known_event",safe))
    rows.append(policy(g,"known_event_signed",safe|(g.test_loss&g.y.gt(0))))
    return rows


def losses(g,k):
    return {"brier":(g["p_"+k]-g.high.astype(int))**2,
            "mae":(g["L_"+k]-g.loss).abs(),
            "tail_mae":(g["cost_"+k]-g.tail_loss).abs()}


def blocks(g):
    rows=[]
    n=len(g)
    N=5000
    st=g.stage.iat[0]
    for block in [3,6,12]:
        starts=np.random.default_rng(6011).integers(n,size=(N,(n+block-1)//block))
        ix=((starts[:,:,None]+np.arange(block))%n).reshape(N,-1)[:,:n]
        w=np.zeros((N,n))
        np.add.at(w,(np.arange(N)[:,None],ix),1.)
        def add(key,base,v,mask):
            t=np.asarray(v)[mask]
            a=w[:,mask]
            count=a.sum(1)
            means=(a[count>0]@t)/count[count>0]
            lo,hi=np.quantile(means,[.025,.975])
            rows.append(dict(stage=st,block=block,metric=key,baseline=base,n=len(t),estimate=t.mean(),
                             lo=lo,hi=hi,valid=len(means),invalid=N-len(means),constant=np.ptp(t)==0))
        ls=losses(g,"full")
        for k in ("r010","level","past","no_skew","no_mom","no_rv"):
            other=losses(g,k)
            for metric,mask in [("brier",g.forecast),("mae",g.test_loss),("tail_mae",g.test_pair)]:
                add(metric,k,other[metric]-ls[metric],mask.to_numpy())
        for k in ("buy","roll","r010","prob","size"):
            add("return_bp",k,g.gain_full-g["gain_"+k],np.ones(n,bool))
        for name in X:
            add("posthoc_below",name,g.y*g["above_"+name].eq(False),np.ones(n,bool))
    return rows


def export_kr(out,c):
    x=c[c.forecast].sort_values(["expiry","stage"]).copy()
    x["stage"]=x.stage.map({"E":"조기","L":"지연"})
    x["status"]=np.select([~x.paired,x.high],["미체결","초과"],default="미초과")
    x["actual"]=x.y.where(x.paired)
    x["side"]=np.where(x.call_full,"롤업","부분 환매")
    x["event"]=np.where(x.high,"초과","미초과")
    x["pair"]=np.where(x.paired,"공통 체결","미체결 유지")
    fields=dict(expiry="만기",signal="신호일",stage="시점",skew="IV 기울기(%p/1%)",mom="5일 모멘텀(%)",
           rv="20일 연율 실현변동성(%)",upper="신호일 추정 상단",p0="기준 초과 확률(%)",p_full="보정 초과 확률(%)",
           l0="기준 조건부 손실(bp)",L_full="보정 조건부 손실(bp)",cost_full="확률가중 상단 손실(bp)",
           ev_full="예상 상대손익(bp)",side="선택",terminal="만기 지수",event="상단 초과 여부",pair="체결 결과",
           loss="실제 초과 손실(bp)",actual="실제 롤업-환매(bp)",gain_full="선택-일률 환매(bp)")
    x[["p0","p_full"]]*=100.
    save(x[list(fields)].rename(columns=fields).round(5),out,"by_expiry")


def main(out):
    c=pd.read_csv(out/"cycles.csv")
    results={k:[] for k in ("scores","groups","policies","posthoc","bootstrap")}
    for _,g in c.groupby("stage"):
        results["scores"].extend(stats(g,k) for k in MODELS)
        results["groups"].extend(grouped(g))
        results["policies"].extend(policy(g,k,g["call_"+k]) for k in
                                    ("buy","roll",*MODELS,"prob","size","oracle"))
        results["posthoc"].extend(extras(g))
        results["bootstrap"].extend(blocks(g))
    for k,rows in results.items():
        tab=pd.DataFrame(rows)
        save(tab,out,k)
        if k=="scores":
            print(tab[["stage","model","brier","auc","mae","rho","tail_mae"]].round(4).to_string(index=False))
        if k in ["policies","posthoc"]:
            print(tab[["stage","rule","fills","wins","vs_buy_bp"]].round(4).to_string(index=False))
    export_kr(out,c)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    main(p.parse_args().out)
