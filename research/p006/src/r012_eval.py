"""R012. Full-calendar contribution, overlaps, conditional prediction scores and fixed-path blocks."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from .r002 import save
from .r004 import summary
from .r012 import AUG,MAIN,RULES

KEY=["stage","horizon"]
SEED=6012
N=5000


def weights(n,block):
    start=np.random.default_rng(SEED).integers(n,size=(N,(n+block-1)//block))
    idx=((start[:,:,None]+np.arange(block))%n).reshape(N,-1)[:,:n]
    w=np.zeros((N,n))
    np.add.at(w,(np.arange(N)[:,None],idx),1)
    return w


def policy(g,method,scope):
    active=g.expiry.ne(AUG) if scope=="direct" else pd.Series(True,index=g.index)
    f=g.forecast&active
    call=g["call_"+method]&active
    switched=call&g.paired
    v=g.loc[switched,"y"]
    delta=g["gain_"+method]*active
    r=np.where(call,g.roll,g.buy)
    np.testing.assert_allclose((r-g.buy)*1e4,delta,rtol=0,atol=1e-8)
    assert len(g)==134 and abs(v.sum()/134-delta.mean())<1e-9
    return dict(scope=scope,stage=g.stage.iat[0],horizon=g.horizon.iat[0],method=method,
            eligible=f.sum(),orders=call.sum(),fills=switched.sum(),wins=v.gt(0).sum(),hi=(switched&g.high).sum(),
            gains_bp=v.clip(lower=0).sum(),losses_bp=-v.clip(upper=0).sum(),mean_fill_bp=v.mean(),
            vs_buy_bp=delta.mean(),vs_roll_bp=(delta-g.y*active*(~g.omitted)).mean(),
            dates="|".join(g.expiry[switched]),**summary(g.stock.to_numpy(),r,g.days.to_numpy()))


def score(g,method,scope):
    a=g[g.forecast]
    b=g[g.test_loss]
    paired=g[g.test_pair]
    L="L_"+method
    err=b[L]-b.loss
    return dict(stage=g.stage.iat[0],horizon=g.horizon.iat[0],method=method,scope=scope,
                n=len(a),n_event=a.high.sum(),n_pair=len(paired),n_loss=len(b),
                p=a.p.mean(),brier=((a.p-a.high.astype(int))**2).mean(),minimum=a[L].min(),
                negative_raw=a.raw.lt(0).sum(),zeros=a[L].eq(0).sum(),
                mean_prediction=b[L].mean(),mean_loss=b.loss.mean(),bias=err.mean(),
                mae=err.abs().mean(),rmse=np.sqrt(np.square(err).mean()),
                tail_mae=(paired.p*paired[L]-paired.tail_loss).abs().mean(),
                mean_ev=a["ev_"+method].mean(),max_ev=a["ev_"+method].max())


def overlap(g,t,method,scope):
    assert g.base.equals(t.base)
    sel=g["call_"+method]&g.paired
    ref=t["call_"+method]&t.paired
    union=(sel|ref).sum()
    both=(sel&ref).sum()
    diff=g["gain_"+method]-t["gain_"+method]
    return dict(scope=scope,stage=g.stage.iat[0],horizon=g.horizon.iat[0],method=method,
                fills=sel.sum(),fills10=ref.sum(),both=both,union=union,jaccard=both/union if union else np.nan,
                only_here="|".join(g.expiry[sel&~ref]),only10="|".join(g.expiry[ref&~sel]),
                vs10_bp=diff.mean(),differing_months=(sel^ref).sum())


def august(g,refit,m):
    i=g[g.expiry==AUG].iloc[0]
    full=g["gain_"+m].mean()
    contribution=i["gain_"+m]/134
    direct=full-contribution
    after=refit["gain_"+m].mean()
    return dict(stage=i.stage,horizon=i.horizon,method=m,raw=i.raw,baseline=i.l0,p=i.p,
              severity=i["L_"+m],ev=i["ev_"+m],limit=i.break_even_loss,
              limit_fraction=i.break_even_loss/i.l0,call=i["call_"+m],y=i.y,full_bp=full,
              contribution_bp=contribution,share_pct=100*contribution/full if full>0 and contribution>0 else np.nan,
              direct_bp=direct,refit_bp=after,retraining_bp=after-direct)


def diagnostic(c):
    rows=[]
    aug=[]
    for (st,n),g in c.groupby(KEY):
        i=g[g.expiry==AUG].iloc[0]
        train=g[g.observed&(g.expiry<i.signal)]
        assert len(train)==4
        for col,key in (("skew","skew"),("mom","mom"),("rv_input","rv")):
            x=train[col]
            z=(i[col]-x.mean())/x.std(ddof=0)
            aug.append(dict(stage=st,horizon=n,signal=i.signal,variable=key,x=i[col],
                     train_n=len(x),train_min=x.min(),train_max=x.max(),mean=x.mean(),sd=x.std(ddof=0),
                     z=z,z_clipped=np.clip(z,-3,3),linear_term=i["linear_"+key],log_term=i["log_"+key]))
    for st,g in c[c.expiry.eq("2026-05-14")].groupby("stage"):
        b=g.set_index("horizon")
        for ip in [10,15]:
            for il in [10,15]:
                for m in MAIN:
                    p=b.at[ip,"p"]
                    l=b.at[il,"L_"+m]
                    other=b.at[ip,"other"]
                    ev=(1-p)*other-p*l
                    rows.append(dict(stage=st,method=m,expiry=b.expiry.iat[0],p_days=ip,L_days=il,
                                p=p,L=l,other=other,ev=ev,call=ev>0,paired=b.paired.iat[0],
                                gain_bp=b.y.iat[0]*(ev>0)/134))
    return pd.DataFrame(aug),pd.DataFrame(rows)


def boot(c,r):
    rows=[]
    for block in (3,6,12):
        w=weights(134,block)
        for (st,n),g in c.groupby(KEY):
            t=c[(c.stage==st)&(c.horizon==10)]
            h=r[(r.stage==st)&(r.horizon==n)]
            assert g.base.tolist()==t.base.tolist()==h.base.tolist()
            def add(metric,m,v,mask=None):
                if mask is None:
                    mask=np.ones(134,bool)
                v=np.asarray(v)[mask]
                z=w[:,mask]
                den=z.sum(1)
                ok=den>0
                x=(z[ok]@v)/den[ok]
                lo,hi=np.quantile(x,[.025,.975])
                rows.append(dict(stage=st,horizon=n,block=block,method=m,metric=metric,n=len(v),
                         estimate=v.mean(),lo=lo,hi=hi,constant=np.ptp(v)==0,
                         valid=len(x),invalid=N-len(x),zero_draws=(x==0).sum()))
            for m in MAIN:
                k="gain_"+m
                add("vs_buy",m,g[k])
                add("vs10",m,g[k].to_numpy()-t[k].to_numpy())
                add("direct",m,g[k]*g.expiry.ne(AUG))
                add("refit",m,h[k])
            add("positive_minus_linear","positive",g.gain_positive-g.gain_linear)
            add("mae_reduction","positive",(g.loss-g.L_linear).abs()-(g.loss-g.L_positive).abs(),
                g.test_loss.to_numpy())
    return pd.DataFrame(rows)


def export(out,c,r):
    f=c[c.forecast].copy()
    f=f.sort_values(["expiry","stage","horizon"])
    a=r.set_index(["stage","horizon","expiry"])
    for m in MAIN:
        f["after_"+m]=[("제외" if v.expiry==AUG else "롤업" if
             a.at[(v.stage,v.horizon,v.expiry),"call_"+m] else "환매") for v in f.itertuples()]
        f["decision_"+m]=np.where(f["call_"+m],"롤업","환매")
    f["stage"]=f.stage.map({"E":"조기","L":"지연"})
    f["p"]*=100
    f["actual"]=f.y.where(f.paired)
    f["outcome"]=np.where(f.paired,"공통 체결","미체결 유지")
    f["event"]=np.where(f.high,"초과","미초과")
    fields=dict(expiry="만기",signal="신호일",stage="시점",horizon="기간(거래일)",rv_input="실현변동성(연율 %)",
           upper="예상 상단",p="상단 초과 확률(%)",l0="R010 조건부 손실(bp)",raw="절단 전 추정(bp)",
           L_linear="기존 손실(bp)",L_positive="양수 보정 손실(bp)",break_even_loss="손익분기 손실(bp)",
           ev_linear="기존 기대차이(bp)",ev_positive="보정 기대차이(bp)",
           decision_linear="기존 선택",decision_positive="보정 선택",after_linear="8월 제외 재학습 기존",
           after_positive="8월 제외 재학습 보정",outcome="체결",terminal="만기 지수",event="상단 초과",
           actual="실제 롤업-환매(bp)",gain_linear="기존 선택-환매(bp)",gain_positive="보정 선택-환매(bp)")
    save(f[list(fields)].rename(columns=fields).round(6),out,"by_expiry")


def main(out):
    c=pd.read_csv(out/"cycles.csv")
    r=pd.read_csv(out/"refit.csv")
    perf,scores,over,aug=[],[],[],[]
    for scope,x in (("base",c),("refit",r)):
        for (st,n),g in x.groupby(KEY):
            ten=x[(x.stage==st)&(x.horizon==10)].reset_index(drop=True)
            for m in RULES:
                perf.append(policy(g,m,scope))
                scores.append(score(g,m,scope))
                over.append(overlap(g.reset_index(drop=True),ten,m,scope))
                if scope=="base":
                    perf.append(policy(g,m,"direct"))
                    aug.append(august(g,r[(r.stage==st)&(r.horizon==n)],m))
    features,hybrid=diagnostic(c)
    tables=dict(performance=pd.DataFrame(perf),scores=pd.DataFrame(scores),overlap=pd.DataFrame(over),
                august=pd.DataFrame(aug),august_inputs=features,may_hybrid=hybrid,bootstrap=boot(c,r))
    for k,x in tables.items():
        save(x,out,k)
    export(out,c,r)
    print(tables["scores"].query("scope=='base' and method in ['linear','positive']")[
        ["stage","horizon","method","zeros","brier","mae","tail_mae","max_ev"]].round(4).to_string(index=False))
    print(hybrid.query("stage=='L'").round(3).to_string(index=False))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("out",type=Path)
    main(ap.parse_args().out)
