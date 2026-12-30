"""Matched score comparisons, income of policies, influence, and descriptive partial associations."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from .r002 import save
from .r004 import summary
from .r007_eval import auc
from .r008 import TOP,MODELS,GATES,PAIRS,inputs,walk


def loss(p,t):
    a=np.clip(p,1e-15,1-1e-15)
    return np.where(t,-np.log(a),-np.log1p(-a))


def avg(a):
    return float(np.mean(a)) if len(a) else np.nan


def score(g,m):
    d=g[g.test]
    p=d["p_"+m].to_numpy()
    yhat=d["y_"+m].to_numpy()
    y=d.y.to_numpy()
    t=y>0
    r=p>.5
    tp=sum(t&r)
    tn=sum(~t&~r)
    return dict(n=len(d),wins=t.sum(),brier=avg((p-t)**2),logloss=avg(loss(p,t)),auc=auc(t,p),
                p_calls=r.sum(),tp=tp,fp=sum(~t&r),tn=tn,fn=sum(t&~r),hits=tp+tn,
                balanced=50*(tp/t.sum()+tn/(~t).sum()) if t.any() and (~t).any() else np.nan,
                p_buy_bp=avg(y*r),p_acc=100*avg(r==t),y_buy_bp=avg(y*(yhat>0)),
                y_calls=sum(yhat>0),y_hits=sum((yhat>0)==t),y_auc=auc(t,yhat),
                mae=avg(abs(yhat-y)),rmse=np.sqrt(avg((yhat-y)**2)))


def compare(g,base,extra,sa=None,sb=None):
    if sa is None:
        sa=score(g,base)
        sb=score(g,extra)
    sel=g.test.to_numpy()
    item=dict(pair=base+"_"+extra,n_months=len(g),test_n=sel.sum(),wins=sa["wins"])
    for k in ["brier","logloss","auc","hits","balanced","mae","rmse","y_hits"]:
        item["old_"+k]=sa[k]
        item["new_"+k]=sb[k]
        sign=1 if k in ["auc","hits","balanced","y_hits"] else -1
        item["gain_"+k]=sign*(sb[k]-sa[k])
    for kind in ["p","y"]:
        a,b=[g["roll_"+kind+"_"+k].to_numpy() for k in (base,extra)]
        v=(b.astype(float)-a)*g.y.to_numpy()
        delta=(g[kind+"_"+extra]-g[kind+"_"+base]).to_numpy()[sel]
        item[kind+"_switch"]=sum((a!=b)&sel)
        item[kind+"_max_move"]=np.max(abs(delta)) if len(delta) else np.nan
        item[kind+"_test_bp"]=avg(v[sel])
        item[kind+"_calendar_bp"]=avg(v)
    return item


def policy(g):
    days=g.days.to_numpy()
    for name in ["buy","roll"]+["roll_"+kind+"_"+m for kind in ["p","y"] for m in MODELS]+[k+"_gate" for k in GATES]:
        if name in ("buy","roll"):
            r=g.ready.to_numpy() & (name=="roll")
        else:
            r=g[name].to_numpy()
        v=np.where(r,g.roll,g.buy)
        test=g.test.to_numpy()
        yield dict(rule=name,**summary(g.stock.to_numpy(),v,days),
                   fills=np.where(r,g.fill_r,g.fill_b).sum(),orders=r.sum(),test_orders=(r&test).sum(),
                   test_wins=(r&test&g.y.gt(0).to_numpy()).sum(),vs_buy_bp=avg(r*g.y.to_numpy()),
                   vs_roll_bp=avg((r*1.-1)*g.y.to_numpy()),test_vs_buy_bp=avg((r*g.y.to_numpy())[test]))


def partial(g,fields):
    x=np.c_[np.ones(len(g)),g[fields].to_numpy()]
    def residual(v):
        return v-x@np.linalg.lstsq(x,v,rcond=None)[0]
    v=g.gamma.to_numpy()
    a=residual(v)
    ans=dict(n=len(g),linear_r2=1-a@a/np.sum((v-v.mean())**2),resid_sd=a.std())
    for key,y in [("y",g.y.to_numpy()),("win",g.y.gt(0).to_numpy(float))]:
        b=residual(y)
        ans["partial_"+key]=np.corrcoef(a,b)[0,1]
        ans["effect_"+key+"_per_more_negative_sd"]=-a@b/(a@a)*a.std()
    return ans


def projection(g):
    t=g[g.test]
    d=g[g.paired]
    info=dict(n=len(t),corr=np.corrcoef(t.gamma,t.proxy)[0,1],
              proxy_mae=avg(abs(t.gamma-t.proxy)),same_gate=(t.raw_gate==t.proxy_gate).sum(),
              proxy_R2=1-np.sum((t.gamma-t.proxy)**2)/np.sum((t.gamma-t.gamma.mean())**2))
    for k in ["linear","nonlinear"]:
        info[k+"_r2_median"]=t[k+"_r2"].median()
        info[k+"_z_max"]=t[k+"_z"].abs().max()
        info[k+"_rmse"]=np.sqrt(avg(t[k+"_value"]**2))
        info[k+"_neg_prob_beta"]=(t["logit_last_"+("R" if k=="linear" else "N")]<0).sum()
    assoc=[]
    for lab,sample in [("all",d),("no_top",d[~d.top]),("test",t),("test_no_top",t[~t.top])]:
        for kind,feat in [("linear",["move_iv","delta"]),("nonlinear",["move_iv","delta","proxy"])]:
            assoc.append(dict(sample=lab,controls=kind,**partial(sample,feat)))
    return info,assoc


def influence(t,stage):
    cases=[("base",(),False)]
    for key,omit in [("aug22",TOP[:1]),("oct25",TOP[1:]),("both",TOP)]:
        for how in ["fixed","refit"]:
            cases.append((key+"_"+how,omit,how=="refit"))
    stats,details=[],[]
    for key,omit,refit in cases:
        g=walk(t,omit=omit,refit=refit)
        meta=dict(stage=stage,scenario=key)
        for first,second in PAIRS:
            stats.append(dict(**meta,**compare(g,first,second),
                         raw_bp=(g.raw_gate*g.y).mean(),proxy_bp=(g.proxy_gate*g.y).mean(),
                         linear_bp=(g.linear_gate*g.y).mean(),nonlinear_bp=(g.nonlinear_gate*g.y).mean()))
        details.append(g[g.ready].assign(scenario=key))
    return stats,details


def changes(t,stage,fee_table):
    specs=[]
    for warm in [6,8,10,12]:
        specs.append(("warm",warm,dict(warm=warm)))
    for lam in [.25,4.]:
        specs.append(("penalty",lam,dict(lam=lam)))
    for fee in [0,2,5]:
        specs.append(("fee",fee,{}))
    for date in t.loc[t.ready,"expiry"]:
        specs.append(("omit_month",date,dict(omit=(date,))))
    for year in sorted(t.expiry.str[:4].unique()):
        specs.append(("omit_year",year,dict(omit=t.loc[t.expiry.str[:4]==year,"expiry"].tolist())))
    rows=[]
    for name,key,args in specs:
        v=t.copy()
        if name=="fee":
            u=fee_table[(fee_table.stage==stage)&(fee_table.key==str(key))].set_index("base")
            # Y at alternative fee: both actions share the same entry cost. Only the incremental cost matters.
            v["y"]=v.y-(key-1)*(v.r_cost-v.b_cost)
            np.testing.assert_allclose(v.y,v.base.map(u.y),rtol=0,atol=1e-8)
        g=walk(v,**args)
        for a,b in PAIRS:
            rows.append(dict(stage=stage,kind=name,key=str(key),**compare(g,a,b)))
    return rows


def main(out):
    t=inputs(out)
    c=pd.read_csv(out/"cycles.csv")
    old=pd.read_csv("runs/R007/gamma_sensitivity.csv")
    fee_table=pd.read_csv("runs/R007/scenario_cycles.csv").query("scenario=='fee_bp'")
    scores,comparisons,perf,contrib,details,assoc,proj,sens=[],[],[],[],[],[],[],[]
    for stage,v in t.groupby("stage"):
        g=c[c.stage==stage].reset_index(drop=True)
        sc={m:score(g,m) for m in MODELS}
        scores.extend(dict(stage=stage,model=m,**stats) for m,stats in sc.items())
        comparisons.extend(dict(stage=stage,**compare(g,a,b,sc[a],sc[b])) for a,b in PAIRS)
        perf.extend(dict(stage=stage,**item) for item in policy(g))
        h,paths=influence(v,stage)
        contrib.extend(h)
        details.extend(paths)
        for row in h:
            if row["scenario"] in ["base","both_fixed"]:
                which="base" if row["scenario"]=="base" else "contribution"
                ref=old[(old.stage==stage)&(old.kind==which)].iloc[0]
                assert abs(row["raw_bp"]-ref.vs_buy_bp)<1e-10
        diag,links=projection(g)
        proj.append(dict(stage=stage,**diag))
        assoc.extend(dict(stage=stage,**item) for item in links)
        sens.extend(changes(v,stage,fee_table))
    for k,v in dict(scores=scores,comparison=comparisons,performance=perf,top_effect=contrib,
                    partial=assoc,projection=proj,sensitivity=sens).items():
        save(pd.DataFrame(v),out,k)
    save(pd.concat(details,ignore_index=True),out,"top_decisions")
    print(pd.DataFrame(comparisons)[["stage","pair","test_n","gain_brier","gain_auc","gain_hits",
                                      "p_calendar_bp","gain_mae","y_calendar_bp"]].round(5).to_string(index=False))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("out",type=Path)
    main(ap.parse_args().out)
