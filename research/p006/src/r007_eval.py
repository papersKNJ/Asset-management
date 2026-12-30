"""R007. Score sequential decisions, distinguish P&L from discrimination, and refit diagnostics."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from .r002 import save
from .r004 import summary
from .r007 import F,inputs,ledger,walk

N,SEED=5000,6007


def scorecards(g,small=False):
    yes=g.ready
    primary=g.pred.gt(0)
    mean=g.mean_past.gt(0)
    yield "buy",yes&False,None,None
    yield "roll",yes,None,None
    yield "mean",mean,g.mean_past,None
    yield "ridge",primary,g.pred,None
    yield "base_prob",g.base_prob.gt(.5),g.base_prob,g.base_prob
    yield "logit",g.prob.gt(.5),g.prob,g.prob
    if not small:
        for k in F+["plus"]:
            yield k,g["pred_"+k].gt(0),g["pred_"+k],None
        yield "iv_move",yes & g.move_iv.le(3),-g.move_iv,None
        yield "oracle",g.y.gt(0),None,None


def auc(t,s):
    k=t.sum()
    if k==0 or k==len(t):
        return np.nan
    return (rankdata(s)[t].sum()-k*(k+1)/2)/(k*(len(t)-k))


def metrics(g,decision,score,prob):
    """Mask from frozen forecast clock. Nonfills and ties do not count as hits."""
    m=g.test.to_numpy()
    y=g.y.to_numpy()[m]
    w=y>0
    choose=decision.to_numpy()[m]
    if not len(y):
        return dict(n=0)
    s=score.to_numpy()[m] if score is not None else choose.astype(float)
    tp=(w&choose).sum()
    tn=(~w&~choose).sum()
    hit=tp+tn
    return dict(n=len(y),roll_wins=w.sum(),pred_roll=choose.sum(),tp=tp,tn=tn,fp=choose.sum()-tp,fn=w.sum()-tp,
                hits=hit,accuracy=100*hit/len(y),balanced=50*(tp/w.sum()+tn/(~w).sum()) if w.any() and (~w).any() else np.nan,
                auc=auc(w,s),brier=np.mean((w-prob.to_numpy()[m])**2) if prob is not None else np.nan,
                test_buy_bp=np.mean(choose*y),test_roll_bp=np.mean((choose*1.-1)*y),
                opportunity_bp=np.mean(np.maximum(y,0)-choose*y),net_sum_bp=choose@y,
                gain_bp=np.maximum(choose*y,0.).sum(),loss_bp=np.minimum(choose*y,0.).sum())


def compare(g,stage,small=False):
    m=g.test
    perf,stats=[],[]
    for rule,take,score,prob in scorecards(g,small):
        val=np.where(take,g.roll,g.buy)
        row=dict(stage=stage,rule=rule)
        res=summary(g.stock.to_numpy(),val,g.days.to_numpy())
        perf.append(dict(**row,**res,orders=g.ready.sum(),fills=np.where(take,g.fill_r,g.fill_b).sum(),
                         n_roll=take.sum(),n_buy=(~take&g.ready).sum(),vs_buy_bp=1e4*(val-g.buy).mean(),
                         vs_roll_bp=1e4*(val-g.roll).mean(),vs_hold_bp=1e4*(val-g.H).mean(),
                         adjust_cost_bp=np.where(take,g.r_cost,g.b_cost).mean()))
        info=metrics(g,take,score,prob)
        if rule in ["mean","ridge","plus"]+F:
            error=score[m]-g.y[m]
            info.update(mae=error.abs().mean(),rmse=np.sqrt((error**2).mean()),bias=error.mean())
        stats.append(dict(**row,**info))
    return perf,stats


def variable_diagnostics(g,stage):
    rows=[]
    for key in F:
        for mode in ["past_median_low","past_median_high","pred_roll","pred_buy"]:
            mask={"past_median_low":g[key]<=g["med_"+key],"past_median_high":g[key]>g["med_"+key],
                  "pred_roll":g.pred>0,"pred_buy":g.pred<=0}[mode]
            if mode.startswith("pred") and key!=F[0]:
                continue
            t=g[mask&g.test]
            rows.append(dict(stage=stage,feature=key if mode.startswith("past") else "ridge",
                group=mode,n=len(t),roll_wins=(t.y>0).sum(),roll_pct=100*(t.y>0).mean(),
                y_mean=t.y.mean(),y_median=t.y.median(),cash=t.cash_bp.mean(),settle=t.settle_bp.mean()))
    return rows


def scenario(g,stage,kind,key):
    m=g.test
    x=g[m]
    diff=g.vs_buy_bp
    return dict(stage=stage,scenario=kind,key=key,n=len(g),forecasts=g.forecast.sum(),pairs=g.paired.sum(),
                roll_orders=g.action.eq("roll").sum(),fills=g.filled.sum(),n_test=m.sum(),
                actual_roll_wins=x.y.gt(0).sum(),roll_picks=x.pred.gt(0).sum(),
                hit=(x.pred.gt(0)==x.y.gt(0)).sum(),always_buy_hit=x.y.lt(0).sum(),
                vs_buy_bp=diff.mean(),vs_roll_bp=g.vs_roll_bp.mean(),
                vs_mean_bp=(diff-g.mean_past.gt(0)*g.y).mean(),
                test_buy_bp=diff[m].mean(),test_roll_bp=g.vs_roll_bp[m].mean(),
                biggest_effect=diff.abs().max(),total_bp=diff.sum())


def variants(tab,g,stage):
    rows=[]
    details=[]
    def add(frame,kind,key,warm=8,lam=1.):
        a=walk(frame.reset_index(drop=True),warm=warm,lam=lam,detailed=False)
        rows.append(scenario(a,stage,kind,key))
        if kind not in ["exclude_year","exclude_expiry"]:
            details.append(a[["base","expiry","stage","phase","n_train","pred","prob","action","filled","chosen",
                              "y","vs_buy_bp","vs_roll_bp"]].assign(scenario=kind,key=str(key)))
    raw=ledger(tab,stage)
    add(raw,"main","base")
    for n in [6,10,12]:
        add(raw,"warm",str(n),warm=n)
    for k in [.25,4.]:
        add(raw,"lambda",str(k),lam=k)
    for bp in [0,2,5]:
        add(ledger(tab,stage,bp),"fee_bp",str(bp))
    # Post-hoc checks of a single extrapolated observation and suspect recorded closes.
    orig=tab["cycles"].query("stage==@stage").set_index("base")
    flags=raw.base.map(orig.roll_flag).eq(True)
    for name,mask in [("order_flag",flags),("jan26",raw.expiry.eq("2026-01-08"))]:
        u=raw.copy()
        u.loc[mask,["fill_r","fill_b","paired"]]=False
        for k in ["roll","buy"]:
            u.loc[mask,k]=u.loc[mask,"H"]
        u.loc[mask,["y","cash_bp","settle_bp","r_cash","b_cash","r_cost","b_cost"]]=0.
        add(u,"diagnostic",name)
    if stage=="L":
        add(ledger(tab,"L",update=True),"clock","t2")
    for date in g.loc[g.ready,"expiry"]:
        add(raw[raw.expiry!=date],"exclude_expiry",date)
    for year in sorted(raw.expiry.str[:4].unique()):
        add(raw[raw.expiry.str[:4]!=year],"exclude_year",year)
    return rows,details


def resample(g,stage):
    n=len(g)
    y=g.y.to_numpy()
    obs=g.test.to_numpy()
    wins=y>0
    called=g.pred.gt(0).to_numpy()
    lp=g.prob.fillna(0.).to_numpy()
    bp=g.base_prob.fillna(0.).to_numpy()
    true=wins.astype(float)
    rr=g.vs_buy_bp.to_numpy()
    vsroll=g.vs_roll_bp.to_numpy()
    diff=(lp-true)**2-(bp-true)**2
    def get(ix):
        def avg(v,sel):
            den=sel[ix].sum(axis=1)
            return np.divide(np.where(sel,v,0.)[ix].sum(axis=1),den,
                             out=np.full(len(ix),np.nan),where=den>0)
        vals=dict(vs_buy_bp=rr[ix].mean(axis=1),vs_roll_bp=vsroll[ix].mean(axis=1),
                  test_vs_buy_bp=avg(rr,obs),test_vs_roll_bp=avg(vsroll,obs),
                  brier_diff=avg(diff,obs),logit_vs_buy_bp=avg(y*(lp>.5),obs))
        for name,choice in [("ridge",called),("logit",lp>.5)]:
            vals[name+"_accuracy_gap_pp"]=100*avg((wins==choice).astype(float)-(~wins),obs)
            vals[name+"_balanced"]=50*(avg(choice,obs&wins)+avg(~choice,obs&~wins))
        return vals
    point=get(np.arange(n)[None,:])
    rows=[]
    for block in [3,6,12]:
        starts=np.random.default_rng(SEED).integers(n,size=(N,(n+block-1)//block))
        ix=((starts[:,:,None]+np.arange(block))%n).reshape(N,-1)[:,:n]
        for k,val in get(ix).items():
            z=val[np.isfinite(val)]
            lo,hi=np.quantile(z,[.025,.975]) if len(z) else (np.nan,np.nan)
            rows.append(dict(stage=stage,metric=k,block=block,n=len(z),invalid=N-len(z),
                             estimate=point[k][0],lo=lo,hi=hi))
    return rows


def main(out):
    tab=inputs(out)
    c=pd.read_csv(out/"cycles.csv")
    perf,stats,groups,rob,boot,details,corr=[],[],[],[],[],[],[]
    for stage,b in c.groupby("stage"):
        g=b.reset_index(drop=True)
        p,s=compare(g,stage)
        perf.extend(p)
        stats.extend(s)
        groups.extend(variable_diagnostics(g,stage))
        v,d=variants(tab,g,stage)
        rob.extend(v)
        details.extend(d)
        boot.extend(resample(g,stage))
        sample=g.loc[g.paired,F+["move_iv","gamma_gap","iv_spread","y"]].copy()
        sample["win"]=(sample.y>0).astype(int)
        for kind in ("pearson","spearman"):
            corr.append(sample.corr(method=kind).rename_axis("feature").reset_index().assign(stage=stage,method=kind,n=len(sample)))
    late=pd.read_csv(out/"updated_L.csv")
    p,s=compare(late,"L_t2",True)
    perf.extend(p)
    stats.extend(s)
    for name,df in dict(performance=pd.DataFrame(perf),scores=pd.DataFrame(stats),groups=pd.DataFrame(groups),
                        sensitivity=pd.DataFrame(rob),bootstrap=pd.DataFrame(boot),
                        scenario_cycles=pd.concat(details,ignore_index=True),association=pd.concat(corr,ignore_index=True)).items():
        save(df,out,name)
    print(pd.DataFrame(stats)[["stage","rule","n","pred_roll","hits","balanced","auc","brier","test_buy_bp"]].round(4).to_string(index=False))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("out",type=Path)
    main(ap.parse_args().out)
