"""R005 paired inference, roll-cost roots and interaction with missing executions."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from .r002 import save
from .r004 import summary, tail_weights
from .r004_match import evaluate, draws, compare, interval, mix
from .r005 import STAGES


def get_point(x,h,r):
    return {k:float(v) for k,v in compare(x,h,r).items()}


def attribution(c):
    e=c[c.stage=="E"].set_index("base").sort_index()
    l=c[c.stage=="L"].set_index("base").sort_index()
    b=e[["entry","signal","expiry","stock","full5","status","outcome"]].copy()
    b["group"]=b.outcome.fillna(b.status)
    for label,z in [("E",e),("L",l)]:
        for field in ["order_date","executed","roll_flag","ret","saved","total_debit_fv","net_add"]:
            b[label+"_"+field]=z[field]
    b["EL_bp"]=1e4*(e.ret-l.ret)
    b["EL_contribution_bp"]=b.EL_bp/len(b)
    b["EL_saved_bp"]=1e4*(e.saved-l.saved)
    b["LE_debit_bp"]=1e4*(l.total_debit_fv-e.total_debit_fv)
    np.testing.assert_allclose(b.EL_bp,b.EL_saved_bp+b.LE_debit_bp,atol=1e-9)
    rows=[]
    for k in ["both","E_only","L_only","neither","late","no_target","no_hit","all"]:
        part=b if k=="all" else b[b.group==k]
        row=dict(group=k,n=len(part),avg_EL_bp=part.EL_bp.mean(),contribution_EL_bp=part.EL_contribution_bp.sum(),
                 E_better=(part.EL_bp>1e-9).sum(),L_better=(part.EL_bp< -1e-9).sum())
        for stage in STAGES:
            for field in ["net_add","saved","total_debit_fv"]:
                z=part[stage+"_"+field]
                row[stage+"_"+field+"_bp"]=1e4*z.mean()
                row[stage+"_"+field+"_contrib_bp"]=1e4*z.sum()/len(b)
        rows.append(row)
    return b.reset_index(),pd.DataFrame(rows)


def influence(b):
    rows=[]
    for name,part in [("all",b)]+[("omit_year_"+s,b[~b.expiry.str.startswith(s)]) for s in b.expiry.str[:4].unique()]:
        rows.append((name,part))
    for key in ["E_net_add","L_net_add","EL_bp"]:
        for label,i in [("min",b[key].idxmin()),("max",b[key].idxmax())]:
            rows.append((label+"_"+key+"_"+b.loc[i,"expiry"],b.drop(index=i)))
    # Isolate the only down-cycle execution, even if it isn't the worst increment.
    for i in b.index[(b.stock<0)&(b.E_executed|b.L_executed)]:
        rows.append(("omit_down_roll_"+b.loc[i,"expiry"],b.drop(index=i)))
    ans=[]
    for spec,g in rows:
        row=dict(analysis=spec,n=len(g),avg_EL_bp=g.EL_bp.mean())
        x,h=g.stock.to_numpy(),g.full5.to_numpy()
        for stage in STAGES:
            met=get_point(x,h,g[stage+"_ret"].to_numpy())
            row.update({stage+"_"+k:v for k,v in met.items()})
        ans.append(row)
    return pd.DataFrame(ans)


def break_even(allc,stage):
    # Static and rolled monthly simple returns are affine in the fee (bp).
    c=allc[allc.stage==stage]
    zero=c[c.scenario=="fee0"]
    one=c[c.scenario=="base"]
    x=zero.stock.to_numpy()
    h,r=zero.full5.to_numpy(),zero.ret.to_numpy()
    dh=one.full5.to_numpy()-h
    dr=one.ret.to_numpy()-r
    for fee in [2,5]:
        np.testing.assert_allclose(r+fee*dr,c.loc[c.scenario==f"fee{fee}","ret"],atol=1e-12,rtol=0)
    # Find G=0 without assuming that q* stays constant as costs change.
    def diff(fee):
        return get_point(x,h+fee*dh,r+fee*dr)
    def gap(fee,threshold):
        a=diff(fee)
        return a["G_pp"]-threshold
    rows=[]
    for limit in [0.,3.]:
        lo,hi=0.,0.
        root=np.nan
        for step in np.arange(.1,100.01,.1):
            hi=float(step)
            if not np.isfinite(gap(hi,limit)):
                break
            if gap(lo,limit)>=0 and gap(hi,limit)<=0:
                for _ in range(50):
                    mid=(lo+hi)/2
                    if gap(mid,limit)>0:
                        lo=mid
                    else:
                        hi=mid
                root=(lo+hi)/2
                break
            lo=hi
        rows.append(dict(stage=stage,criterion=f"G={int(limit)}pp",fee_bp=root,**diff(root)))
    fee=-(r-h).mean()/(dr-dh).mean()
    rows.append(dict(stage=stage,criterion="mean_vs_hold=0",fee_bp=fee,**diff(fee)))
    return rows


def paired_bootstrap(b):
    x,h=b.stock.to_numpy(),b.full5.to_numpy()
    e,l=b.E_ret.to_numpy(),b.L_ret.to_numpy()
    both=b.group.eq("both").to_numpy()
    one=b.group.eq("L_only").to_numpy()
    down=((x<0)&(b.E_executed|b.L_executed)).to_numpy()
    def stats(i):
        a=compare(x[i],h[i],e[i])
        d=compare(x[i],h[i],l[i])
        v=1e4*(e[i]-l[i])
        count=both[i].sum(axis=-1)
        delta=np.where(both[i],v,0).sum(axis=-1)
        return dict(avg_EL_bp=v.mean(axis=-1),
                    both_avg_EL_bp=np.divide(delta,count,out=np.full_like(delta,np.nan),where=count>0),
                    both_contrib_bp=delta/len(x),L_only_contrib_bp=np.where(one[i],v,0.).mean(axis=-1),
                    E_vs_H_bp=1e4*(e[i]-h[i]).mean(axis=-1),L_vs_H_bp=1e4*(l[i]-h[i]).mean(axis=-1),
                    diff_G_pp=a["G_pp"]-d["G_pp"],EL_es_bp=100*(a["policy_es95"]-d["policy_es95"]),
                    n_down=down[i].sum(axis=-1))
    point=stats(np.arange(len(x)))
    rows=[]
    for block in [6,3,12]:
        s=stats(draws(len(x),block))
        for k,v in s.items():
            rows.append(dict(metric=k,point=float(point[k]),block=block,zero_pct=100*(np.abs(v)<1e-9).mean(),**interval(v)))
    return pd.DataFrame(rows)


def main(out):
    s=pd.read_csv(out/"scenario_cycles.csv")
    c=s[s.scenario=="base"]
    a=pd.read_csv("runs/R004/scenarios.csv").query("scenario=='base'")
    b,groups=attribution(c)
    points,intervals,cb,fees,shared=[],[],[],[],[]
    for stage in STAGES:
        point,ci,history=evaluate(a,c[c.stage==stage])
        points.append(point.assign(stage=stage))
        intervals.append(ci.assign(stage=stage))
        cb.append(history.assign(stage=stage))
        fees+=break_even(s,stage)
        # Post-hoc diagnostic: keep every month, allow replacements only on jointly filled events.
        hypothetical=b[stage+"_ret"].where(b.group=="both",b.full5)
        result=get_point(b.stock.to_numpy(),b.full5.to_numpy(),hypothetical.to_numpy())
        shared.append(dict(stage=stage,n=len(b),fills=(b.group=="both").sum(),**result))
        part=history.set_index("base")
        for k in ("matched_ret","ret36","q36_pct","source"):
            b[stage+"_"+k]=b.base.map(part[k])
    x,h=a.stock.to_numpy(),a.full5.to_numpy()
    r={"TR":x,"H":h,"P":mix(x,h,.5),"F":a.full8.to_numpy()}
    for stage in STAGES:
        r[stage]=b[stage+"_ret"].to_numpy()
        r[stage+"_match"]=b[stage+"_matched_ret"].to_numpy()
        r[stage+"_36"]=b[stage+"_ret36"].to_numpy()
    met,tails=[],[]
    for policy,y in r.items():
        met.append(dict(policy=policy,**summary(x,y,a.days)))
        tail=b[["base","expiry","stock"]].assign(policy=policy,ret=y,weight=tail_weights(y),stock_weight=tail_weights(x))
        tails.append(tail[(tail.weight>0)|(tail.stock_weight>0)])
    for name,frame in dict(comparison=pd.concat(points),paired_intervals=pd.concat(intervals),
                           joint_only=pd.DataFrame(shared),
                           matched_cycles=pd.concat(cb),fees=pd.DataFrame(fees),summary=pd.DataFrame(met),
                           tails=pd.concat(tails),attribution=b,groups=groups,influence=influence(b),
                           timing_intervals=paired_bootstrap(b)).items():
        save(frame,out,name)
    print(pd.concat(intervals).query('block==6 and metric in ["G_pp","extra_es_bp","q_pct"]').round(5).to_string(index=False))
    print(pd.DataFrame(fees)[["stage","criterion","fee_bp"]].round(5).to_string(index=False))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("out",type=Path)
    main(ap.parse_args().out)
