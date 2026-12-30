"""Aggregate daily exposures, entry controls and paired comparisons for R003."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from .r003 import KEY, call, exposure
from .r002 import save


def group_stats(a,keys):
    # E and flags expressed in percentages in aggregate outputs.
    return a.assign(E_pct=100*a.E,low_pct=100*a.low).groupby(keys,observed=True).agg(
        n=("E","count"),months=("base","nunique"),avg_E=("E_pct","mean"),med_E=("E_pct","median"),
        p10_E=("E_pct",lambda s:s.quantile(.1)),p90_E=("E_pct",lambda s:s.quantile(.9)),
        min_E=("E_pct","min"),max_E=("E_pct","max"),low_pct=("low_pct","mean"),
        gamma_bp=("gamma_loss_bp","mean"),med_gamma=("gamma_loss_bp","median"),
        p90_gamma=("gamma_loss_bp",lambda s:s.quantile(.9)),
        avg_G=("G","mean"),up1_dE=("up1_dE_pp","mean"),dn1_dE=("dn1_dE_pp","mean"),
        stress=("stress_loss_bp","mean"),mean_otm=("otm","mean"),mean_iv=("iv_pct","mean")
        ).reset_index()


def profiles(a):
    active=a.common_valid & a.common
    consecutive=active & active.groupby([a.base,a.m]).shift(1,fill_value=False)
    masks={"own_policy":a.valid,"own_sold":a.valid&a.sold,"common_policy":a.common_valid,
           "common_sold":active,"clean_sold":active&a.no_warn,
           "own_entry":(a.step==1)&a.sold&a.valid,"common_entry":(a.step==1)&active,
           "common_move":consecutive}
    allstats=[]
    for k,take in masks.items():
        b=a[take].copy()
        prof=group_stats(b,["m"])
        if k=="common_move":
            for var in ["abs_change_E_pp","change_G"]:
                prof[var+"_abs_mean"]=b[var].abs().groupby(b.m).mean().values
        allstats.append(prof.assign(sample=k))
    return pd.concat(allstats,ignore_index=True)


def months(a):
    keys=[a.base,a.m]
    x=a.groupby(KEY).agg(expiry=("expiry","first"),days=("date","size"),sold=("sold","first"),
                          valid=("valid","sum"),common_days=("common_valid","sum"),
                          low_count=("low","sum"),min_E=("E","min"),avg_E=("E","mean"),
                          max_gamma_loss_bp=("gamma_loss_bp","max"),entry_E=("entry_E","max"),
                          timing_obs=("timing_bp","count"),timing_bp=("timing_bp",lambda y:y.sum(min_count=1)))
    x["low_pct"]=100*x.low_count/x.valid
    x["timing_complete_bp"]=x.timing_bp.where(x.days==x.timing_obs)
    x["common_low_pct"]=100*a.low.where(a.common_valid).groupby(keys).mean()
    x["worst_low_pct"]=100*(x.low_count+x.days-x.valid)/x.days
    x["best_low_pct"]=100*x.low_count/x.days
    return x.reset_index()


def comparisons(a,mon):
    out=[]
    calendar=mon.base.drop_duplicates().sort_values().to_numpy()
    dates=a[a.m==5].set_index("date").base
    clean=a[a.m==5].set_index("date").no_warn
    allsold=a[a.m==5].set_index("date").common
    mats={k:a.pivot(index="date",columns="m",values=k).sort_index() for k in ["E","ex6_E","no_div_E"]}
    for label,(k,scope) in {
        "main":("E","policy"),"all_sold":("E","sold"),"pair_only":("E","pair"),
        "own":("E","own"),"clean":("E","clean"),"no_div":("no_div_E","policy"),
        "ex6":("ex6_E","policy")}.items():
        mat=mats[k]
        take=mat.notna().all(axis=1)
        if scope=="sold":
            take &= allsold
        if scope=="clean":
            take &= clean
        for u,v in [(8,5),(5,2),(8,2)]:
            pair=mat[[u,v]]
            ok=pair.notna().all(axis=1) if scope=="pair" else take
            if scope=="own":
                ok=pd.Series(True,index=pair.index)
            data=pair[ok]
            scores=(data<.5).astype(float).where(data.notna()).groupby(dates).mean()*100
            scores=scores.reindex(calendar)
            diff=(scores[u]-scores[v]).to_numpy()
            for block in ([6,3,12] if label=="main" else [6]):
                n=len(calendar)
                starts=np.random.default_rng(6003).integers(n,size=(5000,(n+block-1)//block))
                idx=((starts[:,:,None]+np.arange(block))%n).reshape(5000,-1)[:,:n]
                boot=np.nanmean(diff[idx],axis=1)
                out.append(dict(sample=label,u=u,v=v,block=block,days=len(data.dropna()),n=np.isfinite(diff).sum(),
                                low_u=scores[u].mean(),low_v=scores[v].mean(),
                                diff_pp=np.nanmean(diff),lo=np.quantile(boot,.025),hi=np.quantile(boot,.975),
                                less=(diff<0).sum(),equal=(diff==0).sum(),more=(diff>0).sum()))
    return pd.DataFrame(out)


def entry_controls(a):
    entry=a.loc[(a.step==1)&(a.m==5)&a.valid].copy()
    entry["iv_band"]=pd.cut(entry.iv_pct,[-np.inf,15,25,np.inf],labels=["<15","15-25","25+"],right=False)
    entry["DTE"]=np.where(entry.dte.isin([27,34]),entry.dte.astype(str),"other")
    entry["near"]=entry.otm.between(4,6)
    entry["clean"]=~entry.flag
    by=[]
    for name,w in [("full",entry),("clean",entry[entry.clean]),("near",entry[entry.near&entry.clean]),
                   ("before2026",entry[entry.date.dt.year<2026])]:
        for fields in [[],["iv_band"],["DTE"],["iv_band","DTE"]]:
            b=w.copy()
            for var in ["iv_band","DTE"]:
                if var not in fields:
                    b[var]="all"
            by.append(group_stats(b,["iv_band","DTE"]).assign(sample=name))
    for days in [27,34]:
        # Freeze forward, discount, moneyness, leg vols and share count; only vol clock varies.
        # exp(r*(Tnew-Told)) enters d1 if using actual r, so instead hold F/S in custom formula.
        w=entry.copy()
        w["rate"]=w.rate*w.dte/days
        E,G,_=exposure(w,days=days)
        entry[f"E{days}"]=E
        entry[f"loss{days}"]=-.5*G
    entry["dE_pp"]=100*(entry.E34-entry.E27)
    entry["dLoss_bp"]=entry.loss34-entry.loss27
    for name,vol in [("iv10",.1),("iv15",.15),("iv20",.2),("iv30",.3)]:
        E,G,_=exposure(entry,vol=vol)
        entry[name+"_E"]=E
        entry[name+"_loss"]=-.5*G
    entry["iv_diff_pp"]=100*(entry.iv20_E-entry.iv10_E)
    entry["iv_diff_loss"]=entry.iv20_loss-entry.iv10_loss
    # Re-center two strikes to an exact 5% midpoint retaining observed relative spacing.
    w=entry.copy()
    shift=w.spot*1.05-(w.k1+w.k2)/2
    w["k1"]+=shift
    w["k2"]+=shift
    e,g,_=exposure(w)
    entry["center_E"]=e
    entry["center_gamma_bp"]=-.5*g
    by_delta=[]
    for name,z in [("all",entry),("clean",entry[entry.clean]),("near",entry[entry.near&entry.clean]),
                   *entry.groupby("iv_band",observed=True)]:
        for var in ["dE_pp","dLoss_bp","iv_diff_pp","iv_diff_loss","center_E","center_gamma_bp"]:
            s=z[var]
            by_delta.append(dict(sample=name,metric=var,n=len(s),mean=s.mean(),p10=s.quantile(.1),
                                 median=s.median(),p90=s.quantile(.9),negative=(s<0).sum(),positive=(s>0).sum()))
    grid=[]
    for vol in [10,12,15,18,20,25,30,40,60,90]:
        for days in [20,24,27,34]:
            _,d,g=call(100.,105.,vol/100,days/365,0.,1.)
            grid.append(dict(iv=vol,dte=days,E_pct=100*(1-d),G=-100*g,loss_bp=50*g))
    return entry,pd.concat(by,ignore_index=True),pd.DataFrame(by_delta),pd.DataFrame(grid)


def compact(a):
    """One row per date with all three policies; no ex-post labels."""
    panel=a.set_index(["date","m"]).sort_index()
    y=panel.xs(5,level="m")[["base","expiry","dte","spot","F"]].copy()
    for k in (2,5,8):
        col=panel.xs(k,level="m").copy()
        col["delta_pct"]=100*col.E
        col["delta_change_pp"]=100*col.change_E
        fields=["status","warning","otm","iv_pct","delta_pct","delta_change_pp","G","change_G","gamma_loss_bp"]
        y=y.join(col[fields].add_prefix(f"otm{k}_"))
    return y.reset_index()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    out=parser.parse_args().out
    a=pd.read_csv(out/"panel.csv",parse_dates=["date","base","expiry"])
    prof=profiles(a)
    mon=months(a)
    comp=comparisons(a,mon)
    entry,groups,paired,grid=entry_controls(a)
    active=a.loc[a.common_valid & a.common].copy()
    active["dte_bin"]=pd.cut(active.dte,[0,3,7,14,21,40],labels=["1-3","4-7","8-14","15-21","22+"])
    active["distance"]=pd.cut(active.otm,[-np.inf,-1,1,3,6,np.inf],
                               labels=["ITM>1","ATM1","OTM1-3","OTM3-6","OTM6+"])
    by_dte=group_stats(active,["m","dte_bin"])
    by_k=group_stats(active,["m","distance"])
    joint=group_stats(active,["m","distance","dte_bin"])
    touch=group_stats(active.dropna(subset=["event_time"]),["m","event_time"])
    # Supplement the varying sample with the same contracts across a whole week.
    window=active[active.event_time.between(-3,3)]
    matched=window[window.groupby(KEY).date.transform("size")==7]
    path=group_stats(matched,["m","event_time"])
    # Retain every sale in the audit trail, even when the Greeks are missing.
    entry=pd.concat([entry,a[(a.step==1)&(a.m==5)&~a.valid]],ignore_index=True).sort_values("date")
    missing=mon.groupby("m").agg(n=("base","size"),sold=("sold","sum"),days=("days","sum"),
        valid=("valid","sum"),days_low=("low_count","sum"),best=("best_low_pct","mean"),worst=("worst_low_pct","mean"),
        full=("timing_complete_bp","count"),complete_mean=("timing_complete_bp","mean")).reset_index()
    for name,f in dict(daily=compact(a),profiles=prof,monthly=mon,comparisons=comp,entry5=entry,entry_groups=groups,
                       controls=paired,grid=grid,dte=by_dte,distance=by_k,joint=joint,
                       event_path=touch,matched_event=path,coverage=missing).items():
        save(f,out,name)
    print(comp[comp.u.eq(8)&comp.v.eq(5)].round(4).to_string(index=False))
    print(groups.query('sample=="full" and DTE=="all"').round(4).to_string(index=False))


if __name__=="__main__":
    main()
