"""Matched R006 paths. All values normalized by original cycle capital."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from .r002 import save

ARMS=("H","roll","buy")


def track(row,day,risk):
    # Keep the same TR holding, old short quantity and cash account until the trade.
    d=day.loc[row.signal:row.expiry].copy()
    z=risk.reindex(d.index)
    out=d[["base","spot","tr","step","end"]].copy()
    out["stage"]=row.stage
    out["age"]=d.step-d.at[row.order_date,"step"]
    out["from_signal"]=d.step-d.step.iloc[0]
    post=out.age>=0
    out["tr_value"]=d.stock_value/d.capital
    out["r_index_pct"]=100*(d.spot/row.order_spot-1)
    cash=(row.premium-row.entry_cost)*d.bank/day.at[row.entry,"bank"]
    growth=d.bank/d.at[row.order_date,"bank"]
    old=z.old_price/row.s0
    new=z.new_price/row.s0
    old.loc[row.expiry]=row.pay5
    new.loc[row.expiry]=row.pay_final
    for name,leg,keep,spent in [("H","old",1.,0.),("roll","new",1.,row.debit+row.roll_cost),
                                ("buy","old",row.keep,row.buy_debit+row.buy_cost)]:
        new_liability=keep*(old if leg=="old" else new)
        out[name+"_liability"]=old.where(~post,new_liability)
        out[name+"_cash"]=cash-spent*growth.where(post,0.)
        out[name+"_nav"]=out.tr_value+out[name+"_cash"]-out[name+"_liability"]
        for v in ["cut","G","vega_bp"]:
            val=z["old_"+v].where(~post,keep*z[leg+"_"+v])
            if v=="cut":
                out[name+"_E"]=100*(1-val)
            else:
                out[name+"_"+v]=val
        assert abs(out.at[row.expiry,name+"_nav"]-1-getattr(row,name))<1e-11
    out["common_nav"]=out[[n+"_nav" for n in ARMS]].notna().all(axis=1)
    out["common_greek"]=out[["buy_E","roll_E","H_E"]].notna().all(axis=1)
    out["gap_bp"]=1e4*(out.roll_nav-out.buy_nav)
    out["gap_pp"]=out.roll_E-out.buy_E
    out["gamma_diff"]=out.roll_G-out.buy_G
    start=out.loc[row.order_date]
    assert abs(start.gap_pp)<1e-10
    assert abs(start.roll_nav-start.H_nav+row.roll_cost)<1e-11
    assert abs(start.buy_nav-start.H_nav+row.buy_cost)<1e-11
    assert abs(out.gap_bp.iloc[-1]-row.gap_bp)<1e-8
    return out.reset_index()


def details(row,g):
    g=g.set_index("date")
    d=g[g.age>=0]
    common=d[d.common_nav]
    matched=d[d.common_greek]
    anchor=d.iloc[0]
    S=anchor.H_nav  # common pre-action NAV, measured at the same closing spot
    T=anchor.tr_value
    peak=common.spot.idxmax()
    trough=common.spot.idxmin()
    init=g.loc[row.signal,"H_nav"]
    tab=dict(base=row.base,expiry=row.expiry,stage=row.stage,signal=row.signal,order_date=row.order_date,
             keep=row.keep,repurchase_pct=100*(1-row.keep),end_move_pct=row.end_move_pct,
             end_zone=row.end_zone,already_below=row.already_below,below_barrier=row.st<row.barrier,
             tr_post_pct=100*(d.tr.iloc[-1]/anchor.tr-1),index_low_pct=common.r_index_pct.min(),
             index_high_pct=common.r_index_pct.max(),observed=len(common),expected=len(d),
             nav_complete=len(common)==len(d),greek_days=len(matched),pre_nav=S,tr_value=T,
             signal_nav=init,signal_tr_pct=100*(d.tr.iloc[-1]/g.tr.iloc[0]-1),
             complete_signal=g.common_nav.all(),cash_adv_bp=row.cash_adv_bp,
             payout_adv_bp=row.payout_adv_bp,gap_bp=row.gap_bp,delta_error_pp=anchor.gap_pp,
             trade_fee_gap_bp=1e4*(row.roll_cost-row.buy_cost))
    for n in ARMS:
        v=common[n+"_nav"]
        period=np.r_[S,v.to_numpy()]
        tab[n+"_end_bp"]=1e4*(v.iloc[-1]-S)
        tab[n+"_signal_bp"]=1e4*(v.iloc[-1]-init)
        tab[n+"_tr_pct"]=100*(v.iloc[-1]-S)/T
        tab[n+"_maxloss"]=100*max(0,1-v.min()/S)
        tab[n+"_mdd_loss"]=100*np.max(1-period/np.maximum.accumulate(period))
        tab[n+"_signal_loss"]=100*(1-g.loc[g.common_nav,n+"_nav"].min()/init)
        tab[n+"_trough_loss"]=100*(1-v.at[trough]/S)
        tab[n+"_at_high_bp"]=1e4*(v.at[peak]-S)
        tab[n+"_gain_bp"]=1e4*(getattr(row,n)-row.H)
        tab[n+"_E0"]=anchor[n+"_E"]
        tab[n+"_G0"]=anchor[n+"_G"]
        tab[n+"_avg_G"]=matched[n+"_G"].mean()
        tab[n+"_avg_E"]=matched[n+"_E"].mean()
    for fld in ["end_bp","tr_pct","maxloss","mdd_loss","signal_loss","trough_loss","at_high_bp","avg_G"]:
        tab["diff_"+fld]=tab["roll_"+fld]-tab["buy_"+fld]
    return tab


def path_summary(group):
    item=dict(n=len(group),n_greek=group.common_greek.sum(),n_nav=group.common_nav.sum(),
              gap_bp=group.loc[group.common_nav,"gap_bp"].mean(),
              move_pct=group.r_index_pct.mean())
    for name in ARMS:
        for k in ("E","G","vega_bp"):
            item[name+"_"+k]=group.loc[group.common_greek,name+"_"+k].mean()
    return item


def performance(events):
    result=[]
    for stage,b in events.groupby("stage"):
        for lab,t in [("all",b),("up",b[b.end_move_pct>0]),("down",b[b.end_move_pct<0]),
                      ("roundtrip",b[b.below_barrier&~b.already_below]),
                      ("up_complete",b[(b.end_move_pct>0)&b.nav_complete]),
                      ("below_old",b[b.end_zone=="below_old"]),("between",b[b.end_zone=="between"]),
                      ("above_new",b[b.end_zone=="above_new"]),("complete",b[b.nav_complete]),
                      ("observed_dip",b[b.index_low_pct<0])]:
            if len(t)==0:
                continue
            item=dict(stage=stage,group=lab,n=len(t),complete=t.nav_complete.sum(),
                      roll_wins=(t.gap_bp>0).sum(),roll_worse_loss=(t.diff_maxloss>0).sum(),
                      median_gap_bp=t.gap_bp.median(),median_loss_diff=t.diff_maxloss.median())
            for k,v in t.select_dtypes("number").items():
                item[k]=v.mean()
            if lab in ["up","down","up_complete"]:
                for name in ARMS:
                    item[name+"_post_capture"]=100*t[name+"_tr_pct"].sum()/t.tr_post_pct.sum()
            result.append(item)
    return pd.DataFrame(result)


def main(out):
    b=pd.read_csv(out/"cycles.csv")
    day=pd.read_csv("runs/R002/daily.csv").query("m==5").sort_values("date").set_index("date")
    day["capital"]=day.base.map(pd.read_csv("runs/R002/cycles.csv").query("m==5").set_index("base").capital)
    z=pd.read_csv(out/"unit_risk.csv").set_index("date")
    history,events=[],[]
    for row in b[b.matched].itertuples():
        g=track(row,day,z)
        history.append(g)
        events.append(details(row,g))
    p=pd.concat(history,ignore_index=True)
    ev=pd.DataFrame(events)
    by_age=[]
    for (stage,age),group in p[p.age>=0].groupby(["stage","age"]):
        by_age.append(dict(stage=stage,age=age,**path_summary(group)))
    by_move=[]
    for stage,g in p[(p.age>0)&~p.end].groupby("stage"):
        for key,mask in [("all",g.age>0),("up2",g.r_index_pct>=2),("down2",g.r_index_pct<=-2),
                         ("inside",g.r_index_pct.abs()<2)]:
            t=g[mask]
            by_move.append(dict(stage=stage,move=key,months=t.base.nunique(),
                                months_greek=t[t.common_greek].base.nunique(),**path_summary(t)))
    result=performance(ev)
    for name,frame in dict(paths=p,events=ev,path_age=pd.DataFrame(by_age),
                           path_move=pd.DataFrame(by_move),outcomes=result).items():
        save(frame,out,name)
    print(result[["stage","group","n","gap_bp","roll_maxloss","buy_maxloss","roll_post_capture","buy_post_capture"]].round(4).to_string(index=False))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("out",type=Path)
    main(ap.parse_args().out)
