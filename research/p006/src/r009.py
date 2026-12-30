"""P006 R009: first-hit paths (unique by expiry), separate order and NAV ledger by stage."""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from .r001 import sha
from .r002 import save

TOP=("2022-08-11","2025-10-02")
FEATS=["v_pct","delta","trend","rv_iv"]
BANDS=["nonpositive","inside","above"]
NAMES=[x+"_"+y for x in BANDS for y in ["shallow","deep"]]


def load(out):
    refs=[]
    tabs=[]
    for num,name in [(2,"daily"),(3,"panel"),(6,"unit_risk"),(6,"cycles"),(7,"cycles"),(7,"scenario_cycles")]:
        d=Path("runs")/f"R{num:03d}"
        f=d/(name+".csv")
        known={k:h for h,k in (r.split(maxsplit=1) for r in (d/"manifest.sha256").read_text().splitlines())}
        assert sha(f)==known[f.as_posix()]
        refs.append(sha(f)+"  "+f.as_posix())
        tabs.append(pd.read_csv(f))
    (out/"inputs.sha256").write_text("\n".join(refs)+"\n",encoding="utf8")
    day,panel,risk,c6,c7,fees=tabs
    day=day[day.m==5].sort_values("date").set_index("date")
    panel=panel[panel.m==5].set_index("date")
    risk=risk.set_index("date")
    assert day.index.is_unique and panel.index.is_unique and risk.index.is_unique
    assert day.spot.notna().all() and day.index.is_monotonic_increasing
    # Current close included; no evaluation from a later session.
    r=np.log(day.spot).diff()
    day["rv20"]=r.rolling(20).std()*np.sqrt(252)*100
    day["trend"]=r.rolling(5).sum()/(r.rolling(20).std()*np.sqrt(5))
    return day,panel,risk,c6,c7,fees


def labels(a,upper=1.,depth=.5):
    return np.where(a.z_end.isna(),-1,
        2*(a.z_end.gt(0).astype(int)+a.z_end.gt(upper).astype(int))+a.draw_v.ge(depth).astype(int))


def path_table(day,panel,c7):
    a=c7.query("stage=='E'").sort_values("base")[
        ["base","entry","expiry","status","signal","ready","stock","H","days"]].reset_index(drop=True)
    assert len(a)==134 and a.base.nunique()==134
    assert a.expiry.tolist()[:-1]==a.base.tolist()[1:]
    a["hit"]=a.signal.notna()
    a["top"]=a.expiry.isin(TOP)
    a["iv"]=a.signal.map(((panel.iv1+panel.iv2)/2).where(panel.iv_ok))
    a["dte"]=a.signal.map(panel.dte)
    a["v_pct"]=a.iv*np.sqrt(a.dte/365)
    a["delta"]=100*a.signal.map(panel.E)
    a["rv_iv"]=a.signal.map(day.rv20)/a.iv
    a["trend"]=a.signal.map(day.trend)
    a["s_t"]=a.signal.map(day.spot)
    assert np.isfinite(a.loc[a.hit,FEATS]).all().all()
    assert a.loc[a.hit,"v_pct"].gt(0).all()
    events=[]
    long=[]
    for u in a[a.hit].itertuples():
        block=day.loc[u.signal:u.expiry,["base","spot"]].copy()
        assert block.base.eq(u.base).all() and block.index[-1]==u.expiry
        scale=u.s_t*u.v_pct/100
        z=(block.spot-u.s_t)/scale
        peak=z.cummax()
        draw=peak-z
        low=draw.idxmax()
        imax=z.idxmax()
        end=z.iloc[-1]
        events.append(dict(base=u.base,scale_pt=scale,n_post=len(z)-1,
                    end_pct=end*u.v_pct,z_end=end,z_low=z.min(),z_high=z.max(),
                    peak_date=imax,giveback=z.max()-end,draw_v=draw.max(),
                    draw_from=z.loc[:low].idxmax(),draw_to=low,draw_peak=z.loc[:low].max(),
                    min_date=z.idxmin(),dip=z.min()<0,recovered=(z.min()<0 and end>0),
                    hit_one=z.max()>=1,peak_fade=(z.max()>=1 and end<1),
                    final_below=(end<0),ever_half=(z.max()>=.5),
                    mdd_spot=100*(1-block.spot/block.spot.cummax()).max()))
        long.append(block.assign(z=z,peak=peak,draw_v=draw,from_signal=np.arange(len(z))).reset_index())
    a=a.merge(pd.DataFrame(events),how="left",on="base",validate="1:1")
    a["label"]=labels(a)
    a["band"]=a.label.map({i:BANDS[i//2] for i in range(6)})
    a["path"]=a.label.map(dict(enumerate(NAMES)))
    a["depth"]=a.label.map({i:("deep" if i%2 else "shallow") for i in range(6)})
    a["cross"]=np.select([~a.hit,a.z_end.le(0),a.z_low.lt(0)],["no_hit","nonpositive","recovery"],default="stayed_up")
    return a,pd.concat(long,ignore_index=True)


def nav(row,day,risk):
    b=day.loc[row.order_date:row.expiry]
    u=risk.reindex(b.index)
    stock=b.tr/day.at[row.base,"tr"]
    cash=(row.premium-row.entry_cost)*b.bank/day.at[row.entry,"bank"]
    old=u.old_price/row.s0
    new=u.new_price/row.s0
    old.loc[row.expiry]=row.pay5
    new.loc[row.expiry]=row.pay_final
    initial=(stock+cash-old).iloc[0]
    growth=b.bank/b.bank.iloc[0]
    r=stock+cash-(row.debit+row.roll_cost)*growth-new
    p=stock+cash-(row.prior_debit+row.prior_cost)*growth-row.keep_t*old
    np.testing.assert_allclose([r.iloc[-1]-1,p.iloc[-1]-1],[row.roll5,row.prior],atol=1e-11,rtol=0)
    np.testing.assert_allclose([initial-r.iloc[0],initial-p.iloc[0]],[row.roll_cost,row.prior_cost],atol=1e-11,rtol=0)
    common=r.notna()&p.notna()
    item=dict(stage=row.stage,base=row.base,n_nav=common.sum(),n_dates=len(b),
              nav_complete=common.all(),pre_nav=initial,order_spot=b.spot.iloc[0])
    for key,values in [("roll",r),("buy",p)]:
        vals=np.r_[initial,values[common].to_numpy()]
        item[key+"_mdd"]=100*(1-vals/np.maximum.accumulate(vals)).max()
        item[key+"_maxloss"]=100*(1-vals.min()/initial)
    history=pd.DataFrame(dict(stage=row.stage,base=row.base,spot=b.spot,roll_nav=r,buy_nav=p,common=common))
    return item,history.reset_index()


def orders(a,day,risk,c6,c7):
    x=c7[["stage","base","order_date","fill_r","fill_b","paired","roll","buy","y","cash_bp","settle_bp","r_cost","b_cost"]]
    g=x.merge(a,on="base",how="left",validate="m:1")
    sig=c7.set_index(["stage","base"])
    np.testing.assert_allclose(g.loc[g.ready,"v_pct"],c7.loc[c7.ready,"move_iv"],atol=1e-10,rtol=0)
    assert g.fill_r.equals(g.fill_b)
    rows=[]
    daily=[]
    for v in c6.itertuples():
        if sig.at[(v.stage,v.base),"paired"]:
            info,w=nav(v,day,risk)
            rows.append(info)
            daily.append(w)
    g=g.merge(pd.DataFrame(rows),on=["stage","base"],how="left",validate="1:1")
    g["z_order"]=(g.order_spot-g.s_t)/g.scale_pt
    g["z_after"]=g.z_end-g.z_order
    g["win"]=g.y.gt(0).where(g.paired)
    np.testing.assert_allclose(g.y,g.cash_bp+g.settle_bp,atol=1e-8,rtol=0)
    return g,pd.concat(daily,ignore_index=True)


def summarize(g):
    rows=[]
    for stage,u in g[g.paired].groupby("stage"):
        for key in ["all","band","depth","path","cross","peak_fade","top"]:
            for subset,h in ([("all",u)] if key=="all" else u.groupby(key)):
                y=h.y
                r=dict(stage=stage,group=key,subset=str(subset),n=len(h),wins=(y>0).sum(),
                       avg_bp=y.mean(),median_bp=y.median(),min_bp=y.min(),max_bp=y.max(),
                       monthly_bp=y.sum()/134,n_complete=h.nav_complete.sum())
                for col in ["z_end","z_high","z_low","draw_v","giveback","z_order","z_after",
                            "cash_bp","settle_bp","r_cost","b_cost","roll_mdd","buy_mdd","roll_maxloss","buy_maxloss"]:
                    r[col]=h[col].mean()
                full=h[h.nav_complete.eq(True)]
                for k in ["roll_mdd","buy_mdd","roll_maxloss","buy_maxloss"]:
                    r[k+"_complete"]=full[k].mean()
                rows.append(r)
    return pd.DataFrame(rows)


def main(out,small=False):
    day,panel,risk,c6,c7,_=load(out)
    if small:
        q=c6.query("stage=='E' and expiry=='2016-03-10'").iloc[0]
        info,w=nav(q,day,risk)
        s=240.09*.11*np.sqrt(7/365)
        v=day.loc[q.signal:q.expiry].spot
        assert abs((v.cummax()-v).max()/s-(240.21-238.44)/s)<1e-10
        assert abs((w.roll_nav.iloc[-1]-w.buy_nav.iloc[-1])*1e4-16.783062)<1e-5
        print("2016-03-10",s,(241.43-240.09)/s,(240.21-238.44)/s,info)
        return
    a,p=path_table(day,panel,c7)
    g,d=orders(a,day,risk,c6,c7)
    s=summarize(g)
    for k,b in dict(paths=a,spot_daily=p,cycles=g,nav_daily=d,conditional=s).items():
        save(b,out,k)
    print(a[a.hit].groupby(["band","depth"]).ready.agg(["size","sum"]))
    print(s[s.group.isin(["band","path","depth"])][["stage","subset","n","wins","avg_bp","median_bp","draw_v"]].round(3).to_string(index=False))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("out",type=Path)
    ap.add_argument("--small",action="store_true")
    args=ap.parse_args()
    main(args.out,args.small)
