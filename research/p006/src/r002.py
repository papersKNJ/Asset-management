"""P006 static buy-writes. Rates/returns are decimals unless labelled."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from .r001 import sha

PRIOR=Path("runs/R001")
BASE=Path("../P002_VaR/runs/R008/cycles.csv")
STRIKES=(0,2,5,8)
SEED=6002
B=5000


def save(df,out,name):
    df.to_csv(out/(name+".csv"),index=False,encoding="utf-8-sig",float_format="%.15g")


def load(root,small=False):
    files=[PRIOR/(k+".csv") for k in ("entries","legs","price_flags")]
    for line in (PRIOR/"manifest.sha256").read_text().splitlines():
        digest,name=line.split()
        if Path(name) in files:
            assert sha(name)==digest
    ent=pd.read_csv(files[0],parse_dates=["base","entry","expiry"])
    legs=pd.read_csv(files[1],parse_dates=["base","date","expiry"])
    flagged=pd.read_csv(files[2],parse_dates=["base","date"])
    inputs=[root/"data/interim"/(k+".parquet") for k in ("k200_ohlc","aux_index","rates")]
    assert sha(inputs[0])==(PRIOR/"inputs.sha256").read_text().split()[0]
    sp=pd.read_parquet(inputs[0]).close
    tr=pd.read_parquet(inputs[1])["코스피 200 TR"]
    cd=pd.read_parquet(inputs[2])["CD(91일)"].dropna()/100
    for s in (sp,tr,cd):
        assert s.index.is_unique and s.index.is_monotonic_increasing
    if small:
        ent=ent[ent.base==ent.base.min()]
        legs=legs[legs.base==ent.base.min()]
    ix=sp.loc[ent.base.min():ent.expiry.max()].index
    data=pd.DataFrame(dict(spot=sp.loc[ix],tr=tr.loc[ix],rate=cd.reindex(ix,method="ffill").shift()))
    data["rf"]=data.rate*ix.to_series().diff().dt.days/365
    data["bank"]=(1+data.rf.fillna(0)).cumprod()
    assert data.iloc[1:].notna().all().all() and (data[["spot","tr"]]>0).all().all()
    assert ent.groupby("base").m.nunique().eq(3).all()
    assert np.allclose(legs.spot,data.spot.loc[legs.date],rtol=0,atol=1e-9)
    assert ent.groupby("base").expiry.nunique().eq(1).all()
    q=legs.pivot(index=["base","m","date"],columns="leg",values=["close","k","volume"])
    q.columns=[f"{a}{b}" for a,b in q.columns]
    q["gap"]=q.close1-q.close2
    q["width"]=q.k2-q.k1
    q["violation"]=(-q.gap).clip(lower=0)+(q.gap-q.width).clip(lower=0)
    q["bad"]=q.violation>1e-9
    q["mid"]=(q.close1+q.close2)/2
    q=q.reset_index().sort_values(["base","m","date"])
    q["step"]=q.groupby(["base","m"]).cumcount()
    q=q.merge(ent[["base","m","entered"]],how="left",on=["base","m"],validate="many_to_one")
    watched=q.loc[q.entered & q.bad & (q.step==1)]
    original=flagged[flagged.stage.str.startswith("entry") & flagged.base.isin(ent.base)]
    assert set(zip(watched.date,watched.m))==set(zip(original.date,original.stage.str[-1].astype(int)))
    return data,ent,q,files+inputs+[BASE]


def panels(data,ent,q):
    pairs=q[q.step.eq(1)][["base","m","date","mid","bad","violation","close1","close2"]]
    g=ent.merge(pairs,on=["base","m"],how="left",validate="one_to_one")
    assert g.loc[g.entered,"date"].equals(g.loc[g.entered,"entry"])
    g["flag"]=g.entered & g.bad.eq(True)
    g["any_bad"]=g.groupby("base").flag.transform("any")
    g["common"]=g.groupby("base").entered.transform("all")
    g["reason"]=np.select([~g.selected,~g.entered,g.flag],["range","no_trade","warning"],default="regular")
    bench=g[g.m==5].copy()
    bench["m"]=0
    bench[["entered","flag"]]=False
    bench[["k1","k2","mid","close1","close2"]]=np.nan
    bench["reason"]="benchmark"
    g=pd.concat([bench,g]).sort_values(["m","base"]).reset_index(drop=True)
    cols=["base","entry","expiry","m","s0","k1","k2","entered","reason","flag","any_bad","common",
          "mid","close1","close2","violation"]
    g=g[cols].copy()
    for name,col in [("s1","entry"),("st","expiry")]:
        g[name]=g[col].map(data.spot)
    assert np.allclose(g.s0,g.base.map(data.spot),rtol=0,atol=1e-9)
    g["growth"]=g.expiry.map(data.bank)/g.entry.map(data.bank)
    g["days"]=(g.expiry-g.base).dt.days
    g["stock"]=g.expiry.map(data.tr)/g.base.map(data.tr)-1
    g["price"]=g.st/g.s0-1
    g["tr_resid"]=g.stock-g.price
    return g


def settle(g,scenario="base",cost=1):
    x=g.copy()
    use=x.entered.copy()
    if scenario=="skip":
        use &= ~x.flag
    elif scenario=="skip_any":
        use &= ~x.any_bad
    elif scenario=="common":
        use &= x.common
    elif scenario=="common_clean":
        use &= x.common & ~x.any_bad
    elif scenario in ("lower","higher"):
        x.loc[x.flag,"mid"]+=(-1 if scenario=="lower" else 1)*x.loc[x.flag,"violation"]/2
    else:
        assert scenario=="base"
    x["sold"]=use
    x["premium"]=(x.mid/x.s0).where(use,0.)
    x["cost"]=(cost/10000*x.s1/x.s0).where(use,0.)
    both=(x.st-x.k1).clip(lower=0)+(x.st-x.k2).clip(lower=0)
    x["payout"]=(both/(2*x.s0)).where(use,0.)
    x["interest"]=(x.premium-x.cost)*(x.growth-1)
    x["overlay"]=x.premium-x.payout-x.cost+x.interest
    x["ret"]=x.stock+x.overlay
    assert x.ret.notna().all() and x.ret.gt(-1).all()
    x["log_rel"]=np.log1p(x.ret)-np.log1p(x.stock)
    x["nav_end"]=1000*(1+x.ret).groupby(x.m).cumprod()
    x["capital"]=x.groupby("m").nav_end.shift().fillna(1000.)
    x["per_leg"]=x.capital/(2*x.s0)*use
    return x


def make_daily(data,x,q):
    blocks=[]
    paired=q.set_index(["base","m"])
    for z in x.itertuples():
        b=data.loc[z.base:z.expiry].iloc[1:].copy()
        assert b.index[0]==z.entry and b.index[-1]==z.expiry
        b["base"]=z.base
        b["m"]=z.m
        b["step"]=np.arange(1,len(b)+1)
        b["end"]=b.index==z.expiry
        b["stock_value"]=z.capital*b.tr/data.tr.at[z.base]
        b["cash"]=z.capital*(z.premium-z.cost)*b.bank/data.bank.at[z.entry]
        if z.sold:
            mq=paired.loc[(z.base,z.m)].set_index("date").reindex(b.index)
            assert mq.iloc[:-1].step.tolist()==list(range(1,len(b)))
            b["warning"]=mq.bad.eq(True)
            b["liability"]=2*z.per_leg*mq.mid
            b.loc[z.expiry,"liability"]=z.capital*z.payout
        else:
            b["liability"]=0.
            b["warning"]=False
        b["nav"]=b.stock_value+b.cash-b.liability
        assert abs(b.nav.iloc[-1]-z.nav_end)<1e-8
        assert abs(b.nav.iloc[0]-b.stock_value.iloc[0]+z.capital*z.cost)<1e-8
        blocks.append(b.reset_index())
    daily=pd.concat(blocks,ignore_index=True)
    assert not daily.duplicated(["m","date"]).any()
    return daily


def draw(nav):
    dd=nav/nav.cummax()-1
    trough=dd.idxmin()
    return 100*dd.min(),nav.loc[:trough].idxmax(),trough


def mark_stats(data,daily):
    wide=daily.pivot(index="date",columns="m",values="nav").reindex(data.index)
    wide.iloc[0]=1000.
    flags=daily.pivot(index="date",columns="m",values="warning").reindex(data.index,fill_value=False)
    # The sale price cancels on entry even if flagged.
    mark=flags & daily.pivot(index="date",columns="m",values="step").reindex(data.index).gt(1)
    rows=[]
    for mode in ("common","mask_common","own","mask_own"):
        a=wide.mask(mark) if mode.startswith("mask") else wide.copy()
        if mode.endswith("common"):
            a.loc[a.isna().any(axis=1),:]=np.nan
        for m,y in a.items():
            r=y.pct_change(fill_method=None).dropna()
            ex=r-data.rf.loc[r.index]
            dd,peak,trough=draw(y.dropna())
            rows.append(dict(mode=mode,m=m,marks=y.count(),pairs=len(r),warnings=mark[m].sum(),
                             mdd=dd,peak=peak,trough=trough,vol=r.std()*np.sqrt(252)*100,
                             sharpe=ex.mean()/ex.std()*np.sqrt(252),worst_day=r.min()*100))
    return pd.DataFrame(rows),wide


def es(arr):
    # Equal weight on the worst 5% mass, fractionally weighting the last observation.
    ordered=np.sort(arr,axis=-1)
    size=arr.shape[-1]*.05
    k=int(size)
    return -(ordered[...,:k].sum(axis=-1)+(size-k)*ordered[...,k])/size


def metrics(r,s,days):
    def capture(mask):
        num=np.where(mask,r,0).sum(axis=-1)
        den=np.where(mask,s,0).sum(axis=-1)
        result=np.divide(100*num,den,out=np.full(np.shape(den),np.nan),where=den!=0)
        return float(result) if result.ndim==0 else result
    return dict(cagr=100*np.expm1(np.log1p(r).sum(axis=-1)*365.25/days.sum(axis=-1)),
                up=capture(s>0),down=capture(s<0),es95=100*es(r))


def summary(x,name):
    rows=[]
    for m,g in x.groupby("m"):
        r=g.ret.to_numpy()
        s=g.stock.to_numpy()
        met=metrics(r,s,g.days.to_numpy())
        nav=pd.Series([1000.,*g.nav_end])
        dd,_,_=draw(nav)
        tail=g.nsmallest(7,"stock")
        worst=(tail.ret.iloc[:6].sum()+.7*tail.ret.iloc[6])/6.7
        rows.append(dict(scenario=name,m=m,n=len(g),sold=g.sold.sum(),flags=g.flag.sum(),
                         total=(g.nav_end.iloc[-1]/1000-1)*100,end=g.nav_end.iloc[-1],
                         cycle_mdd=dd,worst_stock_avg=100*worst,mean_bp=r.mean()*1e4,
                         overlay_bp=g.overlay.mean()*1e4,**met))
    return pd.DataFrame(rows)


def split(x):
    rows=[]
    for m,g in x.groupby("m"):
        for lab,p in [("all",g),("up",g[g.stock>0]),("down",g[g.stock<0]),
                      ("common",g[g.common]),("other",g[~g.common]),("entry_flag",g[g.flag])]:
            if p.empty:
                continue
            row=dict(m=m,group=lab,n=len(p),sold=p.sold.sum(),itm=(p.payout>0).sum(),
                     option_win=(p.overlay>0).sum(),option_loss=(p.overlay<0).sum(),
                     log_rel_pct=p.log_rel.sum()*100)
            for col in ["price","tr_resid","stock","premium","payout","interest","cost","overlay","ret"]:
                row[col+"_bp"]=1e4*p[col].mean()
            rows.append(row)
    return pd.DataFrame(rows)


def changes(x):
    rows=[]
    for m,g in x.groupby("m"):
        for z in g.loc[g.flag].itertuples():
            adj=z.violation/(2*z.s0)*z.growth
            y=g.days.sum()/365.25
            mult=(g.nav_end.iloc[-1]/1000)**(1/y)
            def delta(amount):
                return 1e4*mult*np.expm1(np.log1p(amount/(1+z.ret))/y)
            rows.append(dict(m=m,entry=z.entry,expiry=z.expiry,k1=z.k1,k2=z.k2,p1=z.close1,p2=z.close2,
                             amount=z.violation,mid=z.mid,stock_pct=100*z.stock,payout_bp=1e4*z.payout,
                             overlay_bp=1e4*z.overlay,half_fix_bp=1e4*adj,low_cagr_bp=delta(-adj),
                             high_cagr_bp=delta(adj),skip_cagr_bp=delta(-z.overlay)))
    return pd.DataFrame(rows)


def comparisons(x):
    r=x.pivot(index="base",columns="m",values="ret").sort_index()
    t=x[x.m.eq(0)].set_index("base").loc[r.index,"days"].to_numpy()
    n=len(r)
    real={m:metrics(r[m].values,r[0].values,t) for m in r}
    rows=[]
    for length in (6,3,12):
        rng=np.random.default_rng(SEED)
        starts=rng.integers(n,size=(B,(n+length-1)//length))
        ix=((starts[:,:,None]+np.arange(length))%n).reshape(B,-1)[:,:n]
        sims={m:metrics(r[m].values[ix],r[0].values[ix],t[ix]) for m in r}
        for hi,lo in [(5,2),(8,5),(8,2),(2,0),(5,0),(8,0)]:
            for metric in real[hi]:
                diff=sims[hi][metric]-sims[lo][metric]
                l,h=np.nanquantile(diff,[.025,.975])
                rows.append(dict(block=length,a=hi,b=lo,metric=metric,
                                 point=real[hi][metric]-real[lo][metric],lo=l,hi=h,valid=np.isfinite(diff).sum()))
    return pd.DataFrame(rows)


def impact(x):
    g=x.pivot(index="base",columns="m",values="log_rel")*100
    g["expiry"]=x[x.m.eq(0)].set_index("base").expiry
    g["common"]=x[x.m.eq(0)].set_index("base").common
    g["any_bad"]=x[x.m.eq(0)].set_index("base").any_bad
    g["year"]=g.expiry.dt.year
    for a,b in [(5,2),(8,5),(8,2)]:
        g[f"log_{a}_{b}"]=g[a]-g[b]
    return g.reset_index()


def bridge(data,x,q):
    prev=pd.read_csv(BASE,parse_dates=["start"])
    prev=prev[prev.closed & prev.id.eq("P1")].set_index("start")
    now=x[x.m.eq(5)].set_index("base")
    leg=q[q.m.eq(5)&q.step.eq(0)].set_index("base")
    old=leg.mid/now.s0*now.expiry.map(data.bank)/now.index.map(data.bank)-now.payout
    out=pd.DataFrame(dict(p002=prev.relative_pct/100,old=old,day1_zero=now.overlay+now.cost*now.growth,
                          day1_net=now.overlay,stock=now.stock))
    assert len(out)==134 and out.notna().all().all()
    assert np.allclose(out.old,out.p002,rtol=0,atol=1e-11)
    return out.reset_index(names="base")


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("root",type=Path)
    ap.add_argument("out",type=Path)
    ap.add_argument("--small",action="store_true")
    args=ap.parse_args()
    data,ent,q,paths=load(args.root,args.small)
    g=panels(data,ent,q)
    x=settle(g)
    daily=make_daily(data,x,q)
    if args.small:
        print(x[["m","premium","payout","cost","growth","interest","stock","ret","nav_end"]].to_string(index=False))
        return
    out=args.out
    out.mkdir(exist_ok=True,parents=True)
    assert len(x)==4*134 and len(data)==2734
    mark,wide=mark_stats(data,daily)
    modes=["base","lower","higher","skip","skip_any","common","common_clean"]
    tables=[summary(settle(g,mode),mode) for mode in modes]
    tables.extend(summary(settle(g,cost=c),"fee"+str(c)) for c in (0,2,5))
    perf=pd.concat(tables,ignore_index=True)
    comp=comparisons(x)
    shifts=impact(x)
    parts=split(x)
    saved=dict(cycles=x,daily=daily,nav=wide.reset_index(),performance=perf,
               mark_stats=mark,components=parts,entry_flags=changes(x),
               price_flags=q[q.entered&q.bad&q.step.ge(1)],bootstrap=comp,log_contribution=shifts,
               year_contribution=shifts.groupby("year")[[2,5,8,"log_5_2","log_8_5","log_8_2"]].sum().reset_index(),
               bridge=bridge(data,x,q))
    for name,frame in saved.items():
        save(frame,out,name)
    with (out/"inputs.sha256").open("w",encoding="utf-8") as fp:
        for p in paths:
            key="V/"+p.relative_to(args.root).as_posix() if p.is_absolute() else p.as_posix()
            print(sha(p),key,file=fp)
    print(perf[perf.scenario.eq("base")].round(5).to_string(index=False))
    print(parts[parts.group.eq("all")].round(4).to_string(index=False))


if __name__=="__main__":
    main()
