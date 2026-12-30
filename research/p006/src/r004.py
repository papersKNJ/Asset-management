"""P006/R004 static covered-call coverage study. Run in the P006 project directory."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from .r001 import sha
from .r002 import save, draw
from .r004_match import capture, mix, risk, ratio, ceiling

A=Path("runs/R001")
B=Path("runs/R002")
LEVELS=(0,25,50,75,100)
STRIKES=(2,5,8)
TARGETS=(80,85,90,95)
SCENARIOS={"base":1,"fee0":0,"fee2":2,"fee5":5,"neighbor":1,"skip":1,"common":1}


def read_inputs():
    frames,files={},[]
    for home,names in [(A,["legs","events"]),(B,["cycles","daily","performance","mark_stats","neighbors","extra_scenarios","bridge_metrics"])]:
        known={k:h for h,k in (row.split(maxsplit=1) for row in (home/"manifest.sha256").read_text().splitlines())}
        for k in names:
            f=home/(k+".csv")
            assert sha(f)==known[f.as_posix()],f
            files.append(f)
            frames[k]=pd.read_csv(f)
    a=frames["cycles"].sort_values(["m","base"])
    groups={m:g.reset_index(drop=True) for m,g in a.groupby("m")}
    z=groups[5]
    assert z.sold.all() and len(z)==134 and z.base.is_unique
    assert z.base.tolist()[1:]==z.expiry.tolist()[:-1]
    for g in groups.values():
        assert z[["base","expiry","stock"]].equals(g[["base","expiry","stock"]])
    return frames,groups,files


def ledger(g,pct,fee=1,proxy=None,enabled=None):
    """Rebuild each cycle from strikes and separate cash flows, including reinvestment."""
    b=g[["base","entry","expiry","m","s0","s1","st","k1","k2","flag","days","stock"]].copy()
    sold=g.sold if enabled is None else g.sold & enabled
    b["q_pct"]=pct
    b["active"]=sold & (pct>0)
    q=b.active.astype(float)*pct/100
    price=(g.close1+g.close2)/2
    if proxy is not None:
        price=g.entry.map(proxy).fillna(price)
    b["premium"]=(q*price/g.s0).where(b.active,0.)
    b["cost"]=q*fee/10000*g.s1/g.s0
    b["interest"]=(b.premium-b.cost)*(g.growth-1)
    payoff=((g.st-g.k1).clip(lower=0)+(g.st-g.k2).clip(lower=0))/2
    b["payout"]=(q*payoff/g.s0).where(b.active,0.)
    b["overlay"]=b.premium-b.cost+b.interest-b.payout
    b["ret"]=b.stock+b.overlay
    assert np.isfinite(b.ret).all() and b.ret.gt(-1).all()
    b["nav_end"]=1000*(1+b.ret).cumprod()
    b["capital"]=b.nav_end.shift(fill_value=1000.)
    b["per_leg"]=b.capital*q/(2*b.s0)
    return b


def tail_weights(a):
    w=np.zeros(len(a))
    order=np.argsort(a,kind="stable")
    count=len(a)*.05
    k=int(count)
    w[order[:k]]=1
    w[order[k]]=count-k
    return w


def summary(x,r,days):
    nav=np.r_[1.,(1+r).cumprod()]
    w=tail_weights(x)
    return dict(n=len(x),up_n=int((x>0).sum()),down_n=int((x<0).sum()),
                **{k:float(v) for k,v in risk(x,r).items()},
                stock_tail_loss=-100*w@r/w.sum(),worst_loss=-100*r.min(),
                loss_n=int((r<0).sum()),cagr=100*(nav[-1]**(365.25/days.sum())-1),
                avg_up_bp=1e4*r[x>0].mean(),avg_down_bp=1e4*r[x<0].mean(),
                total=100*(nav[-1]-1))


def scenarios(frames,groups):
    base=groups[5][["base","entry","expiry","days","stock"]].copy()
    rows=[]
    for name,fee in SCENARIOS.items():
        p=base.assign(scenario=name,fee_bp=fee)
        for m in STRIKES:
            g=groups[m]
            proxy=frames["neighbors"].query("m==@m").set_index("entry").proxy if name=="neighbor" else None
            enabled={"skip":~g.flag,"common":g.common}.get(name)
            b=ledger(g,100,fee,proxy,enabled)
            p[f"full{m}"]=b.ret
            p[f"sold{m}"]=b.active
            ref=frames["extra_scenarios" if name=="neighbor" else "performance"]
            expected=ref[(ref.scenario==name)&(ref.m==m)].iloc[0]
            assert expected.sold==b.active.sum()
            met=summary(b.stock.to_numpy(),b.ret.to_numpy(),b.days)
            for field in ["up","down","cagr","es95","cycle_mdd"]:
                assert abs(met[field]-expected[field])<1e-9,(name,m,field)
        rows.append(p)
    return pd.concat(rows,ignore_index=True)


def daily_inputs(frames,groups):
    days=frames["daily"]
    both=days[days.m==5].sort_values("date").merge(groups[5][["base","capital","s0","entry","stock"]],
                on="base",validate="m:1")
    leg=frames["legs"].query("m==5 and step>0")
    quote=leg.pivot(index="date",columns="leg",values="close").mean(axis=1,skipna=False)
    both["price"]=both.date.map(quote)
    both["stock_norm"]=both.stock_value/both.capital
    both["mark"]=both.price/both.s0
    both.loc[both.end,"mark"]=both.base.map(groups[5].set_index("base").payout)
    np.testing.assert_allclose(both.mark,both.liability/both.capital,rtol=0,atol=1e-11)
    both["bank_norm"]=both.bank/both.groupby("base").bank.transform("first")
    both["common"]=both.date.map(days.groupby("date").nav.count().eq(4))
    both["clean"]=~(both.warning & both.step.gt(1))
    both["obs"]=both.mark.notna()
    assert both.date.is_unique and len(both)==2733
    return both


def daily_nav(d,b):
    by=b.set_index("base")
    c=d.base.map(by.capital)
    cash=d.base.map(by.premium-by.cost)*d.bank_norm
    liability=(d.mark*d.base.map(by.q_pct)/100).where(d.base.map(by.active),0.)
    nav=c*(d.stock_norm+cash-liability)
    np.testing.assert_allclose(nav[d.end],b.nav_end,atol=1e-8,rtol=0)
    np.testing.assert_allclose(nav[d.step==1],b.capital.to_numpy()*(d.loc[d.step==1,"stock_norm"].to_numpy()-b.cost.to_numpy()),atol=1e-8,rtol=0)
    return np.r_[1000.,nav]


def path_stats(d,b,events=None):
    dates=[b.base.iloc[0],*d.date]
    y=pd.Series(daily_nav(d,b),index=dates)
    masks={"pair":d.obs,"clean":d.obs & d.clean,"r002":d.common}
    out={}
    for name,ok in masks.items():
        vals=y[np.r_[True,ok]]
        assert vals.notna().all()
        mdd,peak,trough=draw(vals)
        out.update({name+"_marks":len(vals),name+"_mdd":mdd,name+"_peak":peak,name+"_trough":trough})
    hits=[]
    if events is not None:
        for e in events[events.signal.notna()].itertuples():
            seg=y.loc[e.signal:e.expiry]
            valid=d[(d.date>=e.signal)&(d.date<=e.expiry)].obs
            obs=seg.where(valid.to_numpy())
            loss=100*(1-obs/obs.iloc[0])
            hits.append(dict(base=e.base,signal=e.signal,expiry=e.expiry,q_pct=b.q_pct.iat[0],
                            observations=obs.count(),expected=len(seg),complete=obs.notna().all(),
                            max_loss_pct=loss.max(),trough=loss.idxmax() if loss.notna().any() else None))
    return out,y,hits


def matched_table(panel,targets):
    x=panel.stock.to_numpy()
    policies={m:panel[f"full{m}"].to_numpy() for m in STRIKES}
    rows=[]
    for t in targets:
        best=ceiling(x,policies,t)
        for m,h in policies.items():
            q=float(ratio(capture(x,h)[1],t))
            values={} if not np.isfinite(q) else summary(x,mix(x,h,q),panel.days)
            rows.append(dict(scenario=panel.scenario.iat[0],target_down=t,m=m,feasible=np.isfinite(q),
                             q_pct=100*q,**values,**best))
    return pd.DataFrame(rows)


def main(out,small=False):
    frames,groups,files=read_inputs()
    g=groups[5]
    if small:
        b=ledger(g.iloc[:1],50)
        print(b[["base","s0","s1","entry","premium","interest","cost","payout","ret","nav_end"]].T)
        hand=g.stock.iat[0]+(.19-.0001*235.37)*g.growth.iat[0]/(2*237.32)
        assert abs(b.ret.iat[0]-hand)<1e-14
        return
    out.mkdir(exist_ok=True,parents=True)
    d=daily_inputs(frames,groups)
    scen=scenarios(frames,groups)
    x=g.stock.to_numpy()
    key,grid,paths,events,tails=[],[],{},[],[]
    h=g.ret.to_numpy()
    for pct in LEVELS:
        b=ledger(g,pct)
        np.testing.assert_allclose(b.ret,mix(x,h,pct/100),atol=1e-12,rtol=0)
        key.append(b)
    for pct in range(101):
        b=ledger(g,pct)
        r=b.ret.to_numpy()
        np.testing.assert_allclose(r,mix(x,h,pct/100),atol=1e-12,rtol=0)
        info,y,ev=path_stats(d,b,frames["events"] if pct in LEVELS else None)
        grid.append(dict(q_pct=pct,**summary(x,r,b.days),**info))
        if pct in LEVELS:
            paths[f"nav{pct}"]=y
            events.extend(ev)
            w=tail_weights(r)
            wt=tail_weights(x)
            part=b.assign(weight=w,stock_weight=wt)
            tails.append(part[(w>0)|(wt>0)])
    grid=pd.DataFrame(grid)
    for k in ("up","down"):
        np.testing.assert_allclose(grid[k],np.linspace(100,grid[k].iat[-1],101),rtol=0,atol=1e-10)
    for pct,m in [(0,0),(100,5)]:
        old=frames["mark_stats"].query("mode=='common' and m==@m").iloc[0]
        assert abs(grid.loc[pct,"r002_mdd"]-old.mdd)<1e-10
        assert grid.loc[pct,"r002_marks"]==old.marks
    nav=pd.DataFrame(paths).rename_axis("date").reset_index()
    nav["pair"]=np.r_[True,d.obs]
    nav["clean"]=np.r_[True,d.obs & d.clean]
    nav["r002"]=np.r_[True,d.common]
    checks,targets=[],[]
    for name,p in scen.groupby("scenario",sort=False):
        for pct in LEVELS:
            r=mix(x,p.full5.to_numpy(),pct/100)
            checks.append(dict(scenario=name,q_pct=pct,sales=int(p.sold5.sum()) if pct else 0,**summary(x,r,p.days)))
        tt=list(TARGETS)
        if name=="base":
            tt=sorted(set(tt+list(range(70,101))+[float(capture(x,p[f"full{m}"].to_numpy())[1]) for m in STRIKES]))
        mat=matched_table(p,tt)
        if name=="base":
            for i,z in mat[(mat.m==5)&mat.feasible].iterrows():
                vals,_,_=path_stats(d,ledger(g,z.q_pct))
                mat.loc[i,"pair_mdd"]=vals["pair_mdd"]
        targets.append(mat)
    outputs=dict(cycles=pd.concat(key),grid=grid,summary=grid[grid.q_pct.isin(LEVELS)],
                 daily=nav,tails=pd.concat(tails),post_signal=pd.DataFrame(events),
                 scenarios=scen,sensitivity=pd.DataFrame(checks),targets=pd.concat(targets))
    for k,frame in outputs.items():
        save(frame,out,k)
    (out/"inputs.sha256").write_text("".join(sha(f)+"  "+f.as_posix()+"\n" for f in files),encoding="utf8")
    print(outputs["summary"][["q_pct","up","down","es95","stock_tail_loss","cycle_mdd","pair_mdd","cagr"]].round(5).to_string(index=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    parser.add_argument("--small",action="store_true")
    args=parser.parse_args()
    main(args.out,args.small)
