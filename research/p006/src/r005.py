"""P006/R005. Scheduled two-leg buyback and two-leg replacement on the original notional."""
from pathlib import Path
import argparse
import pandas as pd
import numpy as np
from .r001 import sha
from .r002 import save
from .r004_match import compare, ceiling

SCENARIOS=("base","fee0","fee2","fee5","neighbor","skip","common","clean","min100","fund100")
STAGES=("E","L")


def load():
    refs={1:["legs","events","orders","price_flags"],2:["cycles","daily","neighbors"],4:["scenarios"]}
    data={}
    used=[]
    for run,files in refs.items():
        home=Path(f"runs/R{run:03d}")
        checks={p:h for h,p in (s.split(maxsplit=1) for s in (home/"manifest.sha256").read_text().splitlines())}
        for name in files:
            path=home/(name+".csv")
            assert sha(path)==checks[path.as_posix()],name
            data[name]=pd.read_csv(path)
            used.append(path)
    assert sha("src/r004_match.py")==checks["src/r004_match.py"]
    a=data["daily"].query("m==5").sort_values("date").reset_index(drop=True)
    assert a.date.is_unique and len(a)==2733
    dt=pd.to_datetime(a.date).diff().dt.days
    a["borrow"]=(1+(a.rate+.01)*dt.fillna(0)/365).cumprod()
    data["calendar"]=a.set_index("date")
    return data,used


def panel(data,scenario):
    tag=scenario if scenario in ("neighbor","skip","common","fee0","fee2","fee5") else "base"
    p=data["scenarios"].query("scenario==@tag").copy().reset_index(drop=True)
    p["scenario"]=scenario
    assert len(p)==134 and p.base.is_unique and p.base.is_monotonic_increasing
    if scenario=="fund100":
        # The charge applies only to negative residual balances, from entry or roll onwards.
        for m in (2,5,8):
            b=data["cycles"].query("m==@m").sort_values("base").reset_index(drop=True)
            bank=data["calendar"].borrow
            neg=(b.premium-b.cost).clip(upper=0)
            p[f"full{m}"]+=neg*(b.expiry.map(bank)/b.entry.map(bank)-b.growth)
    return p


def payoff(s,k1,k2):
    return ((s-k1).clip(lower=0)+(s-k2).clip(lower=0))/2


def candidate(data,p,stage):
    scenario=p.scenario.iat[0]
    h=data["cycles"].query("m==5")
    events=data["events"][["base","signal","status","barrier","new1","new2","outcome"]]
    o=data["orders"].query("stage==@stage").copy()
    flags=data["price_flags"].query("stage==@stage")
    o["roll_flag"]=o.date.isin(flags.date)
    o["buy_pt"]=(o.old1_close+o.old2_close)/2
    o["sell_pt"]=(o.new1_close+o.new2_close)/2
    for col,k in [("old1","k1"),("old2","k2"),("new1","new1"),("new2","new2")]:
        assert o[col+"_k"].eq(o.base.map(data["events"].set_index("base")[k])).all()
    o=o[["base","date","spot","all_ok","roll_flag","min_vol","buy_pt","sell_pt","net_debit_pt"]]
    o=o.rename(columns={"date":"order_date","spot":"order_spot"})
    b=p[["scenario","fee_bp","base","entry","expiry","stock","full5","sold5"]].merge(
        h[["base","s0","s1","st","k1","k2","mid","flag","growth"]],on="base",validate="1:1")
    b=b.merge(events,on="base",validate="1:1").merge(o,on="base",how="left",validate="1:1")
    b["stage"]=stage
    scheduled=b.status.eq("scheduled")&b.sold5
    ok=b.all_ok.eq(True)
    b["executed"]=scheduled&ok
    b["reason"]=np.select([~b.sold5,~scheduled,~ok],["stock",b.status,"no_trade"],default="roll")
    if scenario in ("clean","min100"):
        reject=b.executed & b.roll_flag.eq(True)
        b.loc[reject,"reason"]="price_flag"
        b.loc[reject,"executed"]=False
        if scenario=="min100":
            reject=b.executed & (b.min_vol<100)
            b.loc[reject,"reason"]="volume"
            b.loc[reject,"executed"]=False
    b["scheduled"]=scheduled
    done=b.executed
    if scenario=="neighbor":
        proxy=data["neighbors"].query("m==5").set_index("entry").proxy
        b["mid"]=b.entry.map(proxy).fillna(b.mid)
    b["premium"]=(b.mid/b.s0).where(b.sold5,0.)
    fee=b.fee_bp/10000
    b["entry_cost"]=(fee*b.s1/b.s0).where(b.sold5,0.)
    b["pay5"]=(payoff(b.st,b.k1,b.k2)/b.s0).where(b.sold5,0.)
    b["pay_final"]=b.pay5.where(~done,payoff(b.st,b.new1,b.new2)/b.s0)
    b["saved"]=b.pay5-b.pay_final
    b["debit"]=((b.buy_pt-b.sell_pt)/b.s0).where(done,0.)
    b["roll_cost"]=(2*fee*b.order_spot/b.s0).where(done,0.)
    cal=data["calendar"]
    b["roll_growth"]=(b.expiry.map(cal.bank)/b.order_date.map(cal.bank)).where(done,1.)
    b["roll_cost_fv"]=b.roll_cost*b.roll_growth
    b["debit_fv"]=b.debit*b.roll_growth
    b["cash_after"]=(b.premium-b.entry_cost)*b.growth/b.roll_growth-b.debit-b.roll_cost
    b["fund_extra"]=0.
    if scenario=="fund100":
        assert (b.premium>=b.entry_cost).all()
        loan=(b.expiry.map(cal.borrow)/b.order_date.map(cal.borrow)).where(done,1.)
        b["fund_extra"]=(-b.cash_after).clip(lower=0)*(loan-b.roll_growth)
    b["total_debit_fv"]=b.debit_fv+b.roll_cost_fv+b.fund_extra
    b["net_add"]=b.saved-b.total_debit_fv
    b["ret"]=b.stock+b.cash_after*b.roll_growth-b.fund_extra-b.pay_final
    np.testing.assert_allclose(b.ret,b.full5+b.net_add,atol=1e-11,rtol=0)
    b["ret"]=b.full5+b.net_add
    b["nav_end"]=1000*(1+b.ret).cumprod()
    b["capital"]=b.nav_end.shift(fill_value=1000.)
    b["units_leg"]=b.capital*b.sold5/(2*b.s0)
    b["end_zone"]=np.select([~done,b.st<=b.k1,b.st>=b.new2],
                            ["no_roll","below_old","above_new"],default="between")
    assert b.ret.gt(-1).all() and (b.saved>=-1e-13).all()
    assert b.loc[~done,"net_add"].eq(0).all()
    assert b.loc[done,"net_debit_pt"].notna().all()
    np.testing.assert_allclose((b.debit*b.s0)[done],b.net_debit_pt[done],atol=1e-9,rtol=0)
    return b


def row(p,b):
    x=p.stock.to_numpy()
    h=p.full5.to_numpy()
    r=b.ret.to_numpy()
    z=compare(x,h,r)
    best=ceiling(x,{m:p[f"full{m}"].to_numpy() for m in (2,5,8)},float(z["policy_down"]))
    return dict(stage=b.stage.iat[0],scenario=b.scenario.iat[0],fee_bp=b.fee_bp.iat[0],
                n=len(b),initial=int(b.sold5.sum()),scheduled=int(b.scheduled.sum()),executed=int(b.executed.sum()),
                wins=int((b.net_add>0).sum()),rolled_down=int((b.executed & b.stock.lt(0)).sum()),
                add_bp=1e4*b.net_add.mean(),cost_bp=1e4*b.roll_cost_fv.mean(),
                avg_order_bp=1e4*b.loc[b.executed,"net_add"].mean(),
                **{key:float(value) for key,value in z.items()},**best)


def main(out,small=False):
    data,paths=load()
    if small:
        p=panel(data,"base").query("base=='2016-02-11'").copy()
        for stage,debit,s in [("E",2.155,239.74),("L",1.25,238.44)]:
            b=candidate(data,p,stage).iloc[0]
            # S_T=241.43. Old strikes 237.5 / 240, new calls expire OTM.
            hand=(2.68-(debit+.0002*s)*b.roll_growth)/226.70
            assert b.executed and abs(hand-b.net_add)<1e-12
            print(stage,b.order_date,b.roll_growth,hand*1e4,"bp")
        return
    out.mkdir(exist_ok=True,parents=True)
    rows,books=[],[]
    for scenario in SCENARIOS:
        p=panel(data,scenario)
        for stage in STAGES:
            b=candidate(data,p,stage)
            rows.append(row(p,b))
            books.append(b)
    allbooks=pd.concat(books,ignore_index=True)
    summary=pd.DataFrame(rows)
    base=allbooks.query("scenario=='base'")
    assert len(base)==268 and base.groupby("stage").executed.sum().tolist()==[23,24]
    for frame,key in [(base,"cycles"),(allbooks,"scenario_cycles"),(summary,"sensitivity"),
                      (base[base.scheduled].sort_values(["base","stage"]),"orders")]:
        save(frame,out,key)
    (out/"inputs.sha256").write_text("".join(sha(f)+"  "+f.as_posix()+"\n" for f in paths),encoding="utf8")
    print(summary[["stage","scenario","executed","rolled_down","add_bp","policy_up","policy_down","q_pct","up","G_pp","policy_es95","es95","extra_es_bp"]].round(5).to_string(index=False))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("out",type=Path)
    ap.add_argument("--small",action="store_true")
    args=ap.parse_args()
    main(args.out,args.small)
