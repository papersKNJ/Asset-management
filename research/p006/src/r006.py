"""P006/R006. Fixed-size portfolios after same-delta replacement vs partial buyback."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from .r001 import sha
from .r002 import save
from .r003 import call

STAGES=("E","L")
SHOCKS={"up1":.01,"up2":.02,"dn1":-.01,"dn2":-.02}
POLICIES=("H","roll","buy","roll5","prior","half")


def inputs():
    paths=[]
    data={}
    for n,names in {1:["orders"],2:["daily","cycles"],3:["panel"],5:["cycles","scenario_cycles"]}.items():
        d=Path(f"runs/R{n:03d}")
        known={k:h for h,k in (s.split(maxsplit=1) for s in (d/"manifest.sha256").read_text().splitlines())}
        for name in names:
            f=d/(name+".csv")
            assert known[f.as_posix()]==sha(f)
            data["static_cycles" if n==2 and name=="cycles" else name]=pd.read_csv(f)
            paths.append(f)
        if n==3:
            assert known["src/r003.py"]==sha("src/r003.py")
    data["daily"]=data["daily"].query("m==5").sort_values("date").set_index("date")
    return data,paths


def greeks(a,s0,z):
    """Signed short-option contribution for 100% sale. Spot denominator=TR holding."""
    s=a.spot.to_numpy()
    t=a.dte.to_numpy()/365
    rate=a.rate.to_numpy()
    valid=a.iv_ok.to_numpy() & (z>0) & np.isfinite(z)
    denom=(a.stock_value/a.capital).to_numpy()*s0
    # All contract quantities are set at the original base spot, not resized on the order day.
    out={}
    rem=(pd.to_datetime(a.expiry)-pd.to_datetime(a.next_date)).dt.days.to_numpy()/365
    for i in ("1","2"):
        k=a["k"+i].to_numpy()
        v=np.where(valid,a["iv"+i].to_numpy()/100,np.nan)
        p,d,g=call(s,k,v,t,rate,z)
        vals=dict(cut=d*s/denom,G=-g*s*s/denom,vega_bp=-100*g*s*s*v*t/denom)
        for name,h in SHOCKS.items():
            ph,dh,_=call(s*(1+h),k,v,t,rate,z)
            vals[name+"_dE_pp"]=-100*(dh-d)*s/denom
            vals[name+"_option_bp"]=-(ph-p)*1e4/denom
        stressed=call(s*.98,k,v+.03,rem,rate,z**(rem/t))[0]
        vals["stress_option_bp"]=(stressed-p)*1e4/denom
        for key,value in vals.items():
            out[key]=out.get(key,0)+np.where(valid,value/2,np.nan)
    return pd.DataFrame(out,index=a.index)


def risk_panel(data,carry="base"):
    a=data["panel"]
    f=a[a.m==5].set_index("date").sort_index()
    n=a[a.m==8].set_index("date").sort_index()
    assert f.index.equals(n.index) and f.base.equals(n.base)
    s0=f.base.map(data["cycles"].query("stage=='E'").set_index("base").s0).to_numpy()
    z={"base":f.z.to_numpy(),"zero":np.ones(len(f)),
       "ex6":(f.ex6_prepaid/f.spot).to_numpy()}[carry]
    table=f[["base","spot","expiry","dte","step","bank","F","mad_bp"]].copy()
    for label,w in [("old",f),("new",n)]:
        g=greeks(w,s0,z)
        table=table.join(g.add_prefix(label+"_"))
        table[label+"_price"]=(w.close1+w.close2)/2
        table[label+"_iv"]=((w.iv1+w.iv2)/2).where(w.iv_ok)
        if carry=="base":
            take=w.sold & w.valid
            np.testing.assert_allclose(g.loc[take,"cut"],1-w.loc[take,"E"],atol=1e-11,rtol=0)
            np.testing.assert_allclose(g.loc[take,"G"],w.loc[take,"G"],atol=1e-10,rtol=0)
    raw=table.new_cut/table.old_cut.where(table.old_cut>0)
    table["keep_raw"]=raw
    table["keep"]=raw.where(raw.between(0,1))
    return table


def option_terms(x,frac,fee):
    """Buy back frac of the two old calls, preserving the remaining short contracts."""
    debit=(frac*x.buy_pt/x.s0).where(frac>0,0.)
    cost=(frac*fee*x.order_spot/x.s0).where(frac>0,0.)
    outlay=(debit+cost)*x.bank_to_end
    gain=frac*x.pay5-outlay
    return debit,cost,outlay,gain


def build(data,p,stage,fee_bp=1,screen="base"):
    scen="base" if fee_bp==1 else f"fee{fee_bp}"
    x=data["scenario_cycles"].query("scenario==@scen and stage==@stage").copy().reset_index(drop=True)
    o=data["orders"].query("stage==@stage").set_index("base")
    x["old_ok"]=x.base.map(o.old_ok).eq(True)
    x["iv_all"]=x.base.map(o.iv_all).eq(True)
    x["bank_to_end"]=(x.expiry.map(data["daily"].bank)/x.order_date.map(data["daily"].bank)).fillna(1.)
    x["keep_t"]=x.signal.map(p.keep).where(x.scheduled)
    x["raw_ratio"]=x.order_date.map(p.keep_raw)
    x["keep"]=x.order_date.map(p.keep)
    x["matched"]=x.executed & x.keep.notna()
    if screen=="clean":
        x["matched"] &= ~x.roll_flag.eq(True)
    if screen=="min100":
        x["matched"] &= ~x.roll_flag.eq(True)&x.min_vol.ge(100)
    x["match_status"]=np.select([~x.scheduled,~x.executed,~x.iv_all,x.raw_ratio.isna(),x.keep.isna(),~x.matched],
        [x.status,"no_trade","missing_iv","no_ratio","outside","screen"],default="matched")
    x["prior_done"]=x.scheduled&x.old_ok&x.keep_t.notna()
    x["half_done"]=x.scheduled&x.old_ok
    x["H"]=x.full5
    x["roll5"]=x.ret
    x["roll"]=x.H+x.net_add.where(x.matched,0.)
    fee=fee_bp/1e4
    for name,frac in [("buy",(1-x.keep).where(x.matched,0.)),
                      ("prior",(1-x.keep_t).where(x.prior_done,0.)),("half",.5*x.half_done)]:
        debit,cost,cash,gain=option_terms(x,frac,fee)
        x[name+"_frac"]=frac
        x[name+"_debit"]=debit
        x[name+"_cost"]=cost
        x[name+"_fv"]=cash
        x[name]=x.H+gain
    x["gap_bp"]=1e4*(x.roll-x.buy)
    x["prior_gap_bp"]=1e4*(x.roll5-x.prior)
    x["cash_adv_bp"]=1e4*(x.buy_fv-x.total_debit_fv.where(x.matched,0.))
    x["payout_adv_bp"]=1e4*((1-x.buy_frac)*x.pay5-x.pay_final).where(x.matched,0.)
    np.testing.assert_allclose(x.gap_bp,x.cash_adv_bp+x.payout_adv_bp,atol=1e-9,rtol=0)
    x["end_move_pct"]=100*(x.st/x.order_spot-1)
    x["reversal"]=x.st<x.order_spot
    x["already_below"]=x.order_spot<x.barrier
    x["screen"]=screen
    assert len(x)==134 and x[list(POLICIES)].notna().all().all()
    return x


def exposures(x,p,when):
    """For each clock, re-match only at that clock. The previously fixed size is separate."""
    y=x[x.scheduled].copy().reset_index(drop=True)
    day=y[when]
    z=p.loc[day].reset_index(drop=True)
    valid=z.keep.notna().to_numpy()
    if when=="order_date":
        valid=valid & y.matched.to_numpy()
    f=z.keep
    out=pd.DataFrame(dict(base=y.base,stage=y.stage,when=when,date=day,dte=z.dte,
        spot=z.spot,old_iv=z.old_iv,new_iv=z.new_iv,valid=valid,
        keep=f,keep_t=y.keep_t,raw_ratio=z.keep_raw,mad_bp=z.mad_bp))
    for name,leg,fraction in [("H","old",1.),("roll","new",1.),("buy","old",f),("prior","old",y.keep_t)]:
        out[name+"_E"]=100*(1-fraction*z[leg+"_cut"])
        out[name+"_G"]=fraction*z[leg+"_G"]
        out[name+"_vega_bp"]=fraction*z[leg+"_vega_bp"]
        out[name+"_stress_bp"]=200+fraction*z[leg+"_stress_option_bp"]
        for key,h in SHOCKS.items():
            out[name+"_"+key+"_E"]=out[name+"_E"]+fraction*z[leg+"_"+key+"_dE_pp"]
            out[name+"_"+key+"_bp"]=1e4*h+fraction*z[leg+"_"+key+"_option_bp"]
    out["recovery_pp"]=out.roll_E-out.H_E
    out["prior_error_pp"]=out.prior_E-out.roll_E
    out["extra_gamma_bp"]=-.5*(out.roll_G-out.buy_G)
    out["gamma_diff"]=out.roll_G-out.buy_G
    np.testing.assert_allclose(out.loc[valid,"roll_E"],out.loc[valid,"buy_E"],atol=1e-10,rtol=0)
    return out


def main(out,small=False):
    data,files=inputs()
    p=risk_panel(data)
    if small:
        x=build(data,p,"E")
        t=exposures(x,p,"order_date")
        a=t.iloc[0]
        assert a.date=="2016-03-04" and abs(a.keep-(.270937+.081569)/(.726183+.524255))<2e-6
        print(a[["date","keep","H_E","roll_E","buy_E","roll_G","buy_G"]].to_string())
        return
    out.mkdir(exist_ok=True,parents=True)
    runs=[]
    risk=[]
    extras=[]
    for carry in ["base","zero","ex6"]:
        z=p if carry=="base" else risk_panel(data,carry)
        for stage in STAGES:
            x=build(data,z,stage)
            if carry=="base":
                runs.append(x)
                for k in ("signal","order_date"):
                    risk.append(exposures(x,z,k))
            for fee,screen in ([(1,"base"),(0,"base"),(2,"base"),(5,"base"),(1,"clean"),(1,"min100")] if carry=="base" else [(1,"base")]):
                a=build(data,z,stage,fee,screen)
                stats=exposures(a,z,"order_date")
                a["gamma_diff"]=a.base.map(stats.set_index("base").gamma_diff).where(a.matched)
                extras.append(a.assign(carry=carry))
    c=pd.concat(runs,ignore_index=True)
    d=pd.concat(risk,ignore_index=True)
    save(c,out,"cycles")
    save(d,out,"exposures")
    save(pd.concat(extras,ignore_index=True),out,"scenario_cycles")
    save(p.reset_index(),out,"unit_risk")
    (out/"inputs.sha256").write_text("".join(sha(f)+"  "+f.as_posix()+"\n" for f in files),encoding="utf8")
    print(c.groupby(["stage","match_status"]).size())
    print(d[d.valid].groupby(["stage","when"])[["keep","H_E","roll_E","roll_G","buy_G","prior_error_pp"]].mean())


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("out",type=Path)
    ap.add_argument("--small",action="store_true")
    args=ap.parse_args()
    main(args.out,args.small)
