"""P006/R003. Same-expiry forwards and spot sensitivities for R002 portfolios."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.special import ndtr
from .r001 import sha
from .r002 import save

A=Path("runs/R001")
B=Path("runs/R002")
REF=Path("../P002_VaR/runs/R011")
KEY=["base","m"]


def call(s,k,v,t,r,z):
    """Black spot risk with z=discounted forward/spot fixed. v decimal, t years."""
    w=v*np.sqrt(t)
    d1=(np.log(s*z/k)+r*t)/np.where(t>0,w,1.)+w/2
    delta=z*ndtr(d1)
    gamma=z*np.exp(-.5*d1*d1)/(s*np.where(t>0,w,np.nan)*np.sqrt(2*np.pi))
    price=s*delta-k*np.exp(-r*t)*ndtr(d1-w)
    return np.where(t>0,price,np.maximum(s-k,0.)),np.where(t>0,delta,np.nan),gamma


def anchors(chain,days,exclude):
    c=chain.merge(days[["date","expiry","spot","rate","dte"]],on=["date","expiry"],validate="m:1")
    c["dist"]=(c.strike/c.spot-1).abs()
    c=c[c.dist<=.03]
    c=c.merge(exclude[["date","strike"]].drop_duplicates().assign(held=True),how="left",on=["date","strike"])
    c=c[c.held.isna()]
    j=c[c.cp=="C"].merge(c.loc[c.cp=="P",["date","strike","volume","close"]],on=["date","strike"],
                        suffixes=("_c","_p"),validate="1:1")
    j["minvol"]=j[["volume_c","volume_p"]].min(axis=1)
    j=j.sort_values(["date","dist","minvol","strike"],ascending=[True,True,False,True])
    j=j.groupby("date").head(5).copy()
    j["prepaid"]=j.close_c-j.close_p+j.strike*np.exp(-j.rate*j.dte/365)
    j["deviation"]=(j.prepaid-j.groupby("date").prepaid.transform("median")).abs()
    tbl=j.groupby("date").agg(pairs=("strike","size"),prepaid=("prepaid","median"),mad=("deviation","median"))
    tbl.loc[tbl.pairs<3,"prepaid"]=np.nan
    return j,tbl


def inputs(root,small=False):
    opt=root/"data/interim/k200_options.parquet"
    used=[A/"legs.csv",A/"events.csv",B/"cycles.csv",B/"daily.csv",opt]
    for f in [A,B]:
        hashes={p:h for h,p in (line.split() for line in (f/"manifest.sha256").read_text().splitlines())}
        for path in used[:4]:
            if path.parent==f:
                assert sha(path)==hashes[path.as_posix()]
    assert sha(opt)==(A/"inputs.sha256").read_text().splitlines()[1].split()[0]
    book=pd.read_csv(B/"daily.csv",parse_dates=["base","date"])
    cyc=pd.read_csv(B/"cycles.csv",parse_dates=["base","expiry","entry"])
    leg=pd.read_csv(A/"legs.csv",parse_dates=["base","date","expiry"])
    events=pd.read_csv(A/"events.csv",parse_dates=["base","signal"])
    book=book[book.m.ne(0)]
    if small:
        book=book[book.base==book.base.min()]
    book=book.merge(cyc[KEY+["expiry","entry","capital","per_leg","sold","common","flag","k1","k2","reason"]],
                    on=KEY,validate="m:1").sort_values(KEY+["date"]).reset_index(drop=True)
    book["next_date"]=book.groupby(KEY).date.shift(-1)
    book["next_spot"]=book.groupby(KEY).spot.shift(-1)
    book=book[~book.end].copy()
    book["dte"]=(book.expiry-book.date).dt.days
    book["ttm"]=book.dte/365
    book["left"]=book.groupby(KEY).cumcount(ascending=False)+1
    assert book.dte.gt(0).all() and book.next_date.le(book.expiry).all()
    days=book[book.m==5].copy()
    leg=leg[(leg.step>0)&leg.date.isin(days.date)]
    assert leg.strike.eq(leg.k).all()
    for n in (1,2):
        cols=["iv","iv_valid","volume","close","isu_cd"]
        sub=leg[leg.leg==n][KEY+["date"]+cols].rename(columns={col:f"{col}{n}" for col in cols})
        book=book.merge(sub,on=KEY+["date"],how="left",validate="1:1")
    chain=pd.read_parquet(opt,columns=["date","expiry","cp","strike","close","volume"],
            filters=[("kind","=","monthly"),("date",">=",book.date.min()),("date","<=",book.date.max()),
                     ("expiry","<=",book.expiry.max()),("volume",">",0.),("close",">",0.)])
    j,tbl=anchors(chain,days,leg[leg.m.eq(5)])
    _,alt=anchors(chain,days,leg)
    book=book.join(tbl,on="date").join(alt.add_prefix("ex6_"),on="date")
    book["z"]=book.prepaid/book.spot
    book["F"]=book.prepaid*np.exp(book.rate*book.ttm)
    book["mad_bp"]=10000*book.mad/book.spot
    book["otm"]=100*((book.k1+book.k2)/(2*book.spot)-1)
    book["iv_ok"]=book.iv_valid1.eq(True)&book.iv_valid2.eq(True)
    book["iv_pct"]=((book.iv1+book.iv2)/2).where(book.sold&book.iv_ok)
    book["valid"]=~book.sold | (book.iv_ok & book.z.gt(0))
    book["status"]=np.select([~book.sold,book.close1.isna()|book.close2.isna(),~book.iv_ok,~book.z.gt(0)],
                             ["stock","no_close","no_iv","no_forward"],default="ok")
    book=book.merge(events[["base","signal"]],on="base",how="left",validate="m:1")
    offset=book.step.where(book.date==book.signal).groupby(book.base).transform("max")
    book["event_time"]=book.step-offset
    return book,j,used


def exposure(a,z=None,s_move=0.,days=None,iv_shift=0.,vol=None,details=False):
    s=a.spot.to_numpy()*(1+s_move)
    r=a.rate.to_numpy()
    if z is None:
        z=a.z.to_numpy()
    t=a.ttm.to_numpy() if days is None else np.asarray(days)/365
    unit=a.per_leg.to_numpy()
    value=a.stock_value.to_numpy()*(1+s_move)
    total_delta=value/s
    total_gamma=np.zeros(len(s))
    liability=np.zeros(len(s))
    for i in (1,2):
        k=a[f"k{i}"].to_numpy()
        sigma=a[f"iv{i}"].to_numpy()/100 if vol is None else vol
        p,d,g=call(s,k,sigma+iv_shift,t,r,z)
        good=a.sold.to_numpy() & a.iv_ok.to_numpy()
        p,d,g=[np.where(good,v,np.nan) for v in [p,d,g]]
        if details:
            a[f"theory{i}"],a[f"delta{i}"],a[f"gamma{i}"]=p,d,g
        total_delta-=np.where(unit>0,unit*d,0.)
        total_gamma-=np.where(unit>0,unit*g,0.)
        liability+=np.where(unit>0,unit*p,0.)
    if details:
        a["delta_net"]=total_delta
        a["gamma_net"]=total_gamma
        a["theory_liability"]=liability
        a["cover"]=2*unit*s/value
    return total_delta*s/value,total_gamma*s*s/value,liability


def compute(a):
    a=a.copy()
    a["E"],a["G"],_=exposure(a,details=True)
    a["E_nav"]=a.E*a.stock_value/a.nav
    a["gamma_loss_bp"]=-.5*a.G
    a["gamma_loss_nav_bp"]=a.gamma_loss_bp*a.stock_value/a.nav
    a["price_gap_bp"]=(a.theory_liability-a.liability)/a.stock_value*1e4
    for name,z in [("no_div",1.),("ex6",a.ex6_prepaid.to_numpy()/a.spot.to_numpy())]:
        a[name+"_E"],a[name+"_G"],_=exposure(a,z=z)
    for move in (-2,-1,1,2):
        tag=("up" if move>0 else "dn")+str(abs(move))
        e,g,l=exposure(a,s_move=move/100)
        a[tag+"_dE_pp"]=(e-a.E)*100
        a[tag+"_pnl_bp"]=100*move-(l-a.theory_liability)/a.stock_value*1e4
    # Next trading day, fixed carry rate over remaining calendar time.
    rem=(a.expiry-a.next_date).dt.days
    z=a.z.to_numpy()**(rem/a.dte).to_numpy()
    _,_,l=exposure(a,z=z,s_move=-.02,days=rem,iv_shift=.03)
    a["stress_loss_bp"]=200+(l-a.theory_liability)/a.stock_value*1e4
    a["low"]=(a.E<.5).astype(float).where(a.valid)
    a["common_valid"]=a.valid.groupby(a.date).transform("all")
    a["no_warn"]=~a.warning.groupby(a.date).transform("any")
    a["entry_E"]=a.E.where(a.step==1).groupby([a.base,a.m]).transform("max")
    a["timing_bp"]=(a.E-a.entry_E)*a.stock_value*(a.next_spot/a.spot-1)/a.capital*1e4
    for name in ["E","G","gamma_loss_bp","delta_net","gamma_net"]:
        a["change_"+name]=a.groupby(KEY)[name].diff()
    a["abs_change_E_pp"]=100*a.change_E.abs()
    assert a.E.notna().equals(a.valid)
    return a


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--small",action="store_true")
    args=parser.parse_args()
    b,anchors_used,paths=inputs(args.root,args.small)
    a=compute(b)
    if args.small:
        print(a[a.step==1][["date","m","spot","k1","k2","dte","iv1","iv2","z","F","E","G","gamma_loss_bp"]].to_string(index=False))
        z=a.query("m==5 and step==1").iloc[0]
        assert abs(z.F-236.14662467808856)<1e-8
        return
    assert len(a)==2599*3 and a.base.nunique()==134
    args.out.mkdir(exist_ok=True,parents=True)
    save(a,args.out,"panel")
    save(anchors_used,args.out,"anchors")
    with (args.out/"inputs.sha256").open("w",encoding="utf8") as out:
        for p in paths:
            name=p.as_posix() if not p.is_absolute() else "V/"+p.relative_to(args.root).as_posix()
            print(sha(p),name,file=out)
    print(pd.crosstab(a.m,a.status))
    print(a.groupby("m")[["E","G","low","gamma_loss_bp","abs_change_E_pp"]].mean())
    print(a.loc[a.common_valid].groupby("m")[["E","G","low","gamma_loss_bp"]].mean())


if __name__=="__main__":
    main()
