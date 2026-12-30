"""Rebuild the base order calendar and daily NAV independently from R001 legs and index data."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from .r001 import sha
from .r002 import save,draw

NAMES=["H","E","L","E_match","L_match"]


def reconstruct(root,out):
    hashes={key:h for h,key in (s.split(maxsplit=1) for s in Path("runs/R002/inputs.sha256").read_text().splitlines())}
    refs=[(v,k) for k,v in hashes.items() if k.startswith("V/")]
    for h,k in refs:
        assert sha(root/k[2:])==h
    (out/"verification_inputs.sha256").write_text("".join(h+"  "+k+"\n" for h,k in refs),encoding="utf8")
    idx=root/"data/interim"
    spot=pd.read_parquet(idx/"k200_ohlc.parquet").close
    tr=pd.read_parquet(idx/"aux_index.parquet")["코스피 200 TR"]
    cd=pd.read_parquet(idx/"rates.parquet")["CD(91일)"].dropna()
    leg=pd.read_csv("runs/R001/legs.csv").query("m in [5,8]")
    book=pd.read_csv(out/"cycles.csv")
    base=book.query("stage=='E'").set_index("base")
    match=pd.read_csv(out/"comparison.csv").set_index("stage").q_pct
    q=np.array([1,1,1,match.E/100,match.L/100])
    nav=np.full(5,1000.)
    ret=[]
    trace=[dict(date=base.index[0],base=base.index[0],**dict(zip(NAMES,nav)))]
    deals=[]
    for anchor,g in leg.groupby("base"):
        T=g.expiry.iat[0]
        ix=spot.loc[anchor:T].index
        quotes=g.pivot(index="date",columns=["m","leg"],values="close").reindex(columns=[(5,1),(5,2),(8,1),(8,2)])
        volume=g.pivot(index="date",columns=["m","leg"],values="volume").reindex(columns=quotes.columns)
        assert ix[:-1].strftime("%Y-%m-%d").tolist()==quotes.index.tolist()
        k=g.query("step==0").set_index(["m","leg"]).k.reindex(quotes.columns).to_numpy()
        units=q*nav/(2*spot.at[anchor])
        stock=nav/tr.at[anchor]
        calls=np.zeros(5,dtype=int)
        cash=np.zeros(5)
        signal=None
        scheduled=False
        reason="no_hit"
        for i,date in enumerate(ix[1:],1):
            ds=date.strftime("%Y-%m-%d")
            S=spot.at[date]
            fee=1e-4*S
            if i>1:
                cash*=1+cd.asof(ix[i-1])*(date-ix[i-1]).days/36500
            if ds==T:
                marks=np.maximum(S-k,0.)
            else:
                marks=quotes.loc[ds].to_numpy()
                vols=volume.loc[ds].to_numpy()
                if i==1:
                    assert (vols[:2]>0).all() and (marks[:2]>0).all()
                    cash+=units*(marks[:2].sum()-2*fee)
                if signal is None and S>=k[:2].mean():
                    signal=i
                    reason="late" if i+3>=len(ix)-1 else ("scheduled" if (k[2:]>k[:2]).all() else "no_target")
                    scheduled=reason=="scheduled"
                if scheduled and i-signal in (1,3):
                    j=1 if i-signal==1 else 2
                    filled=bool((vols>0).all() and (marks>0).all())
                    if filled:
                        cash[j]+=units[j]*(marks[2:].sum()-marks[:2].sum()-4*fee)
                        calls[j]=1
                    deals.append(dict(base=anchor,stage=NAMES[j],order_date=ds,executed=filled))
            liabilities=np.array([marks[:2].sum(),marks[2:].sum()])[calls]*units
            values=stock*tr.at[date]+cash-liabilities
            trace.append(dict(date=ds,base=anchor,spot=S,**dict(zip(NAMES,values)),
                       E_cash=cash[1],E_mark=liabilities[1],L_cash=cash[2],L_mark=liabilities[2],
                       E_m=5+3*calls[1],L_m=5+3*calls[2]))
        assert reason==base.at[anchor,"status"]
        if signal is not None:
            assert ix[signal].strftime("%Y-%m-%d")==base.at[anchor,"signal"]
        ret.append(values/nav-1)
        nav=values
    days=pd.DataFrame(trace).set_index("date")
    a=pd.read_csv(out/"attribution.csv").set_index("base")
    orig=a[["full5","E_ret","L_ret","E_matched_ret","L_matched_ret"]].to_numpy()
    np.testing.assert_allclose(np.array(ret),orig,rtol=0,atol=1e-11)
    print("Max abs monthly difference for 5 x 134 returns:",np.max(abs(np.array(ret)-orig)))
    for stage in ["E","L"]:
        g=book[book.stage==stage]
        np.testing.assert_allclose(days.loc[g.expiry,stage],g.nav_end,rtol=0,atol=1e-8)
    original=pd.read_csv("runs/R004/daily.csv")
    np.testing.assert_allclose(days.H,original.nav100,rtol=0,atol=1e-8)
    assert days.index.is_unique and len(days)==2734
    orders=book[book.scheduled].set_index(["base","stage"]).sort_index()
    pd.testing.assert_frame_equal(orders[["order_date","executed"]],pd.DataFrame(deals).set_index(["base","stage"]).sort_index())
    print("All 134 monthly statuses, signals and 50 order checks PASS")
    days["common"]=days[NAMES].notna().all(axis=1)
    rows=[]
    for name in NAMES:
        v=days.loc[days.common,name]
        mdd,peak,trough=draw(v)
        rows.append(dict(policy=name,marks=len(v),own_count=days[name].count(),daily_mdd=mdd,peak=peak,trough=trough))
    post=[]
    for t in base.dropna(subset=["signal"]).itertuples():
        holding=days.loc[t.signal:t.expiry]
        for name in NAMES:
            vals=holding[name].where(holding.common)
            loss=100*(1-vals/vals.iloc[0])
            post.append(dict(base=t.Index,signal=t.signal,expiry=t.expiry,policy=name,observations=vals.count(),
                             expected=len(holding),complete=vals.notna().all(),max_loss=loss.max()))
    save(days.reset_index(),out,"daily")
    save(pd.DataFrame(rows),out,"drawdown")
    save(pd.DataFrame(post),out,"post_signal")
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    return np.array(ret)


def verify(out,r):
    x=pd.read_csv(out/"attribution.csv").stock.to_numpy()
    table=pd.read_csv(out/"comparison.csv").set_index("stage")
    for j,stage in enumerate(["E","L"]):
        policy=r[:,1+j]
        m=r[:,3+j]
        s=table.loc[stage]
        down=x<0
        q=(policy-x)[down].sum()/(r[:,0]-x)[down].sum()
        assert abs(q*100-s.q_pct)<1e-9
        assert abs(policy[down].sum()-m[down].sum())<1e-11
        gap=(policy-m)[x>0].sum()/x[x>0].sum()*100
        assert abs(gap-s.G_pp)<1e-10
        es=lambda a:-np.sort(a.repeat(10))[:67].mean()*100
        assert abs(es(policy)-s.policy_es95)<1e-10
        assert abs(es(m)-s.es95)<1e-10
        print(stage,"q_pct, G_pp, ES gap bp",100*q,gap,100*(es(policy)-es(m)))
    print("Direct down-sum matching, upside difference, 67/1340 ES PASS")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("root",type=Path)
    ap.add_argument("out",type=Path)
    args=ap.parse_args()
    verify(args.out,reconstruct(args.root,args.out))
