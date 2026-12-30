"""Independent recurrence using existing indexed TR / rate series and R001 contract closes."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from .r001 import sha


def main(root,out):
    files={name:h for h,name in (line.split(maxsplit=1) for line in Path("runs/R002/inputs.sha256").read_text().splitlines())}
    with (out/"verification_inputs.sha256").open("w",encoding="utf8") as f:
        for key,h in files.items():
            if key.startswith("V/"):
                assert sha(root/key[2:])==h
                print(h,key,file=f)
    data=root/"data/interim"
    spot=pd.read_parquet(data/"k200_ohlc.parquet").close
    tr=pd.read_parquet(data/"aux_index.parquet")["코스피 200 TR"]
    cd=pd.read_parquet(data/"rates.parquet")["CD(91일)"].dropna()
    leg=pd.read_csv("runs/R001/legs.csv",parse_dates=["base","date","expiry"]).query("m==5")
    actual=pd.read_csv(out/"daily.csv",parse_dates=["date"]).set_index("date")
    dates=spot.loc[actual.index[0]:actual.index[-1]].index
    assert dates.equals(actual.index)
    # Start each portfolio at 1000. Recompute quantities each month from its own prior NAV.
    q=np.arange(5)*.25
    nav=np.full(5,1000.)
    series=[nav]
    rets=[]
    for base,b in leg.groupby("base",sort=True):
        expiry=b.expiry.iat[0]
        ix=spot.loc[base:expiry].index
        quotes=b.pivot(index="date",columns="leg",values="close")
        assert ix[:-1].equals(quotes.index)
        strikes=b[b.step==1].sort_values("leg").k.to_numpy()
        assert len(strikes)==2 and b[b.step==1].trade_ok.all()
        units=nav*q/spot.at[base]/2
        stock_units=nav/tr.at[base]
        for i in range(1,len(ix)):
            date=ix[i]
            if i==1:
                cash=units*(quotes.loc[date].sum()-2*spot.at[date]/10000)
            else:
                cash=cash*(1+cd.asof(ix[i-1])*(date-ix[i-1]).days/36500)
            payout=sum(max(spot.at[date]-k,0) for k in strikes) if date==expiry else quotes.loc[date].sum(skipna=False)
            value=tr.at[date]*stock_units + cash - np.where(q==0,0.,payout*units)
            series.append(value)
        rets.append(value/nav-1)
        nav=value
    calc=np.asarray(series)
    observed=actual[[f"nav{int(p*100)}" for p in q]].to_numpy()
    np.testing.assert_allclose(calc,observed,atol=1e-8,rtol=0)
    print("Daily marks incl. first base:",len(calc),"max abs NAV error",np.nanmax(abs(calc-observed)))
    r=np.asarray(rets)
    ledger=pd.read_csv(out/"cycles.csv").pivot(index="base",columns="q_pct",values="ret")
    np.testing.assert_allclose(r,ledger.to_numpy(),atol=1e-12,rtol=0)
    print("Monthly returns:",r.size,"max abs error",np.max(abs(r-ledger.to_numpy())))
    main=pd.read_csv(out/"summary.csv")
    x=r[:,0]
    for i in range(5):
        s=main.iloc[i]
        y=r[:,i]
        assert abs(s.up-100*sum(y[x>0])/sum(x[x>0]))<1e-10
        assert abs(s.down-100*sum(y[x<0])/sum(x[x<0]))<1e-10
        # 1340 equiprobable slots, largest 67 losses.
        tail=-100*np.sort(y.repeat(10))[:67].mean()
        assert abs(tail-s.es95)<1e-10
        daily=calc[actual.pair,i]
        dd=100*min(daily[j]/max(daily[:j+1])-1 for j in range(len(daily)))
        assert abs(dd-s.pair_mdd)<1e-10
    print("Five policies: U, D, 67/1340 tail, observed drawdown PASS")
    comp=pd.read_csv(out/"targets.csv")
    scen=pd.read_csv(out/"scenarios.csv")
    for label,table in comp.groupby("scenario"):
        df=scen[scen.scenario==label]
        for row in table.itertuples():
            h=df[f"full{row.m}"].to_numpy()
            D=100*sum(h[x<0])/sum(x[x<0])
            valid=min(100,D)-1e-9<=row.target_down<=max(100,D)+1e-9
            assert valid==row.feasible
            if valid:
                p=row.q_pct/100
                y=(1-p)*x+p*h
                assert abs(100*sum(y[x<0])/sum(x[x<0])-row.target_down)<1e-9
                assert abs(100*sum(y[x>0])/sum(x[x>0])-row.up)<1e-9
                assert abs(-100*np.sort(y.repeat(10))[:67].mean()-row.es95)<1e-9
    print("Same-D checks",len(comp),"feasible",comp.feasible.sum(),"invalid",(~comp.feasible).sum(),"PASS")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    main(args.root,args.out)
