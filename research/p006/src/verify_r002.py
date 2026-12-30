"""Second calculation from contract data and raw TR at the endpoints."""
from pathlib import Path
import argparse
import math
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import hashlib


def raw_tr(folder,dt,digest):
    f=folder/(dt.strftime("%Y%m%d")+".parquet")
    digest.update(f.name.encode())
    digest.update(hashlib.sha256(f.read_bytes()).digest())
    d=pq.ParquetFile(f).read(columns=["IDX_NM","CLSPRC_IDX"]).to_pydict()
    assert d["IDX_NM"].count("코스피 200 TR")==1
    return float(d["CLSPRC_IDX"][d["IDX_NM"].index("코스피 200 TR")].replace(",",""))


def main():
    arg=argparse.ArgumentParser()
    arg.add_argument("root",type=Path)
    arg.add_argument("out",type=Path)
    args=arg.parse_args()
    d=args.root/"data/interim"
    path=args.out
    df=pd.read_csv(path/"cycles.csv",parse_dates=["base","entry","expiry"])
    px=pd.read_parquet(d/"k200_ohlc.parquet").close
    tr=pd.read_parquet(d/"aux_index.parquet")["코스피 200 TR"]
    cd=pd.read_parquet(d/"rates.parquet")["CD(91일)"].dropna().sort_index()
    expire=sorted(set(df.base)|set(df.expiry))
    digest=hashlib.sha256()
    for dt in expire:
        assert tr.at[dt]==raw_tr(args.root/"data/raw/idx__drvprod_dd_trd",dt,digest)
    print("TR endpoints",len(expire),digest.hexdigest(),flush=True)
    chain=pd.read_parquet(d/"k200_options.parquet",columns=["date","expiry","strike","volume","close"],
                 filters=[("date",">=",expire[0]),("date","<",expire[-1]),("cp","=","C"),
                          ("kind","=","monthly"),("expiry","<=",expire[-1])])
    nxt=dict(zip(expire[:-1],expire[1:]))
    cal=px.loc[expire[0]:expire[-1]].index
    mapped=chain.date.map(pd.Series(nxt).reindex(cal,method="ffill"))
    options={(t,k):(p,v) for t,end,k,v,p in chain[chain.expiry==mapped].itertuples(index=False,name=None)}
    wide=pd.read_csv(path/"nav.csv",index_col=0,parse_dates=[0])
    result=pd.read_csv(path/"performance.csv")
    point=result.query('scenario=="base"').set_index("m")
    errors=[]
    for m,g in df.groupby("m"):
        wealth=1000.
        checked=[wealth]
        returns=[]
        count=0
        assert len(g)==134
        for z in g.itertuples():
            dates=cal[(cal>z.base)&(cal<=z.expiry)]
            assert z.expiry==nxt[z.base] and z.entry==dates[0]
            lots=wealth/px.at[z.base]/2
            shares=wealth/tr.at[z.base]
            strikes=[z.k1,z.k2] if m and math.isfinite(z.k1) else []
            ok=bool(strikes) and all(options[z.entry,k][1]>0 and options[z.entry,k][0]>0 for k in strikes)
            assert ok==z.sold
            count+=ok
            if not ok:
                strikes=[]
            cash=0.
            prev=None
            for t in dates:
                if t==z.entry:
                    cash=lots*sum(options[t,k][0]-.0001*px.at[t] for k in strikes)
                else:
                    cash+=cash*cd.asof(prev)/100*(t-prev).days/365
                if t==z.expiry:
                    calls=sum(max(0,px.at[t]-k) for k in strikes)
                else:
                    calls=sum(options[t,k][0] for k in strikes)
                now=shares*tr.at[t]+cash-lots*calls
                checked.append(now)
                prev=t
            assert math.isclose(now/wealth-1,z.ret,abs_tol=1e-11)
            returns.append(now/wealth-1)
            wealth=now
        a=np.array(checked)
        b=wide[str(m)].values
        np.testing.assert_allclose(a,b,atol=1e-8,rtol=0,equal_nan=True)
        errors.append(np.nanmax(np.abs(a-b)))
        cagr=100*((wealth/1000)**(365.25/(cal[-1]-cal[0]).days)-1)
        tail=-100*(sum(sorted(returns)[:6])+0.7*sorted(returns)[6])/6.7
        assert abs(cagr-point.loc[m,"cagr"])<1e-9
        assert abs(tail-point.loc[m,"es95"])<1e-9
        assert point.loc[m,"sold"]==count
        print(f"m={m} sold={count} NAV={wealth:.8f} CAGR={cagr:.6f} ES={tail:.6f} valid={np.isfinite(a).sum()}")
    print("PASS daily NAV rebuilt, including missing marks. Max abs error",max(errors))
    print("PASS purchase clock, monthly maturity, sale quantities, terminal wealth and ES")


if __name__=="__main__":
    main()
