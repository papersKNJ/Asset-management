"""R008. Run from P002_VaR. NAV points unless explicitly labelled."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from src.attribution import split

def load(root):
    sys.path.append(str(root/'.venv/Lib/site-packages'))
    b=pd.read_csv('runs/R004/daily.csv',parse_dates=['date','expiry'],index_col='date')
    tr=pd.read_parquet(root/'data/interim/aux_index.parquet')['코스피 200 TR'].reindex(b.index)
    assert tr.notna().all() and b.index.is_unique and b.index.is_monotonic_increasing
    b['tr']=tr
    b['rf']=b.rate*b.index.to_series().diff().dt.days.fillna(0)/365
    b['bank']=(1+b.rf).cumprod()
    b['cycle']=b.roll.cumsum()
    return b

def paths(b,asset='tr',fee=0):
    # Relative to most recent roll, before new contracts. Roll NAV is pre-fee.
    start=b[b.roll]
    def anchor(x):
        return x.where(b.roll).ffill()
    equity=b[asset]/anchor(b[asset])
    cash=b.bank/anchor(b.bank)
    base=anchor(b.spot)
    premium=anchor(b.premium/b.n)/base
    opt=premium*cash-b.op/b.n/base-fee*cash
    payoff=pd.Series(0.,index=b.index)
    payoff.loc[start.index[1:]]=start.settlement.iloc[1:].to_numpy()/start['eq'].shift().iloc[1:].to_numpy()
    # settlement is in prior R004 units; scale by that roll's initial equity.
    end_stock=start[asset]/start[asset].shift()
    end_cash=start.bank/start.bank.shift()
    end_overlay=(premium[start.index].shift()-fee)*end_cash-payoff[start.index]
    def series(h=0,w=1.):
        weights=pd.Series(w,index=start.index)
        step=weights.shift()*end_stock+(1-weights.shift())*end_cash+h*end_overlay
        cap=step.fillna(1).cumprod()*1000
        daily_w=weights.reindex(b.index).ffill()
        rel=daily_w*equity+(1-daily_w)*cash
        if h:
            rel=rel+h*opt
        return cap.reindex(b.index).ffill()*rel.mask(b.roll,1)
    return series

def trailing(b,r):
    v=r.rolling(250,min_periods=180).std().shift()
    v.iloc[:251]=np.nan
    return (v.P1/v.P0).clip(0,1)[b.roll]

def compare(b,asset='tr',fee=0):
    series=paths(b,asset,fee)
    d=pd.DataFrame({k:series(h) for k,h in [('P0',0),('P1',1),('P2',.5)]})
    r=d.pct_change(fill_method=None).dropna()
    def gap(w):
        return series(w=w).pct_change(fill_method=None).loc[r.index].std()-r.P1.std()
    ratio=brentq(gap,0,1)
    d['P3']=series(w=ratio)
    w=trailing(b,d.pct_change(fill_method=None).where(d.P1.pct_change(fill_method=None).notna()))
    return d,ratio,w,series(w=w.fillna(1))

def metrics(d,b,tag):
    y=(d.index[-1]-d.index[0]).days/365.25
    a=d.dropna()
    r=d.pct_change(fill_method=None).dropna()
    ex=r.sub(b.rf.loc[r.index],axis=0)
    m=d.loc[b.roll.reindex(d.index)].pct_change(fill_method=None).dropna()
    def capture(mask):
        return 100*m[mask].mean()/m.P0[mask].mean()
    end=a.iloc[-1]/a.iloc[0]
    cagr=100*(end**(1/y)-1)
    draw=100*(a/a.cummax()-1)
    tail=-r.quantile(.01)
    return pd.DataFrame(dict(sample=tag,start=d.index[0],end=d.index[-1],days=len(r),
        total_pct=100*(end-1),cagr=cagr,vol=100*r.std()*np.sqrt(252),
        sharpe=ex.mean()/ex.std()*np.sqrt(252),mdd=draw.min(),trough=draw.idxmin(),
        sortino=np.sqrt(252)*ex.mean()/np.sqrt(ex.clip(upper=0).pow(2).mean()),
        calmar=-cagr/draw.min(),var99=tail*100,es99=-100*r.where(r.le(-tail)).mean(),
        up=capture(m.P0>0),down=capture(m.P0<0))).rename_axis('id').reset_index()

def attribution(b,d,k,h):
    rows=[]
    for _,g in b.groupby('cycle'):
        t=g.index[0]
        u=min(g.expiry.iloc[0],b.index[-1])
        x,y=b.loc[t],b.loc[u]
        cap=d.at[t,k]
        n=cap/x.spot
        scale=h*n/x.n
        prem=x.premium*scale
        paid=(y.settlement if y.roll else y.op)*scale
        interest=prem*(y.bank/x.bank-1)
        price=n*(y.spot-x.spot)
        stock=cap*(y.tr/x.tr-1)
        opt=prem-paid
        change=d.at[u,k]-cap
        np.testing.assert_allclose(change,stock+opt+interest,atol=1e-8)
        rows.append(dict(id=k,start=t,end=u,closed=bool(y.roll),capital=cap,price=price,
            dividend=stock-price,premium=prem,settled=paid if y.roll else 0,
            open_liability=0 if y.roll else paid,interest=interest,option=opt,change=change,
            equity_diff=stock-(d.at[u,'P0']-d.at[t,'P0']),option_pct=100*opt/cap,
            underlying_pct=100*stock/cap,relative_pct=100*(opt+interest)/cap))
    return pd.DataFrame(rows)

def greek_bridge(b,d,k,h):
    # Bridge missing marks using actual endpoints. Never cross expiry.
    j=b.index[b.nav.notna()]
    x=b.loc[j[:-1]].reset_index(drop=True)
    y=b.loc[j[1:]].reset_index(drop=True)
    expiry=y.roll
    cap=d[k].where(b.roll).ffill().loc[j[:-1]].to_numpy()
    n=cap/b.spot.where(b.roll).ffill().loc[j[:-1]].to_numpy()*h
    q=pd.DataFrame(dict(start=j[:-1],end=j[1:],id=k,span=np.diff(b.index.get_indexer(j))))
    ds=y.spot-x.spot
    for i in ('1','2'):
        strike=x['k'+i]
        v=x['iv'+i]
        end_iv=y['iv'+i].where(~expiry,v)
        left=(x.expiry-q.end).dt.days/365
        assert (left>=0).all() and (expiry==(left==0)).all()
        args=[x.spot,y.spot,strike,x.dte/365,left,x.rate,y.rate,v,end_iv,x.op/x.n,
              (y.op/y.n).where(~expiry,(y.spot-strike).clip(lower=0)),n/2]
        p=split(*(np.asarray(a) for a in args))
        p['delta']-=n/2*ds.to_numpy()
        for name in ['delta','gamma','spot_resid','time','rate_move','vega','iv_resid','basis']:
            q[name]=q.get(name,0)+p[name]
    q['option']=q.iloc[:,4:].sum(axis=1,skipna=False)
    np.testing.assert_allclose(q.option,n*(x.op/x.n-(y.op/y.n).where(~expiry,y.settlement/x.n)),atol=1e-8)
    return q

def bootstrap(b,d):
    a=d[b.roll]
    logs=np.log(a/a.shift()).dropna()
    years=np.diff(a.index.values)/np.timedelta64(1,'D')/365.25
    n=len(logs)
    starts=np.random.default_rng(42).integers(n,size=(5000,(n+5)//6))
    ix=((starts[:,:,None]+np.arange(6))%n).reshape(5000,-1)[:,:n]
    growth=np.exp(logs.to_numpy()[ix].sum(1)/years[ix].sum(1)[:,None])
    return np.quantile(100*(growth[:,1]-growth[:,3]),[.025,.5,.975])

def main(root,out):
    b=load(root)
    d,w,weights,live=compare(b)
    price=compare(b,'spot')[0]
    np.testing.assert_allclose(price.P1,b.nav,atol=1e-8,rtol=0,equal_nan=True)
    cost=compare(b,fee=.001)[0]
    cost['P3']=d.P3
    first=weights.first_valid_index()
    f=d.loc[first:].copy()
    f.P3=live.loc[first:]
    f=f/f.iloc[0]*1000
    samples=[('TR',d),('prior',f),('price',price),('cost',cost),
             ('to2024',d.loc[:'2024']),('to2025',d.loc[:'2025']),('2026',d.loc[:d.index[-1]].loc[d.loc[:'2025'].index[-1]:])]
    stats=pd.concat([metrics(frame,b,tag) for tag,frame in samples])
    stats.to_csv(out/'summary.csv',index=False)
    d.assign(P3_prior=f.P3,weight=w,prior_weight=weights.reindex(d.index).ffill(),
             rf=b.rf,roll=b.roll,tr=b.tr).to_csv(out/'daily.csv')
    m=pd.concat([attribution(b,d,k,h) for k,h in [('P1',1),('P2',.5)]])
    q=pd.concat([greek_bridge(b,d,k,h) for k,h in [('P1',1),('P2',.5)]])
    np.testing.assert_allclose(m.groupby('id').option.sum(),q.groupby('id').option.sum(),atol=1e-8)
    m.to_csv(out/'cycles.csv',index=False)
    q.to_csv(out/'greeks.csv',index=False)
    totals=m.groupby('id')['price dividend premium settled open_liability interest option change equity_diff'.split()].sum()
    totals.join(q.groupby('id').sum(numeric_only=True).drop(columns=['option','span'])).to_csv(out/'sources.csv')
    yearly=d.dropna().groupby(d.dropna().index.year).last()
    (100*(yearly/yearly.shift().fillna(1000)-1)).to_csv(out/'annual.csv')
    ci=bootstrap(b,d)
    pd.DataFrame([dict(weight=w,prior_mean=weights.mean(),prior_start=first,
        closed_cagr_gap=metrics(d[b.roll],b,'closed').cagr.iloc[1]-metrics(d[b.roll],b,'closed').cagr.iloc[3],
        lower=ci[0],median=ci[1],upper=ci[2])]).to_csv(out/'comparison.csv',index=False)
    print('P3',w,'prior mean',weights.mean(),'prior start',first,'CI',ci)
    print(stats[['sample','id','cagr','vol','sharpe','mdd','up','down']].round(3).to_string(index=False))
    print(totals.T)

if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
