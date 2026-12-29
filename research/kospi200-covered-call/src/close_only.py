"""Close-only monthly ledger and matched backtest. R003 inputs are read-only."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew, chi2
from scipy.special import xlogy
from src.empirical import G, MODELS
from src.risk.lee import Z, forecast


def ledger(a):
    a = a.copy()
    bad = (a.source != 'trade') | ~(a.volume > 0) | ~(a.mark > 0)
    a.loc[bad,'mark'] = np.nan
    a['source'] = np.where(bad,'missing','close')
    rows = []
    previous = None
    for t,p in a.groupby('date'):
        x = p.iloc[0]
        roll = t == x.entry
        assert len(p)==2 and p.strike.nunique()==2 and t<x.expiry
        interest = settlement = premium = 0.
        if previous is None:
            assert roll
            capital = 1000.
        else:
            assert roll == (t==expiry) and t<=expiry
            interest = cash*x.rate*(t-previous).days/365
            cash += interest
            if roll:
                settlement = n*np.maximum(x.spot-strikes,0).mean()
                capital = n*x.spot + cash - settlement
            else:
                assert expiry==x.expiry and np.array_equal(strikes,p.strike)
        mark = p.mark.mean(skipna=False)
        if roll:
            if not np.isfinite(mark) or capital<=0:
                raise ValueError(f'Cannot enter at close {t}')
            strikes, expiry = p.strike.to_numpy(), x.expiry
            n = capital/x.spot
            cash = premium = n*mark
        eq, op = n*x.spot,n*mark
        nav = eq+cash-op
        if roll:
            assert np.isclose(nav,capital)
        net = -n*p[G[1:]].mean().to_numpy()
        net[0] += n
        rows.append(dict(date=t,roll=roll,expiry=expiry,dte=(expiry-t).days,spot=x.spot,
                         rate=x.rate,k1=strikes[0],k2=strikes[1],iv1=p.iv.iloc[0],iv2=p.iv.iloc[1],
                         n=n,eq=eq,op=op,interest=interest,settlement=settlement,premium=premium,
                         cash=cash,nav=nav,iv_proxy=(p.iv_source!='krx').any(),
                         **dict(zip(G[1:],net))))
        previous = t
    b = pd.DataFrame(rows).set_index('date')
    a['quantity'] = -a.date.map(b.n)/2
    a = a.drop(columns=['benchmark'])
    b['pnl'] = b.nav.diff()
    b['loss_rate'] = -b.nav.pct_change(fill_method=None)
    return b,a


def predictions(b,old,base):
    # For fixed spot, IV and strikes every scenario P&L scales with the number of units.
    u = b.n/base.n
    rates = b.loss_rate.dropna()
    windows = np.lib.stride_tricks.sliding_window_view(rates.to_numpy(),250)
    s,k = skew(windows,axis=1),kurtosis(windows,axis=1)
    cv = Z+(Z**2-1)*s/6+(Z**3-3*Z)*k/24-(2*Z**3-5*Z)*s*s/36
    co = pd.Series(cv,index=rates.index[249:]).reindex(b.index).ffill()
    frames = []
    for method,w in old.groupby('method'):
        p = w.set_index('date').copy()
        assert p.index.equals(b.index[250:-1]) and (p.next_date==b.index[251:]).all()
        for col in ['delta','gamma','partial_symmetric',*MODELS]:
            p[col] *= u.loc[p.index]
        p['cornish_fisher'] = p.partial_symmetric/Z*co
        p['level'] = b.nav
        p['loss'] = -b.pnl.shift(-1)
        p['valid'] = p.loss.notna() & p[MODELS].notna().all(axis=1)
        for col in MODELS:
            p[col+'_hit'] = (p.loss>p[col]).astype('boolean').where(p.valid)
        frames.append(p.reset_index())
    return pd.concat(frames,ignore_index=True)


def evaluate(f,old):
    rows, intervals = [], []
    for method,w in f.groupby('method'):
        p = w[w.valid].set_index('date')
        orig = old[old.method==method].set_index('date').loc[p.index]
        flags = w[['delta_normal_hit','delta_gamma_hit']].to_numpy(dtype=float,na_value=np.nan)
        rng = np.random.default_rng(42)
        n = len(flags)
        starts = rng.integers(n,size=(2000,(n+20)//21))
        indices = ((starts[:,:,None]+np.arange(21))%n).reshape(2000,-1)[:,:n]
        error = abs(np.nanmean(flags[indices],axis=1)-.01)
        intervals.append([method,*np.quantile(error[:,1]-error[:,0],[.025,.975])])
        for m in MODELS:
            hit = p.loss>p[m]
            prior = orig.loss>orig[m]
            pf = hit.mean()
            lr = 2*len(p)*(xlogy(pf,pf/.01)+xlogy(1-pf,(1-pf)/.99))
            rows.append(dict(method=method,model=m,n=len(p),breaches=hit.sum(),PF=pf,
                             mean_var_pct=(p[m]/p.level).mean()*100,
                             prior_matched_hits=prior.sum(),prior_matched_pf=prior.mean(),
                             hits_roll=hit[p.roll_next].sum(),nonpositive=(p[m]<=0).sum(),
                             LR=lr,p_value=chi2.sf(lr,1),
                             quantile_score_bp=((p.loss-p[m])*(hit.astype(float)-.01)/p.level*1e4).mean()))
    return pd.DataFrame(rows),pd.DataFrame(intervals,columns=['method','lower','upper'])


def verify(b,f):
    pnl = b.n.shift()*b.spot.diff()+b.interest+b.op.shift()-b.settlement+b.premium-b.op
    np.testing.assert_allclose(b.pnl,pnl,atol=1e-10,equal_nan=True)
    ret = b.spot.pct_change()
    for t in f.loc[f.valid & f.method.eq('EW'),'date'].iloc[::200]:
        x = b.loc[t]
        w = f[f.date==t]
        fresh = forecast(next(b.loc[[t]].itertuples()),x.spot,[x.k1,x.k2],[x.iv1,x.iv2],x.dte,
                         (w.next_date.iloc[0]-t).days,x.rate,0,ret.loc[:t].tail(250),
                         b.loss_rate.loc[:t].dropna().tail(250))
        for r in w.itertuples():
            for col in MODELS:
                np.testing.assert_allclose(getattr(r,col),fresh[r.method][col],atol=1e-9,rtol=1e-9)


if __name__=='__main__':
    src,out = map(Path,sys.argv[1:])
    a = pd.read_csv(src/'legs.csv',parse_dates=['date','entry','expiry'])
    base = pd.read_csv(src/'daily.csv',parse_dates=['date'],index_col='date')
    old = pd.read_csv(src/'forecasts.csv',parse_dates=['date','next_date'])
    b,a = ledger(a)
    f = predictions(b,old,base)
    verify(b,f)
    stats,ci = evaluate(f,old)
    b.to_csv(out/'daily.csv')
    b[b.roll].to_csv(out/'rolls.csv')
    a.to_csv(out/'legs.csv',index=False)
    f.to_csv(out/'forecasts.csv',index=False)
    stats.to_csv(out/'summary.csv',index=False)
    ci.to_csv(out/'ci.csv',index=False)
    track = pd.DataFrame(dict(nav=b.nav,benchmark=base.benchmark))
    track['gap_bp'] = (-b.loss_rate-base.benchmark.pct_change())*10000
    track.to_csv(out/'tracking.csv')
    print('missing NAV',b.nav.isna().sum(),'missing pnl excluding start',b.pnl.iloc[1:].isna().sum())
    print('excluded',(~f.valid).sum()/2,'max abs return gap bp',track.gap_bp.abs().max())
    print(stats[['method','model','n','breaches','PF','prior_matched_hits']].to_string(index=False))
    print(ci)
