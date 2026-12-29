"""Daily OTM exposure inputs. Run from P002_VaR with python -m src.empirical."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import ndtr
from src.portfolio.kospi200_otm import select
from src.risk.lee import call, forecast, diagnostics, evaluate


def prepare(root):
    sys.path.append(str(root/'.venv/Lib/site-packages'))
    def read(key, **kw):
        return pd.read_parquet(root/'data/interim'/(key+'.parquet'), **kw)
    s = read('k200_ohlc').close.sort_index()
    b = read('cc_index')
    b = b[b.name.eq('코스피 200 커버드콜 5% OTM 지수')].set_index('date').close
    r = read('rates')['CD(91일)'].sort_index().reindex(s.index, method='ffill').shift()/100
    opt = read('k200_options',filters=[('kind','=','monthly'),('cp','=','C')],
               columns='date expiry strike close volume iv iv_ok next_base isu_cd'.split())
    assert s.index.is_unique and b.index.is_unique and not opt.duplicated(['date','expiry','strike']).any()
    expiries = set(opt.expiry)
    start = min(t for t in expiries if t >= opt.date.min())
    dates = s.loc[start:min(opt.date.max(),s.index.max(),b.index.max())].index
    assert not b.reindex(dates).isna().any() and r.loc[dates].notna().all()
    by_day = opt.groupby('date')
    rows = []
    for t in dates:
        chain = by_day.get_group(t)
        spot = s.at[t]
        if t in expiries:
            e, strikes = select(t,spot,zip(chain.expiry,chain.strike))
            entry = t
            last = {}
        assert t < e and spot > 0
        front = chain[chain.expiry.eq(e)].set_index('strike').sort_index()
        valid = front[front.iv_ok & (front.iv > 0)]
        for k in strikes:
            x = front.loc[k]
            prior = last.get(k,(np.nan,np.nan))
            if x.volume > 0 and x.close > 0:
                price,source = x.close,'trade'
            elif prior[0] > 0:
                price,source = prior[0],'prev_base'
            else:
                price,source = prior[1],'carry'
            last[k] = x.next_base,price
            if x.iv_ok and x.iv > 0:
                iv,ivsrc = x.iv,'krx'
            elif len(valid):
                iv = np.interp(k,valid.index,valid.iv)
                ivsrc = 'edge' if k < valid.index.min() or k > valid.index.max() else 'interp'
            else:
                raise ValueError((t,'missing IV cross section'))
            rows.append((t,entry,e,k,x.isu_cd,spot,b.at[t],r.at[t],price,source,x.volume,iv/100,ivsrc))
    return pd.DataFrame(rows,columns='date entry expiry strike code spot benchmark rate mark source volume iv iv_source'.split())


def greeks(spot,k,t,v,r):
    c,d,g = call(spot,k,t,v,r,0.)
    d2 = (np.log(spot/k)+(r-.5*v*v)*t)/(v*np.sqrt(t))
    disc = k*np.exp(-r*t)*ndtr(d2)
    return np.array([c,d,g,spot**2*g*v*t/100,
                     (-.5*spot**2*g*v**2-r*disc)/365,t*disc/100])

G = ['theory','delta','gamma','vega','theta','rho']
MODELS = ['delta_normal','delta_gamma','cornish_fisher','partial_mc','full_mc']


def holdings(a):
    legs, books = [], []
    for day, pair in a.groupby('date'):
        assert len(pair)==2 and pair.strike.nunique()==2
        x = pair.iloc[0]
        roll = day==x.entry
        if roll:
            units = x.benchmark/x.spot
        days = (x.expiry-day).days
        total = np.zeros(6)
        for y in pair.itertuples():
            vector = greeks(y.spot,y.strike,days/365,y.iv,y.rate)
            total += vector
            legs.append(dict(date=day,code=y.code,quantity=-units/2,**dict(zip(G,vector))))
        net = -units*total/2
        net[1] += units
        eq, op = units*x.spot, units*pair.mark.mean()
        books.append(dict(date=day,roll=roll,expiry=x.expiry,dte=days,spot=x.spot,
                          benchmark=x.benchmark,rate=x.rate,n=units,eq=eq,op=op,
                          residual=x.benchmark-eq+op,k1=pair.strike.iloc[0],k2=pair.strike.iloc[1],
                          iv1=pair.iv.iloc[0],iv2=pair.iv.iloc[1],mark_proxy=(pair.source!='trade').any(),
                          iv_proxy=(pair.iv_source!='krx').any(),**dict(zip(G[1:],net[1:]))))
    return pd.DataFrame(books), a.merge(pd.DataFrame(legs),on=['date','code'],validate='1:1')


def predict(b):
    ret = b.spot.pct_change().to_numpy()
    losses = -b.benchmark.pct_change().to_numpy()
    rows = []
    for i,x in enumerate(b.itertuples()):
        if i < 250 or i == len(b)-1:
            continue
        y = b.iloc[i+1]
        f = forecast(x,x.spot,[x.k1,x.k2],[x.iv1,x.iv2],x.dte,(y.date-x.date).days,
                     x.rate,0.,ret[i-249:i+1],losses[i-249:i+1])
        for method,vals in f.items():
            assert np.allclose([vals['delta'],vals['gamma']],[x.delta,x.gamma])
            rows.append(dict(date=x.date,next_date=y.date,method=method,roll_next=y.roll,
                             loss=x.benchmark-y.benchmark,level=x.benchmark,iv_proxy=x.iv_proxy,
                             **vals))
    return pd.DataFrame(rows)


def summarize(f, out):
    stats, ci = [], []
    for method,p in f.groupby('method'):
        p = p.reset_index(drop=True)
        levels = np.r_[p.level,p.level.iloc[-1]-p.loss.iloc[-1]]
        assert np.allclose(-np.diff(levels),p.loss)
        m = diagnostics(p,levels)
        m['delta_normal'] = evaluate(levels,p.delta_normal)
        hits = p[MODELS].lt(p.loss,axis=0)
        for name in MODELS:
            stats.append(dict(method=method,model=name,**m[name],
                              mean_var_pct=100*(p[name]/p.level).mean(),
                              hits_roll=hits.loc[p.roll_next,name].sum(),
                              hits_iv_proxy=hits.loc[p.iv_proxy,name].sum(),
                              nonpositive=(p[name]<=0).sum()))
        rng = np.random.default_rng(42)
        h = hits[MODELS[:2]].to_numpy()
        n = len(p)
        starts = rng.integers(n,size=(2000,(n+20)//21))
        blocks = (starts[:,:,None]+np.arange(21))%n
        err = abs(h[blocks.reshape(2000,-1)[:,:n]].mean(axis=1)-.01)
        ci.append([method,*np.quantile(err[:,1]-err[:,0],[.025,.975])])
    pd.DataFrame(ci,columns=['method','lower','upper']).to_csv(out/'ci.csv',index=False)
    pd.DataFrame(stats).to_csv(out/'summary.csv',index=False)


if __name__ == '__main__':
    out = Path(sys.argv[2])
    a = prepare(Path(sys.argv[1]))
    a.to_csv(out/'quotes.csv',index=False)
    b, legs = holdings(a)
    legs.to_csv(out/'legs.csv',index=False)
    b.to_csv(out/'daily.csv',index=False)
    b.loc[b.roll].to_csv(out/'rolls.csv',index=False)
    f = predict(b)
    f.to_csv(out/'forecasts.csv',index=False)
    summarize(f,out)
