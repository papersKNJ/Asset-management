"""R011. Estimate same-expiry prepaid forwards and spot Greeks at fixed implied carry."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.special import ndtr
from scipy.stats import skew,kurtosis
from src.risk.lee import volatilities,Z
from src.empirical import MODELS

G=['delta','gamma','vega','theta','rho']


def estimate(root,b):
    sys.path.append(str(root/'.venv/Lib/site-packages'))
    opt=pd.read_parquet(root/'data/interim/k200_options.parquet',
        filters=[('kind','=','monthly'),('cp','in',['C','P']),('volume','>',0),('close','>',0)],
        columns=['date','expiry','strike','cp','volume','close'])
    t=opt.merge(b[['expiry','spot','k1','k2','rate','dte']].reset_index(),on=['date','expiry'],validate='m:1')
    t['dist']=(t.strike/t.spot-1).abs()
    t=t[(t.strike!=t.k1)&(t.strike!=t.k2)]
    m=t[t.cp=='C'].merge(t.loc[t.cp=='P',['date','strike','volume','close']],on=['date','strike'],
                           suffixes=('_c','_p'),validate='1:1')
    m['minvol']=m[['volume_c','volume_p']].min(axis=1)
    m=m.sort_values(['date','dist','minvol','strike'],ascending=[True,True,False,True])
    m['rank']=m.groupby('date').cumcount()+1
    m['A_i']=m.close_c-m.close_p+np.exp(-m.rate*m.dte/365)*m.strike
    anchors=m[m['rank']<=5].copy()
    counts=m[m.dist<=.03].groupby('date').size().reindex(b.index,fill_value=0)
    print('available within 3pct',counts.clip(upper=5).value_counts().to_dict(),
          'minimum across chain',m.groupby('date').size().reindex(b.index,fill_value=0).min())
    print('maximum third distance',anchors[anchors['rank']==3].dist.max())
    return anchors,counts


OUT=Path('runs/R011')
BASE=Path('runs/R004')


def greeks(a,q):
    s,k,v,r=a.spot,a.strike,a.iv,a.rate
    t=(a.expiry-a.date).dt.total_seconds()/(86400*365)
    x=np.exp(-q*t)
    w=v*np.sqrt(t)
    d=np.log(s/k)/w+(r-q)*t/w+w/2
    pv=k*np.exp(-r*t)*ndtr(d-w)
    delta=x*ndtr(d)
    gamma=x*np.exp(-d*d/2)/(s*w*np.sqrt(2*np.pi))
    return pd.DataFrame(dict(theory=s*delta-pv,delta=delta,gamma=gamma,
        vega=s*s*gamma*v*t/100,theta=(-.5*s*s*gamma*v*v-r*pv+q*s*delta)/365,rho=t*pv/100))


def predict(b,old):
    rates=b.loss_rate.dropna()
    wins=np.lib.stride_tricks.sliding_window_view(rates.to_numpy(),250)
    a,k=skew(wins,axis=1),kurtosis(wins,axis=1)
    cv=Z+(Z**2-1)*a/6+(Z**3-3*Z)*k/24-(2*Z**3-5*Z)*a*a/36
    co=pd.Series(cv,index=rates.index[249:]).reindex(b.index).ffill()
    ret=np.lib.stride_tricks.sliding_window_view(b.spot.pct_change().to_numpy()[1:-1],250)
    sig=pd.DataFrame([volatilities(x) for x in ret],index=b.index[250:-1])
    # Both losses are convex in the spot shock. Top 1001 order statistics
    # are contained in the union of the two extreme sets, even for q < 0.
    z=np.sort(np.random.default_rng(42).standard_normal(100000))
    tails=np.r_[z[:1001],z[-1001:]]
    def quant(y):
        p=np.partition(y,[-1001,-1000],axis=1)
        return p[:,-1001]*.99+p[:,-1000]*.01
    frames=[]
    for method,w in old.groupby('method'):
        p=w.set_index('date').copy()
        assert p.index.equals(sig.index) and (p.next_date==b.index[251:]).all()
        p['sigma']=sig[method]
        p[['delta','gamma']]=b[['delta','gamma']]
        h=p.sigma*b.loc[p.index,'spot']
        p['delta_normal']=p.delta.abs()*Z*h
        p['delta_gamma']=p.delta_normal-.5*p.gamma*(Z*h)**2
        p['partial_symmetric']=Z*np.hypot(p.delta*h,p.gamma*h*h/np.sqrt(2))
        p['cornish_fisher']=p.partial_symmetric/Z*co
        for i in range(0,len(p),128):
            ix=p.index[i:i+128]
            x=b.loc[ix]
            def col(key):
                return x[key].to_numpy()[:,None]
            ds=h.loc[ix].to_numpy()[:,None]*tails
            s=col('spot')+ds
            assert s.min()>0
            part=-col('delta')*ds-.5*col('gamma')*ds**2
            t=(x.expiry-p.loc[ix,'next_date']).dt.days.to_numpy()[:,None]/365
            assert t.min()>=0
            full=-col('n')*ds
            for j in ['1','2']:
                strike=col('k'+j)
                v=col('iv'+j)*np.sqrt(t)
                d=(np.log(s/strike)+(col('rate')-col('q'))*t)/np.where(t==0,1,v)+v/2
                c=s*np.exp(-col('q')*t)*ndtr(d)-strike*np.exp(-col('rate')*t)*ndtr(d-v)
                full+=col('n')/2*(np.where(t==0,np.maximum(s-strike,0),c)-col('call'+j))
            p.loc[ix,'partial_mc']=quant(part)
            p.loc[ix,'full_mc']=quant(full)
        np.testing.assert_allclose(p.loss,-b.pnl.shift(-1).loc[p.index])
        np.testing.assert_allclose(p.level,b.nav.loc[p.index])
        assert (p.valid==(p.loss.notna() & p[MODELS].notna().all(axis=1))).all()
        for m in MODELS:
            p[m+'_hit']=(p.loss>p[m]).astype('boolean').where(p.valid)
        frames.append(p.reset_index())
    return pd.concat(frames,ignore_index=True)


def main(root):
    b=pd.read_csv(BASE/'daily.csv',index_col='date',parse_dates=['date','expiry'])
    a=pd.read_csv(BASE/'legs.csv',parse_dates=['date','expiry'])
    old=pd.read_csv(BASE/'forecasts.csv',parse_dates=['date','next_date'])
    anchors,counts=estimate(root,b)
    assert counts.min()>=3
    anchors=anchors[anchors.dist<=.03]
    anchors.to_csv(OUT/'anchors.csv',index=False)
    g=anchors.groupby('date').A_i
    b['pairs']=g.size()
    b['A']=g.median()
    b['mad']=g.apply(lambda x:(x-x.median()).abs().median())
    b['F']=b.A*np.exp(b.rate*b.dte/365)
    b['basis_bp']=(b.A/b.spot-1)*10000
    b['q']=-np.log(b.A/b.spot)*365/b.dte
    parity=pd.read_csv('runs/R009/chain/parity.csv',parse_dates=['date'])
    err=(parity.A_t-parity.date.map(b.A)).abs()
    print('parity',err.describe())
    assert err.max()<1e-8
    cols=['theory']+G
    zero=greeks(a,0)
    print((zero-a[cols]).abs().max())
    np.testing.assert_allclose(zero,a[cols],atol=1e-9)
    for j in [1,2]:
        leg=a.iloc[j-1::2].set_index('date')
        np.testing.assert_allclose(leg.strike,b['k'+str(j)])
        b['call'+str(j)]=leg.theory
    ref=predict(b.assign(q=0),old)
    fields=['sigma','delta','gamma','partial_symmetric']+MODELS
    print('control',(ref[fields]-old[fields]).abs().max())
    np.testing.assert_allclose(ref[fields],old[fields],atol=1e-8,rtol=1e-9)
    a['q']=a.date.map(b.q)
    a[cols]=greeks(a,a.q)
    b[G]=a[G].mul(a.quantity,axis=0).groupby(a.date).sum()
    b.delta+=b.n
    for j in [1,2]:
        b['call'+str(j)]=a.iloc[j-1::2].set_index('date').theory
    f=predict(b,old)
    for name,df in [('daily',b.reset_index()),('legs',a),('forecasts',f)]:
        df.to_csv(OUT/(name+'.csv'),index=False)
    print(f.groupby('method')[[m+'_hit' for m in MODELS]].sum().to_string())

if __name__=='__main__':
    main(Path(sys.argv[1]))
