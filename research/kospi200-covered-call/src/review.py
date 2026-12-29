"""Post-run diagnostics. Keep the original evaluation panel unchanged."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import ndtri
from src.empirical import MODELS, G
from src.risk.lee import call

out = Path(sys.argv[1])
b = pd.read_csv(out/'daily.csv',parse_dates=['date','expiry']).set_index('date')
a = pd.read_csv(out/'legs.csv',parse_dates=['date'])
f = pd.read_csv(out/'forecasts.csv',parse_dates=['date','next_date'])
assert b.index.is_unique and b.index.is_monotonic_increasing
assert (a.groupby('date').size()==2).all() and (b.expiry>b.index).all()
assert (b.expiry.shift()[b.roll].iloc[1:]==b.index[b.roll][1:]).all()
for name in G[1:]:
    net = (a[name]*a.quantity).groupby(a.date).sum()
    if name=='delta':
        net += b.n
    np.testing.assert_allclose(net,b[name],atol=1e-12)
for method,w in f.groupby('method'):
    assert (w.date.to_numpy()==b.index[250:-1]).all()
    assert (w.next_date.to_numpy()==b.index[251:]).all()
    np.testing.assert_allclose(w.loss,-np.diff(b.benchmark)[250:],atol=1e-10)
    # At full coverage, next portfolio value increases with spot, so use left spot quantile.
    analytic = []
    for x in w.itertuples():
        p = b.loc[x.date]
        ds = ndtri(.01)*p.spot*x.sigma
        loss = -p.n*ds
        for k,v in ((p.k1,p.iv1),(p.k2,p.iv2)):
            c0 = call(p.spot,k,p.dte/365,v,p.rate,0)[0]
            c1 = call(p.spot+ds,k,(p.expiry-x.next_date).days/365,v,p.rate,0)[0]
            loss += p.n/2*(c1-c0)
        analytic.append(loss)
    f.loc[w.index,'full_exact'] = analytic
d = b[['benchmark','roll','mark_proxy','iv_proxy']].copy()
d['residual_move_bp'] = b.residual.diff()/b.benchmark.shift()*10000
d.loc[b.roll,'residual_move_bp'] = np.nan
d['mark_pair'] = b.mark_proxy|b.mark_proxy.shift(fill_value=False)
d.to_csv(out/'tracking.csv')
print(d.groupby([d.index.year==2026,d.mark_pair]).residual_move_bp.agg(['count',lambda s:s.abs().mean()]))
rows=[]
for method,w in f.groupby('method'):
    print(method,'max MC error bp',((w.full_mc-w.full_exact)/w.level*1e4).abs().max(),
          'hit changes',((w.full_mc<w.loss)!=(w.full_exact<w.loss)).sum())
    for label,sub in {'all':w,'pre2026':w[w.next_date.dt.year<2026],
                      '2026':w[w.next_date.dt.year==2026],
                      'direct_iv':w[~w.iv_proxy],'roll':w[w.roll_next]}.items():
        for m in MODELS+['full_exact']:
            hits = sub.loss>sub[m]
            floor = sub.loss>sub[m].clip(lower=0)
            score = ((sub.loss-sub[m])*(hits.astype(float)-.01)/sub.level*10000).mean()
            assert score >= 0
            rows.append([method,label,m,len(sub),hits.sum(),hits.mean(),floor.sum(),score])
pd.DataFrame(rows,columns='method sample model n hits pf floored_hits quantile_score_bp'.split()).to_csv(out/'robustness.csv',index=False)
for m in MODELS:
    f[m+'_hit'] = f.loss>f[m]
f.to_csv(out/'audit.csv',index=False)
