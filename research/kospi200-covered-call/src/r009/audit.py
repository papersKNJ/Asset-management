"""Separate arithmetic and chain checks on R009 outputs, run from P002."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import norm,skew,kurtosis

root=Path(sys.argv[2]) if len(sys.argv)>2 else Path('runs/R009')
src=root/'chain'
for path in (root/'base').glob('*.csv'):
    assert path.read_bytes()==(src/path.name).read_bytes(),path
d=pd.read_csv(src/'mechanism.csv',index_col='date')
b=pd.read_csv('runs/R004/daily.csv',index_col='date')
a=pd.read_csv('runs/R004/legs.csv')
assert (a.loc[a.mark.notna(),'volume']>0).all()
assert (a.mark.dropna()>0).all()
np.testing.assert_allclose(d.moneyness,(b.spot*2/(b.k1+b.k2)-1).loc[d.index],atol=1e-13)
np.testing.assert_array_equal(d.m>d.room,d.hit)
z=norm.ppf(.99)
x=b.loss_rate.dropna()
w=np.lib.stride_tricks.sliding_window_view(x.to_numpy(),250)
s,k=skew(w,axis=1),kurtosis(w,axis=1)
q=z+(z*z-1)*s/6+(z**3-3*z)*k/24-(2*z**3-5*z)*s*s/36
expected=pd.Series(q,index=x.index[249:]).reindex(b.index).ffill().loc[d.index]
print('max CF error',abs(expected-d.q).max())
np.testing.assert_allclose(d.q,expected,atol=1e-8,rtol=1e-8)
prior=pd.read_csv('runs/R007/summary.csv')
for r in prior[prior.group=='money'].itertuples():
    g=d[d.money==r.value]
    assert (len(g),g.hit.sum(),g.only_close_hit.sum(),g.only_ref_hit.sum())==(r.n,r.hits,r.removed,r.added)
for path in src.glob('pairs_*.csv'):
    p=pd.read_csv(path)
    for key in ['hit','alt','normal_q','excess']:
        np.testing.assert_allclose(p[[key+'_'+j for j in ['magnitude','sign','hedge','context']]].sum(axis=1),
                                   p[key+'_diff'],atol=1e-10)
    for key in ['own','control']:
        room=p['v_'+key]-p.deep_ref_loss
        np.testing.assert_array_equal((room>=0)&(room<.1),p['flip_'+key+'_010'])
print('R007 buckets, scales, fixed shock and 24-order decomposition checked')
chain=pd.read_parquet(sys.argv[1],columns='date expiry strike cp volume close'.split(),filters=[('kind','=','monthly'),('volume','>',0),('close','>',0)])
chain.date=chain.date.dt.strftime('%Y-%m-%d')
chain.expiry=chain.expiry.dt.strftime('%Y-%m-%d')
chain=chain[chain.date.isin(b.index)].pivot(index=['date','expiry','strike'],columns='cp',values=['volume','close']).sort_index()
bounds=pd.read_csv(src/'bounds.csv')
par=pd.read_csv(src/'parity.csv',index_col='date')
results=[]
for r in bounds[bounds.tol==0].itertuples():
    for side,t in [('t',r.date),('u',r.next_date)]:
        if side=='u' and r.roll:
            assert r.status_u=='expiry'
            continue
        a0=b.loc[t]
        c=chain.loc[(t,a0.expiry)]
        K=[a0.k1,a0.k2]
        held=c['close']['C'].loc[K].mean()
        D=np.exp(-a0.rate*a0.dte/365)
        quotes=c['close']['C'].dropna()
        anchors=pd.concat([quotes[quotes.index<K[0]].tail(2),quotes[quotes.index>K[1]].head(2)])
        if len(anchors)<4:
            status='missing'
            low=high=convex=False
        else:
            slopes=np.diff(anchors)/np.diff(anchors.index)
            low=min(slopes)<-D-1e-9
            high=max(slopes)>1e-9
            convex=min(np.diff(slopes)) < -1e-9
            status='infeasible' if low or high or convex else 'ok'
        assert status==getattr(r,'status_'+side),(t,status)
        results.append((r.date,t,side,r.money,status,low,high,convex))
        both=c.dropna().drop(index=K,errors='ignore')
        near=sorted((abs(j-a0.spot),-min(both['volume'].loc[j]),j)
                   for j in both.index if abs(j-a0.spot)<=.03*a0.spot+1e-12)[:5]
        if len(near)>=3:
            A=np.median([both['close'].at[j,'C']-both['close'].at[j,'P']+D*j for _,_,j in near])
            put=c['close']['P'].loc[K].mean(skipna=False)
            np.testing.assert_allclose(held-(put+A-D*np.mean(K)),par.at[r.date,'parity_gap_'+side],
                                       atol=1e-8,rtol=1e-10,equal_nan=True)
        else:
            assert pd.isna(par.at[r.date,'A_'+side])
audit=pd.DataFrame(results,columns='date priced side money status too_steep increasing nonconvex'.split())
print('baseline endpoints',len(audit))
print(audit[audit.money=='deepITM'].groupby('side')[['too_steep','increasing','nonconvex']].sum())
audit.to_csv(root/'anchor_audit.csv',index=False)
print('OK')
