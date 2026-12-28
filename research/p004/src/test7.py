from sort7 import *
import pandas as pd,math
def boot(x,k):
    n=len(x)
    start=np.random.default_rng(4001).integers(n,size=(10000,(n+k-1)//k))
    idx=((start[:,:,None]+np.arange(k))%n).reshape(10000,-1)[:,:n]
    b=x[idx].mean(axis=1);mu=x.mean()
    assert np.isfinite(b).all()
    return [*np.quantile(b,[.025,.975]),(1+sum(b-mu>=mu))/10001]
def nw(x):
    y=x-x.mean();n=len(x)
    v=y@y+2*sum((1-j/7)*(y[:-j]@y[j:]) for j in range(1,7))
    return x.mean()*n/math.sqrt(v)
def load(tag):
    loc=B if tag=='dev' else A
    return [pd.read_csv(loc/f'{tag}_{f}.csv',dtype={'ticker':str,'final_code':str}) for f in ['positions','legs','months','daily']]
def verify(tag):
    p,l,m,d=load(tag)
    assert not p.duplicated(['signal','ticker']).any()
    assert (p.groupby('signal').size()>=100).all()
    assert p.equals(p.sort_values(['signal','downside','ticker']))
    assert np.array_equal(p.group_id,1+5*p.groupby('signal').cumcount()//p.groupby('signal').ticker.transform('size'))
    assert np.allclose(p.groupby(['signal','group_id']).weight.sum(),1)
    assert np.allclose(l.groupby(['signal','group_id']).ret.mean().unstack(),m[['q1','q2','q3','q4','q5']],atol=1e-12,rtol=0)
    assert np.allclose(d.groupby('signal').spread_pnl.sum(),m.spread,rtol=0,atol=1e-12)
    for q in ['q1','q2','q3','q4','q5','market']:
        assert np.allclose((1+d[q]).groupby(d.signal).prod()-1,m[q],atol=1e-12,rtol=0)
    assert not d.date.duplicated().any() and (m.exit[:-1].values==m.entry[1:].values).all()
    assert (d.date>d.signal.map(m.set_index('signal').entry)).all()
    assert (d.date<=d.signal.map(m.set_index('signal').exit)).all()
    assert (l.loc[~l.bought,'ret']==0).all()
    assert np.allclose(m.q5-m.q1,m.spread)
    return p,l,m,d
def turnover(p,l,m):
    # Absolute traded notional per original unit at both boundaries. Reset sample at both ends.
    prev={1:{},5:{}};trades=[]
    for day in m.signal:
        fee=0.
        for q in (1,5):
            h=l[(l.signal==day)&(l.group_id==q)]
            w=1/len(h)
            new={r.ticker:w for r in h.itertuples() if r.bought}
            fee+=sum(abs(new.get(t,0)-prev[q].get(t,0)) for t in new.keys()|prev[q].keys())
            v=defaultdict(float)
            for r in h.itertuples():
                if r.bought:v[r.final_code]+=w*(1+r.ret)
            prev[q]=v
        trades.append(fee)
    trades[-1]+=sum(sum(v.values()) for v in prev.values())
    return np.array(trades)
def summarize(tag,sample,cutoff=''):
    p,l,m,d=verify(tag)
    if cutoff:m=m[m.entry>=cutoff]
    d=d[d.signal.isin(m.signal)]
    p=p[p.signal.isin(m.signal)]
    x=m.spread.to_numpy()
    stats=[]
    for q in range(1,6):
        col='q'+str(q)
        r=m[col].values
        wealth=np.cumprod(np.r_[1,1+r])
        u=p[p.group_id==q]
        y=d[d.market<d.market.mean()]
        stats.append([sample,q,len(r),u.downside.mean(),u.beta.mean(),u.upside.mean(),y[col].cov(y.market)/y.market.var(),r.mean(),wealth[-1]**(12/len(r))-1,r.std(ddof=1)*np.sqrt(12),min(wealth/np.maximum.accumulate(wealth)-1),np.mean(r>0),np.mean(r-m.market)])
    blocks=[[sample,k,*boot(x,k)] for k in (6,3,12)]
    yrs=m.entry.str[:4]
    loo=[[sample,y,x[yrs!=y].mean()] for y in sorted(set(yrs))]
    cost=turnover(p,l,m)
    summary=[sample,len(x),m.entry.iloc[0],m.exit.iloc[-1],x.mean(),x.std(ddof=1),nw(x),np.mean(x>0),*blocks[0][2:],int((m.tail_locked>0).sum()),int((m.tail_flagged>0).sum()),int(m.tail_cash.sum()),cost.mean(),*[np.mean(x-cost*b/10000) for b in (10,25,50)]]
    print(summary)
    return stats,blocks,loo,[summary]
if __name__=='__main__':
    allresults=[summarize('dev','development')]
    if not dev:
        allresults.extend([summarize('observed','primary'),summarize('supplemental','extension'),summarize('supplemental','confirmation','2020')])
        p,l,m,d=load('supplemental')
        for left,right in zip(load('observed'),[p,l,m,d]):
            pd.testing.assert_frame_equal(left,right[right.signal.isin(left.signal)].reset_index(drop=True),check_dtype=False)
        for left,right in zip(load('dev'),[p,l,m,d]):
            pd.testing.assert_frame_equal(left,right[right.signal.isin(left.signal)].reset_index(drop=True),check_dtype=False)
    for i,(name,fields) in enumerate([('quintiles','sample q n downside beta upside realized_down mean cagr annual_vol mdd positive active'),('blocks','sample length low high one_sided_p'),('omit_year','sample removed mean'),('result','sample n start end mean sd nw_t win low high one_sided_p locked_months review_months cash_slots traded_notional net10 net25 net50')]):
        save(B/(('dev_' if dev else '')+name+'.csv'),fields,[row for v in allresults for row in v[i]])
