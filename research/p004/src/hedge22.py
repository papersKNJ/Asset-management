"""R022. Distinct frozen stock selection and hedge estimation. No re-ranking."""
from pathlib import Path
from market21 import S,ROOT,np,pd,inputs,duckdb,same
from retest20 import inference
R=ROOT/'runs/R022'
D=S/'R022'
B=S/'R021'
A=ROOT/'data/raw/R022'
methods=['ols252','ols63','ols126','ew63','shrink','direct126','direct252','scaled']
def slope(x,y):
    x=np.asarray(x); y=np.asarray(y)
    a=x-x.mean()
    return a@y/(a@a)
def holm(p):
    p=np.array(p);order=p.argsort()
    return np.minimum(1,np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)))[order.argsort()]
def read(f):
    return pd.read_csv(f,dtype={'ticker':str})
def estimates():
    p=read(B/'market_positions.csv')
    k=['signal','ticker']
    inc=read(S/'R020/increments.csv').query("type=='within'").merge(p[k+['signed']],on=k,validate='m:1')
    adjust=(inc.correction*inc.signed*1e4).groupby(inc.day).sum()
    m=read(B/'market.csv').set_index('date').market
    y=inputs().pivot(index='day',columns='ticker',values='beta_return')
    cap=duckdb.sql(f"""select ticker,d::varchar as day,cap from '{S.as_posix()}/R004/daily.parquet'
        where d between '2012-01-01' and '2026-01-02' """).df().pivot(index='day',columns='ticker',values='cap').reindex(y.index).shift(1)
    h=read(B/'historical_daily.csv').set_index('date')
    rows=[]; mids=[]
    for sig,g in p.groupby('signal'):
        dates=m.loc[:sig].tail(252).index
        x=m.loc[dates].values
        z=y.loc[dates,g.ticker].values
        def estimate(n,half=False):
            xx=x[-n:,None];yy=z[-n:]
            w=np.isfinite(yy).astype(float)
            ok=w.sum(0)>=np.ceil(.75*n)
            if half:w*=np.power(.5,np.arange(n-1,-1,-1)/63)[:,None]
            u=xx-(w*xx).sum(0)/np.maximum(w.sum(0),1e-10)
            den=(w*u*u).sum(0)
            ok&=den>1e-14
            b=np.divide(np.nansum(w*u*yy,axis=0),den,out=g.beta.values.copy(),where=ok)
            if n==252 and not half:same(b,g.beta)
            return g.signed.values@b,int((~ok&(g.signed.values!=0)).sum())
        base,_=estimate(252)
        s63,f63=estimate(63);s126,f126=estimate(126);ew,_=estimate(252,True)
        rows.append([sig,base,s63,s126,ew,base*2/3,f63,f126])
        mid=g.loc[g.group_id.between(2,4),'ticker']
        dt=h.index[h.signal==sig]
        z=y.loc[dt,mid]
        c=cap.loc[dt,mid]
        valid=z.notna()&c.gt(0)
        assert valid.sum(axis=1).min()>=len(mid)*.8
        gap=z.where(valid).mean(axis=1)-(z*c).where(valid).sum(axis=1)/c.where(valid).sum(axis=1)
        mids.append(pd.DataFrame({'middle':1e4*gap,'n_middle':valid.sum(axis=1)}))
    b=pd.DataFrame(rows,columns='signal ols252 ols63 ols126 ew63 shrink fallback63 fallback126'.split()).set_index('signal')
    mid=pd.concat(mids)
    for sample in ['expanded','historical']:
        d=read(B/f'{sample}_daily.csv').set_index('date').join(mid)
        d['unadjusted']=d.marked-adjust.reindex(d.index,fill_value=0)
        c=b.loc[d.signal.unique()].copy()
        c.index.name='signal'
        dates=[]
        for sig,row in c.iterrows():
            past=d.loc[:sig].tail(252)
            assert past.empty or past.index.max()<=sig
            dates.append([sig,len(past),past.index.max() if len(past) else ''])
            for n in [126,252]:
                q=past.tail(n)
                c.loc[sig,'direct'+str(n)]=slope(q.market_pnl,q.unadjusted) if len(q)==n else row.shrink
            c.loc[sig,'scaled']=row.ols252*slope(past.hedge,past.unadjusted) if len(past)==252 else row.shrink
        c=c.join(pd.DataFrame(dates,columns=['signal','history','last']).set_index('signal'))
        c['future']=[slope(g.market_pnl,g.raw) for _,g in d.groupby('signal')]
        c['entry']=d.groupby('signal').entry.first()
        c.to_csv(D/f'{sample}_hedges.csv')
        d=d.join(c[methods+['history']],on='signal')
        same(d.ols252,d.hedge_beta)
        same(d.ols252*d.market_pnl,d.hedge)
        d['controlled']=d.raw-d.direct252*d.market_pnl
        assert d.notna().all().all()
        d.to_csv(D/f'{sample}_daily.csv')
def draws(n,k):
    a=np.random.default_rng(4001).integers(n,size=(10000,(n+k-1)//k))
    return ((a[:,:,None]+np.arange(k))%n).reshape(len(a),-1)[:,:n]
def beta_paths(d,ys,draw):
    im=pd.factorize(d.signal)[0]
    x=d.market_pnl.values
    n=im.max()+1
    counts=np.zeros((len(draw),n))
    np.add.at(counts,(np.arange(len(draw))[:,None],draw),1.)
    w=np.vstack([np.ones(n),counts])
    z=np.column_stack([np.ones(len(x)),x,x*x,ys,ys*x[:,None]])
    vals=w@pd.DataFrame(z).groupby(im).sum().values
    cnt,s,q=vals[:,:3].T
    sy,xy=np.split(vals[:,3:],2,axis=1)
    return (xy-sy*(s/cnt)[:,None])/(q-s*s/cnt)[:,None]
def point(row):
    return [row[0],*np.quantile(row[1:],[.025,.975]),(1+(row[1:]>=2*row[0]).sum())/len(row)]
def evaluate(sample):
    d=read(D/f'{sample}_daily.csv')
    c=read(D/f'{sample}_hedges.csv')
    x=d.market_pnl.values
    variants=[('raw',0.)]+[(v,r) for v in methods for r in [.5,.75,1.,1.25]]
    h=np.column_stack([d[v].values*r for v,r in variants])
    y=d.raw.values[:,None]-h*x[:,None]
    monthly=pd.DataFrame(y).groupby(d.signal).sum().values
    draw=draws(len(c),6)
    betas=beta_paths(d,y,draw)
    means=np.vstack([monthly.mean(0),monthly[draw].mean(axis=1)])
    grid=[];tails=[]
    for j,(v,r) in enumerate(variants):
        z=y[:,j]
        error=c.future-(c[v]*r if r else 0.)
        dn=x<0
        grid.append([sample,v,r,h[:,j].mean(),*point(betas[:,j])[:3],slope(x[dn],z[dn]),slope(x[~dn],z[~dn]),
                     error.mean(),np.sqrt((error**2).mean()),(error<0).mean(),z.std(ddof=1),*point(means[:,j]),
                     np.mean(np.abs(np.diff(h[:,j][~d.signal.duplicated()])))])
        for frac in [.01,.05,.10]:
            flag=d.market.rank(method='first').values<=int(len(d)*frac)
            u=z[~flag];w=z[flag];neg=np.minimum(z,0)
            tails.append([sample,v,r,frac,len(w),u.mean(),100*(u>0).mean(),w.mean(),100*neg[flag].sum()/neg.sum(),
                          -w.mean()-u[u>0].mean(),u.sum()/len(c),w.sum()/len(c)])
    m=read(B/f'{sample}_monthly.csv').set_index('signal')[['spread','delta','raw','hedged']]
    m['controlled']=d.groupby('signal').controlled.sum()
    m['old_minus_new']=m.hedged-m.controlled
    m.to_csv(D/f'{sample}_monthly.csv')
    orig=d.copy()
    d['hedged']=d.controlled
    tests=[];summary=[]
    for k in [6,3,12]:
        dr=draws(len(m),k)
        sub=d[['hedged','raw']].copy()
        sub['old']=orig.hedged
        b=beta_paths(d,sub.values,dr)
        def loss(v):
            a=(c.future-c[v]).values**2
            return np.sqrt(np.r_[a.mean(),a[dr].mean(axis=1)])
        z=[('negative_old_beta',-b[:,2]),('abs_beta_gain',abs(b[:,2])-abs(b[:,0])),
           ('rmse_gain',loss('ols252')-loss('direct252')),('new_beta',b[:,0])]
        ratio=b[:,1]/(b[:,1]-b[:,2])
        z.extend([('expost_ratio',ratio),('linear_plus',b[:,0]-b[:,2]),('linear_minus',-b[:,0]-b[:,2])])
        t,_=inference(sample,m,d,k)
        t['metric']=t.metric.str.replace('hedged_','controlled_')
        aux=pd.DataFrame([[sample,k,len(m),len(d),name,*point(v)] for name,v in z],columns=t.columns)
        aux.loc[aux.metric.isin(['new_beta','expost_ratio']),'p']=np.nan
        tests.extend([t,aux])
        p=t.set_index('metric').p
        vals=[aux.p.iloc[:3].max(),p.loc[['spread','delta','controlled']].max(),p.iloc[-10:].max()]
        summary.append([sample,k,*vals,*holm(vals),p.iloc[-5:].max()])
    warm=[]
    for v in methods:
        ok=c.history>=252
        z=orig[orig.history>=252]
        res=z.raw-z[v]*z.market_pnl
        warm.append([sample,v,len(z),ok.sum(),c[ok].entry.min(),slope(z.market_pnl,res),
                     np.sqrt(((c.future-c[v])[ok]**2).mean()),res.sum()/ok.sum()])
    return grid,tails,tests,summary,warm
def main():
    estimates()
    a,b,c,e,f=map(lambda seq:sum(seq,[]),zip(evaluate('expanded'),evaluate('historical')))
    for rows,name,head in [(a,'grid','sample method scale hedge_mean beta low high down up bias rmse over daily_sd mean_bp mean_low mean_high p_positive turnover'),
        (b,'tails','sample method scale frac count normal win crash loss_share severity normal_month crash_month'),
        (e,'holm','sample block H013 H001plus H002 adj13 adj1 adj2 controlled_only'),
        (f,'warm','sample method days months first beta rmse mean_bp')]:
        pd.DataFrame(rows,columns=head.split()).to_csv(R/f'{name}.csv',index=False)
    pd.concat(c).to_csv(R/'tests.csv',index=False)
    print('PASS',len(a),'grid rows',len(b),'tail rows')
if __name__=='__main__':main()
