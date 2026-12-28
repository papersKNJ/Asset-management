"""R016. One signal per close, five concurrent equal-capital sleeves."""
from risk15 import ROOT,S,np,pd,prices,tags
from scipy.sparse import coo_matrix
R=ROOT/'runs/R016'
D=S/'R016'
models=['fixed','rv22','ewma','har','rf','lgb','es_har','es_rf','es_lgb']
targets=['raw','hedged']
mult=2.062713

def read(tag,key):
    f=pd.read_csv(S/f'R015/{tag}.csv')
    f=f[f.target==key].sort_values('signal').reset_index(drop=True)
    p=pd.read_csv(S/f'R015/{tag}_panel.csv')
    p=p[p.target==key].set_index('signal').loc[f.signal]
    assert f.signal.is_unique and (f.last_exit<f.signal).all() and (f.entry>f.signal).all()
    assert p.entry.tolist()==f.entry.tolist() and p.exit.tolist()==f.exit.tolist()
    for k in ['h22','missed','review','locked']:f[k]=p[k].values
    return f

def risks(f):
    a=np.column_stack([np.sqrt(5*np.expm1(f.h22.values)),
        *[np.sqrt(f[k+'_V'].values) for k in ['ewma','stat','forest','boost']],
        *[-f[k+'_e05'].values/mult for k in ['stat','forest','boost']]])
    assert np.isfinite(a).all() and (a>0).all()
    return a

def weights(a,annual=1500,cap=1.5,lag=False):
    w=np.column_stack([np.ones(len(a)),np.minimum(cap,annual*np.sqrt(5/252)/a)])
    if lag:w=np.vstack([np.ones(w.shape[1]),w[:-1]])
    return w

def ledger(tag,f,lut):
    """Sparse matrix per date and security. Columns are originating vintages."""
    n=len(f);d=pd.read_csv(S/f'R009/{tag}.csv')
    i=d.prev.tolist().index(f.entry.iloc[0])
    d=d.iloc[i:i+n+4].reset_index(drop=True)
    dates=[d.prev.iloc[0]]+d.date.tolist()
    assert dates[:-5]==f.entry.tolist() and dates[5:]==f.exit.tolist()
    p=pd.read_csv(S/f'R007/{tag}_positions.csv',dtype={'ticker':str})
    baskets={(s,k):g.ticker.tolist() for (s,k),g in p.groupby(['signal','group_id']) if k in [1,5]}
    sig=d.signal.values;mr=d.market.values;gap=d.a.values;cash=d.cash.values
    orders=[];hedge=[];short=[];flags=[];ids={}
    test=np.zeros((n,5,2))
    for i in range(n):
        j=i;miss=ill=review=0
        while j<i+5:
            stop=j+1
            while stop<i+5 and sig[stop]==sig[j]:stop+=1
            for q,sign in [(1,-1),(5,1)]:
                group=baskets[sig[j],q]
                for ticker in group:
                    if not lut[ticker,dates[j]][0]:
                        miss+=1
                        continue
                    value=sign/len(group)
                    orders.append((dates[j],ticker,i,value))
                    for b in range(j,stop):
                        if sign<0:short.append((b,i,-value))
                        _,r,h,state,succ=lut[ticker,dates[b+1]]
                        assert r is not None and state!='after_exit'
                        review+=int(h is None)
                        test[i,b-i,0]+=value*r*1e4
                        value*=1+r
                        if state=='stock_exit':ticker=succ
                    ill+=int(not lut[ticker,dates[stop]][0])
                    orders.append((dates[stop],ticker,i,-value))
            m=np.cumprod(1+mr[j:stop])
            hedge.extend([(j,i,-gap[j]),(stop,i,gap[j]*m[-1])])
            test[i,j-i:stop-i,1]=-1e4*gap[j]*np.diff(m-np.cumprod(1+cash[j:stop]),prepend=0)
            j=stop
        flags.append((miss,bool(review),bool(ill)))
    test[:,:,1]+=test[:,:,0]
    assert np.array_equal(np.asarray(flags),f[['missed','review','locked']].values)
    a=pd.read_csv(S/f'R013/{tag}.csv')
    ix=pd.Index(a.signal).get_indexer(f.signal)
    assert (ix>=0).all()
    path=np.load(S/f'R015/{tag}_paths.npy')[ix,:,1:]
    np.testing.assert_allclose(test,path,atol=1e-7,rtol=0)
    def matrix(entries,height):
        row,col,v=zip(*entries)
        return coo_matrix((v,(row,col)),shape=(height,n)).tocsr()
    stock=matrix([(ids.setdefault((day,t),len(ids)),i,x) for day,t,i,x in orders],len(ids))
    daymap={dt:k for k,dt in enumerate(dates)}
    idx=[daymap[day] for day,t in ids]
    net=coo_matrix((np.ones(len(ids)),(idx,np.arange(len(ids)))),shape=(n+5,len(ids))).tocsr()
    book=(net,stock,matrix(hedge,n+5),matrix(short,n+4))
    return dates,path,book

def portfolio(path,w,book,is_hedged):
    n,k=w.shape
    unit=w/5
    gross=np.zeros((n+4,k));active=gross.copy()
    for h in range(5):
        gross[h:h+n]+=unit*path[:,h,None]
        active[h:h+n]+=unit
    net,stock,index,loan=book
    st=net@np.abs(stock@unit)
    hx=np.abs(index@unit) if is_hedged else np.zeros_like(st)
    # First opening charge belongs to first holding result. All other trades at close.
    st[1]+=st[0];hx[1]+=hx[0]
    return dict(gross=gross,active=active,stock=st[1:],index=hx[1:],loan=loan@unit)

def cost(a):
    return 10*a['stock']+a['index']+100/252*a['loan']

def tail(x):
    n=.05*len(x);h=int(n);v=np.sort(x,axis=0)
    return (v[:h].sum(0)+(n-h)*v[h])/n

def sr(x):
    return np.sqrt(252)*x.mean(0)/x.std(0,ddof=1)

def stats(x):
    v=x.std(0,ddof=1)
    c=x.cumsum(0)
    return dict(ann_pct=x.mean(0)*2.52,vol_pct=v*np.sqrt(252)/100,sharpe=sr(x),
        sortino=np.sqrt(252)*x.mean(0)/np.sqrt((np.minimum(x,0)**2).mean(0)),
        dd_pp=(c-np.maximum.accumulate(np.maximum(c,0),axis=0)).min(0)/100,
        tail_bp=tail(x),worst_bp=x.min(0),total_pp=c[-1]/100)

scenarios={'base':{},'cap1':dict(cap=1.),'target10':dict(annual=1000),'target20':dict(annual=2000),'lag':dict(lag=True)}
def build(tag,lut,smoke=False):
    scores=[];years=[];attrs=[]
    for j,key in enumerate(targets):
        f=read(tag,key)
        if smoke:f=f.iloc[:31].copy()
        if j==0:dates,paths,book=ledger(tag,f,lut)
        assert dates[:-5]==f.entry.tolist() and dates[5:]==f.exit.tolist()
        path=paths[:,:,j]
        np.testing.assert_allclose(path.sum(1),f.y,atol=1e-7)
        a=risks(f);n=len(f)
        for scenario,kw in scenarios.items():
            w=weights(a,**kw)
            p=portfolio(path,w,book,j)
            gross=p['gross'];fee=cost(p)
            np.testing.assert_allclose(gross.sum(0),f.y.values@w/5,atol=1e-6)
            if scenario=='base' and not smoke:
                ords=f[['signal','last_exit','entry','exit','missed','review','locked','y']].copy()
                ords[['risk_'+m for m in models[1:]]]=a
                ords[models]=w
                ords.to_csv(D/f'{tag}_{key}_signals.csv',index=False)
                result=[]
                for m,name in enumerate(models):
                    result.append(pd.DataFrame(dict(date=dates[1:],model=name,**{k:v[:,m] for k,v in p.items()},
                        fee=fee[:,m],net=gross[:,m]-fee[:,m])))
                pd.concat(result).to_csv(D/f'{tag}_{key}_daily.csv',index=False)
            for label,fac in ([(scenario,1),('gross',0),('double',2)] if scenario=='base' else [(scenario,1)]):
                x=gross-fee*fac
                out=stats(x)
                out.update(delta=out['sharpe']-out['sharpe'][0],mean_w=w.mean(0),cap_rate=(w==kw.get('cap',1.5)).mean(0),
                    stock_turn=p['stock'].mean(0)*252,index_turn=p['index'].mean(0)*252,
                    ann_cost=fee.mean(0)*fac*2.52,short_mean=p['loan'].mean(0))
                scores.append(pd.DataFrame(dict(tag=tag,target=key,scenario=label,model=models,n=len(x),**out)))
                if label!='base':continue
                yr=np.array([date[:4] for date in dates[1:]])
                for year in np.unique(yr):
                    sub=x[yr==year]
                    years.append(pd.DataFrame(dict(tag=tag,target=key,year=year,model=models,n=len(sub),
                        total_pp=sub.sum(0)/100,sharpe=sr(sub) if len(sub)>1 else np.nan)))
                avg=w.mean(0)
                scale=(avg-1)*gross[:,0].mean()*2.52
                timing=(gross.mean(0)-avg*gross[:,0].mean())*2.52
                drag=(fee.mean(0)-fee[:,0].mean())*2.52
                all_delta=(x.mean(0)-x[:,0].mean())*2.52
                np.testing.assert_allclose(all_delta,scale+timing-drag,atol=1e-9)
                ok=(f.missed==0)&~f.review&~f.locked
                mask=np.convolve((~ok).values.astype(int),np.ones(5),'full')==0
                clean=sr(x[mask])
                ex=np.argsort(np.abs(x[:,0]))[:-5]
                worst=sr(x[ex])
                attrs.append(pd.DataFrame(dict(tag=tag,target=key,model=models,scale=scale,timing=timing,
                    cost_change=drag,net_delta=all_delta,matched_net=out['ann_pct']-avg*out['ann_pct'][0],
                    clean_days=mask.sum(),clean_delta=clean-clean[0],ex5_delta=worst-worst[0])))
        print(tag,key,dates[0],dates[1],dates[-1],len(path),'OK',flush=True)
    return [pd.concat(g,ignore_index=True) for g in [scores,years,attrs]]

if __name__=='__main__':
    import sys
    smoke='--smoke' in sys.argv
    lut=prices()
    if smoke:build('observed',lut,True)
    else:
        out=[build(tag,lut) for tag in tags]
        for name,parts in zip(['scores','years','attribution'],zip(*out)):
            pd.concat(parts).to_csv(R/f'{name}.csv',index=False)
