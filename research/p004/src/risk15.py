"""R015. Daily paths, expanding monthly forecasts, no use of future labels at refit."""
from ml14 import ROOT,S,pd,np,base,breadth,lgb,RandomForestRegressor,minimize,expit
from event11 import firstpart,prices
from concurrent.futures import ProcessPoolExecutor
R=ROOT/'runs/R015'
D=S/'R015'
tags=['observed','supplemental']
names=['market5','raw','hedged']
models=['hist','stat','ewma','forest','boost']
fields='V p0 p3 p5 q05 q10 e05 e10'.split()
features=base+breadth+['h1','h5','h22']

def build(tag,lut):
    d=pd.read_csv(S/'R009'/f'{tag}.csv')
    p=pd.read_csv(S/'R007'/f'{tag}_positions.csv',dtype={'ticker':str})
    groups={(s,k):g.ticker.tolist() for (s,k),g in p.groupby(['signal','group_id']) if k in [1,5]}
    f=pd.read_csv(S/'R013'/f'{tag}.csv')
    mr=d.market.values;cash=d.cash.values;signals=d.signal.values;gap=d.a.values
    dates=[signals[0],d.prev.iloc[0]]+d.date.tolist()
    assert dates[:-6]==f.signal.tolist() and dates[1:-5]==f.entry.tolist() and dates[6:]==f.exit.tolist()
    x=np.zeros((len(f),5,3))
    for i in range(len(f)):
        x[i,:,0]=mr[i:i+5]*1e4
        j=i
        while j<i+5:
            k=j+1
            while k<i+5 and signals[k]==signals[j]:k+=1
            a,b=[firstpart(groups[signals[j],q],dates[j+1],dates[j+2:k+2],lut)[0] for q in [1,5]]
            h=np.diff(np.cumprod(1+mr[j:k])-np.cumprod(1+cash[j:k]),prepend=0)
            x[i,j-i:k-i,1]=b-a
            x[i,j-i:k-i,2]=b-a-1e4*gap[j]*h
            j=k
    np.testing.assert_allclose((np.prod(1+x[:,:,0]/1e4,1)-1)*1e4,f.market5,rtol=0,atol=1e-7)
    np.testing.assert_allclose(x[:,:,1:].sum(1),f[names[1:]],rtol=0,atol=1e-7)
    prev=np.load(S/'R011'/f'{tag}.npy')
    np.testing.assert_allclose(x[:len(prev),:,1:].cumsum(1),prev[:,:5,2:],rtol=0,atol=1e-7)
    np.save(D/f'{tag}_paths.npy',x)
    rows=[]
    for j,key in enumerate(names):
        z=f[['signal','entry','exit','missed','review','locked']+base+breadth].copy()
        z['target']=key;z['y']=f[key];z['V']=(x[:,:,j]**2).sum(1)
        past=pd.Series((mr*1e4 if j==0 else d[key].values)**2,index=d.date)
        for k in [1,5,22]:
            z['h'+str(k)]=np.log1p(past.rolling(k).mean().reindex(f.signal).values)
        z['ew']=5*past.ewm(alpha=.06,adjust=False).mean().reindex(f.signal).values
        assert z.h22.isna().sum()==23
        rows.append(z.iloc[23:])
    panel=pd.concat(rows,ignore_index=True)
    assert np.isfinite(panel[features+['V','ew','y']]).all().all()
    panel.to_csv(D/f'{tag}_panel.csv',index=False)

def tails(y,w):
    # Rows of w are probability masses on the training observations.
    ix=y.argsort();v=y[ix];c=np.cumsum(w[:,ix],axis=1)
    result={}
    for label,a in [('05',.05),('10',.10)]:
        j=(c>=a-1e-13).argmax(1)
        q=v[j]
        result['q'+label]=q
        result['e'+label]=q-(w*np.maximum(q[:,None]-y,0)).sum(1)/a
    return result

def probs(y):
    return np.array([y<0,y<=-300,y<=-500],float).T

def fhs(y,fit,forecast):
    u=y/np.sqrt(fit)
    s=np.sqrt(forecast)
    res={'V':forecast}
    for k,a in tails(u,np.full((1,len(y)),1/len(y))).items():res[k]=a*s
    for k,p in zip(fields[1:4],probs(s[:,None]*u).mean(0).T):res[k]=p
    return res

def linear(x,z,y,alpha=None):
    u=np.column_stack([np.ones(len(x)),x]);w=np.column_stack([np.ones(len(z)),z])
    if alpha is None and y.std()==0:return np.full(len(z),y.mean())
    scale=1 if alpha is None else y.std()
    def loss(b):
        r=u@b
        if alpha is None:
            val=np.logaddexp(0,r)-r*y;grad=expit(r)-y
        else:
            r=r-y/scale
            val=.01*np.logaddexp(0,r/.01)-alpha*r;grad=expit(r/.01)-alpha
        penalty=.01 if alpha is None else 0
        return val.mean()+penalty*(b[1:]@b[1:])/2,u.T@grad/len(y)+penalty*np.r_[0,b[1:]]
    sol=minimize(loss,np.zeros(u.shape[1]),jac=True,method='L-BFGS-B',options={'ftol':1e-11,'maxiter':800})
    assert sol.success,sol.message
    return expit(w@sol.x) if alpha is None else scale*(w@sol.x)

def forest(x,z,y,v):
    a=np.column_stack([y,np.log(v)])
    rf=RandomForestRegressor(n_estimators=64,max_depth=4,min_samples_leaf=.04,max_features=.7,
        random_state=4001,n_jobs=1).fit(x,(a-a.mean(0))/a.std(0))
    ids=rf.apply(np.vstack([x,z]))
    w=np.zeros((len(z),len(y)))
    for leaf in ids.T:
        train=leaf[:len(y)];test=leaf[len(y):]
        counts=np.bincount(train)
        w+=(test[:,None]==train)/counts[test,None]
    w/=ids.shape[1]
    np.testing.assert_allclose(w.sum(1),1)
    return dict(V=w@v,**dict(zip(fields[1:4],(w@probs(y)).T)),**tails(y,w))

def boost(x,y,z,binary=False):
    if y.std()==0:return np.full(len(z),y.mean())
    mod=lgb.train(dict(num_threads=1,objective='binary' if binary else 'regression',learning_rate=.04,
        max_depth=2,num_leaves=4,lambda_l2=5,min_data_in_leaf=max(10,int(len(y)*.03)),seed=4001,
        verbosity=-1,force_col_wise=True,deterministic=True),lgb.Dataset(x,label=y),num_boost_round=60)
    return mod.predict(z,num_threads=1)

def forecast(tr,te):
    n=len(tr);m=len(te);y=tr.y.values;v=tr.V.values
    x=tr[features].values;z=te[features].values
    u=(x-x.mean(0))/x.std(0);w=(z-x.mean(0))/x.std(0)
    az=np.vstack([x,z]);har=np.column_stack([np.ones(n+m),az[:,-3:]])
    def scaled(logv):
        a=np.exp(logv)
        a*=np.mean(v/a[:n])
        return fhs(y,a[:n],a[n:])
    results={'hist':fhs(y,v.mean(),np.full(m,v.mean())),
             'ewma':fhs(y,tr.ew.values,te.ew.values),
             'stat':scaled(har@np.linalg.lstsq(har[:n],np.log(v),rcond=None)[0]),
             'forest':forest(x,z,y,v),'boost':scaled(boost(x,np.log(v),az))}
    for j,key in enumerate(['stat','boost']):
        pr=[boost(x,b,z,True) if j else linear(u,w,b) for b in probs(y).T]
        results[key].update(zip(fields[1:4],np.sort(pr,axis=0)[::-1]))
    out=te[['target','signal','entry','exit','y','V']].copy()
    out['last_exit']=tr.exit.iloc[-1];out['train_n']=n
    for key,res in results.items():
        for col in fields:out[key+'_'+col]=res[col]
    out[['qr_q05','qr_q10']]=np.sort(np.column_stack([linear(u,w,y,a) for a in [.05,.10]]),axis=1)
    return out

def job(args):
    tag,month=args
    df=pd.read_csv(D/f'{tag}_panel.csv')
    rows=[]
    for key,g in df.groupby('target'):
        te=g[g.signal.str[:7]==month]
        tr=g[g.exit<te.signal.iloc[0]]
        assert len(tr)+23>=252
        rows.append(forecast(tr,te))
    return pd.concat(rows)

if __name__=='__main__':
    D.mkdir(exist_ok=True)
    lut=prices()
    for tag in tags:build(tag,lut)
    del lut
    with ProcessPoolExecutor(max_workers=5) as pool:
        for tag in tags:
            old=pd.read_csv(S/'R014'/f'{tag}.csv')
            dates=sorted(old.signal.unique())
            tasks=[(tag,month) for month in sorted(set(d[:7] for d in dates))]
            pred=pd.concat(pool.map(job,tasks)).sort_values(['target','signal'])
            assert np.isfinite(pred.select_dtypes('number')).all().all()
            for key,g in pred.groupby('target'):
                a=old[old.target==key].sort_values('signal')
                assert g.signal.tolist()==dates==a.signal.tolist()
                np.testing.assert_allclose(g.y,a.actual,rtol=0,atol=1e-7)
            pred.to_csv(D/f'{tag}.csv',index=False)
            print(tag,len(pred),pred.signal.min(),pred.signal.max(),pred.train_n.min(),pred.train_n.max(),flush=True)

