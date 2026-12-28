"""R017 v1. Run from P001. Pass vol_forecast root to reproduce all tables."""
import hashlib,sys
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
from scipy.optimize import minimize
from scipy.special import expit
out=Path(__file__).parent
if len(sys.argv)!=2:sys.exit("Pass vol_forecast root as the only argument")
print(sys.version,np.__version__,pd.__version__,scipy.__version__)
def log(f):
    print(f,hashlib.sha256(f.read_bytes()).hexdigest())
log(Path(__file__))
def read(k):
    f=out.parent/(k+'.csv')
    log(f)
    return pd.read_csv(f)
def save(t,k):
    pd.DataFrame(t).to_csv(out/(k+'.csv'),index=False)
d=read('R016/entry').set_index('roll').sort_index()
states=read('R002/states').set_index('date')
old=read('R002/ledger')
p=read('R009/paths')
risk=read('R007/risk')
base=read('R012/ledger').query("plan=='S1' and case=='main'").set_index('roll').loc[d.index]
past=read('R015/paths')
cuts=read('R015/thresholds').set_index(['year','day'])
assert d.index.is_unique and len(d)==133 and (d.known<d.index).all()
for name in 'ABC':
    b=old[(old['mod']==name)&(old.code=='XOX')].set_index('roll').loc[d.index]
    d[name]=states.loc[d.known,name].values
    assert (d[name]==b.block).all() and d[name].isin([0,1]).all()
d['flip']=old.query("mod=='B' and code=='XOX'").set_index('roll').rg
test=d[d.year>=2021]
idx=test.index
N=len(test)
assert N==68 and d.y.sum()==12 and test.y.sum()==7 and test.enter.sum()==63
save(d.reset_index(),'inputs')
rng=np.random.default_rng(17017)
I=rng.integers(N,size=(10000,N))
reset=rng.random(I.shape)<1/3
for j in range(1,N):
    I[:,j]=np.where(reset[:,j],I[:,j],(I[:,j-1]+1)%N)
W=np.zeros((10001,N))
W[0]=1
np.add.at(W,(np.arange(1,len(W))[:,None],I),1)
def ci(a,m):
    z=a[1:][np.isfinite(a[1:])]
    low,high,adjL,adjH=np.quantile(z,[.025,.975,.025/m,1-.025/m]) if len(z) else [np.nan]*4
    return dict(diff=a[0],lo=low,hi=high,adjL=adjL,adjH=adjH,valid=len(z))
def fit(tr,te,features):
    x=tr[features].to_numpy(float)
    mu=x.mean(0)
    sd=x.std(0)
    assert (sd>0).all()
    X=(x-mu)/sd
    y=tr.y.values
    def obj(b):
        a=b[0]+X@b[1:]
        e=(expit(a)-y)/len(y)
        return np.mean(np.logaddexp(0,a)-a*y)+.025*b[1:]@b[1:],np.r_[e.sum(),X.T@e+.05*b[1:]]
    res=minimize(obj,np.zeros(len(features)+1),jac=True,method='BFGS',options={'gtol':1e-8})
    assert abs(res.jac).max()<1e-6
    b=res.x
    return expit(b[0]+(te[features].values-mu)/sd@b[1:]),dict(zip(['bias']+features,b))
def scores(y,z):
    pos=y==1
    a=z[pos,None]-z[None,~pos]
    den=W[:,pos].sum(1)*W[:,~pos].sum(1)
    num=((W[:,pos]@((a>0)+.5*(a==0)))*W[:,~pos]).sum(1)
    return dict(auc=num/np.where(den>0,den,np.nan),brier=W@((z-y)**2)/N)
group=[]
for tag,q in [('full',d),('post',test)]:
    for k in 'ABC':
        for flag,g in q.groupby(k):
            group.append(dict(sample=tag,model=k,blocked=int(flag),n=len(g),events=g.y.sum(),rate=g.y.mean(),avg=g.s1.mean(),min=g.s1.min()))
save(group,'counts')
pred=[];coefs=[];models=[];deltas=[]
ctrl=['iv','rvhat','premium','absdelta','gamma','vega','theta']
for sample,loss,threshold,extra in [('S1','s1',100,[]),('expiry','expiryNet',100,[]),('deep','s1',200,[]),('VK','s1',100,['vk'])]:
    frame=d.assign(y=(d[loss]<=-threshold).astype(int))
    paths=[]
    for yr,part in test.groupby('year'):
        tr=frame[frame.expiry<part.index.min()]
        te=frame.loc[part.index]
        h=te[['year','y']].copy()
        h['prior']=tr.y.mean()
        for mod in ['base','A','B','C','ABC']:
            feats=ctrl+extra+([] if mod=='base' else list(mod))
            h[mod],co=fit(tr,te,feats)
            coefs.append(dict(sample=sample,year=yr,model=mod,n=len(tr),events=tr.y.sum(),through=tr.expiry.max(),first=part.index.min(),**co))
        paths.append(h)
    z=pd.concat(paths)
    assert z.index.equals(idx)
    pred.append(z.assign(sample=sample))
    for k in ['base','prior','A','B','C','ABC']:
        m=scores(z.y.values,z[k].values)
        models.append(dict(sample=sample,model=k,n=N,events=z.y.sum(),prob=z[k].mean(),auc=m['auc'][0],brier=m['brier'][0]))
        if k=='base':
            ref=m
        else:
            for v in m:
                deltas.append(dict(sample=sample,model=k,metric=v,**ci(m[v]-ref[v],4)))
save(pd.concat(pred).reset_index(),'predictions')
save(coefs,'fits')
save(models,'scores')
save(deltas,'increments')
print('PASS forecast')

# Simulate fills for S1, B and stops from day 0. Costs in Kp bp.
def tick(px):return .01 if px<10 else .05
rows=[]
for roll,g in p[p.roll.isin(idx)].groupby('roll'):
    g=g.reset_index(drop=True)
    b=g.iloc[0]
    a=d.loc[roll]
    e=len(g)-1
    assert np.array_equal(g.day,np.arange(e+1))
    s=states.loc[a.known:a.expiry]
    assert np.array_equal(s.index[1:],g.date)
    def first(x):
        hit=np.flatnonzero(x)
        return int(hit[0]) if len(hit) else 99
    flip=first(np.diff(s.B.values[:-1])==1)
    assert (flip if flip<99 else -1)==a.flip
    valid=(g.minvol>5)&g.closeok&(g.day>0)&(g.day<e)
    theta=first(valid&g.S1pass)
    gap=(g.S1goal-g.gain)*1e4/b.Kp
    loss=-g.gain*1e4/b.Kp
    cut=cuts.loc[int(a.year)]
    good=valid&(g.day<=12)&(gap>0)
    stop=first(good&(gap>=g.day.map(cut.gap)))
    simple=first(good&(loss>=g.day.map(cut.loss.clip(lower=0))))
    rr=risk[risk.roll==roll]
    assert np.array_equal(rr.date,g.date[:-1])
    G,V=[np.r_[0,rr[k].cumsum()] for k in ['gamma','vega']]
    ok=g.openok&(g.minvol.shift(1)>5)&(g.day<e)
    for key,t in dict(S1=theta,B=min(theta,flip),D=min(theta,stop),L=min(theta,simple),Bsolo=flip,Dsolo=stop).items():
        buyday=first(ok&(g.day>t))
        buy=buyday<e and a.enter==1
        held=(buyday if buy else e) if a.enter else 0
        end=g.iloc[held]
        px=end.Copen+end.Popen if buy else b.pay
        cost=tick(b.call)+tick(b.put)+(tick(end.Copen)+tick(end.Popen) if buy else 0)
        unit=cost*1e4/b.Kp*a.enter
        net=(b.prem-px)*1e4/b.Kp*a.enter-unit
        rows.append(dict(roll=roll,rule=key,enter=a.enter,flip=flip,theta=theta,stop=stop,simple=simple,day=t if a.enter else 99,
            signal=g.date[t] if t<e and a.enter else '',end=end.date if a.enter else '',buy=int(buy),held=held,unit=unit,net=net,
            gamma=G[held],vega=V[held],imputed=rr.imputed.iloc[:held].sum()))
book=pd.DataFrame(rows)
save(book,'ledger')
def leg(key):return book[book.rule==key].set_index('roll').loc[idx]
for key,rule in [('S1','S1'),('D','gap'),('L','stopLoss')]:
    j=leg(key)
    z=past[past.rule==rule].set_index('roll').loc[idx]
    assert np.allclose(j.held,z.held) and np.allclose(j.net,z.net) and np.allclose(j.unit,z.unit)
assert np.allclose(leg('S1').gamma,base.loc[idx].gamma) and np.allclose(leg('S1').vega,base.loc[idx].vega)
print('PASS exits')



# Annual training RMS with zero risk for nonentries. The count control is ex post only.
stress=test.stress.values
cash=test.cd.values
def rms(a):return np.sqrt(np.mean(a**2))
def masks(z,cut,cut75):
    return {'S1':z.enter,'A':z.enter*(1-z.A),'VK':z.enter*(z.vk<=cut),'VK75':z.enter*(z.vk<=cut75)}
budget=[];schedule=[]
for yr,g in test.groupby('year'):
    tr=d[d.expiry<g.index.min()]
    eligible=tr[tr.enter==1]
    rate=1-eligible.A.mean()
    cut,cut75=eligible.vk.quantile([rate,.75])
    masks0=masks(tr,cut,cut75)
    masks1=masks(g,cut,cut75)
    cap={k:rms(tr.stress*m) for k,m in masks0.items()}
    target=min(.5*cap['S1'],min(cap.values()))
    weights={}
    for k,w in masks1.items():
        scale=target/cap[k]
        fitted=rms(masks0[k]*tr.stress*scale)
        assert abs(fitted-target)<1e-8 and scale<=1
        budget.append(dict(year=yr,rule=k,n=len(tr),through=tr.expiry.max(),first=g.index.min(),rate=rate,cut=cut,cut75=cut75,target=target,ref=.5*cap['S1'],fitted=fitted,scale=scale))
        weights[k]=scale*w
    schedule.append(pd.DataFrame(weights,index=g.index))
save(budget,'budgets')
w0=pd.concat(schedule).loc[idx]
k=int((w0.A>0).sum())
w0['count']=0.
w0.loc[test[test.enter==1].sort_values('vk',kind='stable').index[:k],'count']=1.
w0['count']*=min(1,rms(w0.A*stress)/rms(w0['count']*stress))
for key in ['B','D','L','Bsolo','Dsolo']:
    w0[key]=w0.S1
save(w0.reset_index(),'schedule')
legs={k:leg('S1' if k in ['A','VK','VK75','count'] else k) for k in w0}
def metrics(y,c):
    nav=np.cumprod(1+c+y/1e4,axis=-1)
    dn=np.sqrt(np.mean(np.minimum(y,0)**2,axis=-1))
    return dict(cagr=100*(nav[...,-1]**(12/y.shape[-1])-1),mdd=100*(nav/np.maximum(1,np.maximum.accumulate(nav,axis=-1))-1).min(axis=-1),
        tail=np.sort(y,axis=-1)[...,:int(np.ceil(.05*y.shape[-1]))].mean(axis=-1),avg=y.mean(axis=-1),worst=y.min(axis=-1),
        sortino=np.sqrt(12)*y.mean(axis=-1)/np.where(dn>1e-10,dn,np.nan))
def ess(w):return w.sum()**2/(w@w)
perf=[];paths=[];intervals=[];drops=[];attempts=[]
def record(tag,mode,name,w):
    g=legs[name]
    y=w*g.net.values
    inc=w>1e-8
    paths.append(pd.DataFrame(dict(pair=tag,mode=mode,rule=name,roll=idx,weight=w,net=y,held=g.held.values*inc,charge=w*stress,
        time=w*g.held.values,gamma=w*g.gamma.values,vega=w*g.vega.values)))
    for ticks in [1,2]:
        x=y-(ticks-1)*w*g.unit.values
        perf.append(dict(pair=tag,mode=mode,rule=name,ticks=ticks,n=inc.sum(),ess=ess(w),mass=w.sum(),maxw=w.max(),rms=rms(w*stress),
            time=w@g.held,days=w@g.held/w.sum(),gamma=w@g.gamma,vega=w@g.vega,negative=(x< -1e-8).sum(),**metrics(x,cash)))
    return y
def compare(tag,mode,a,b,u,v):
    y=record(tag,mode,a,u)
    z=record(tag,mode,b,v)
    aa,bb=[metrics(t,cash) for t in [y,z]]
    A,B=[metrics(t[I],cash[I]) for t in [y,z]]
    for metric in aa:
        diff=np.r_[aa[metric]-bb[metric],A[metric]-B[metric]]
        intervals.append(dict(pair=tag,mode=mode,metric=metric,**ci(diff,3)))
    order=np.argsort(z-y,kind='stable')
    for n in (1,2):
        keep=np.sort(order[n:])
        a1,b1=[metrics(t[keep],cash[keep]) for t in [y,z]]
        drops.append(dict(pair=tag,mode=mode,drop=n,events=' '.join(idx[order[:n]]),**{m:a1[m]-b1[m] for m in aa}))
# Simultaneous duration, gamma, vega, total position and quadratic entry risk.
# Use relative multipliers only on existing entries. No P&L in the objective.
def match(tag,a,b,u,v,floor=None):
    def expo(k):
        g=legs[k]
        return np.vstack([np.ones(N),g.held,g.gamma,g.vega])
    i=u>0;j=v>0
    r=rms(u*stress)
    U=u[i];V=v[j]
    eq=np.c_[expo(a)[:,i]*U,-expo(b)[:,j]*V]
    eq/=np.abs(eq).sum(1)[:,None]/2
    m,n=len(U),len(V)
    q=np.zeros((2,m+n))
    q[0,:m]=(U*stress[i]/r)**2/N
    q[1,m:]=(V*stress[j]/r)**2/N
    cost=np.r_[np.ones(m)/m,np.ones(n)/n]
    for wide,f in ([(False,1.),(True,1.),(True,.75),(True,.5)] if floor is None else [(True,1.)]):
        upper=1/(f*np.r_[U,V])
        if not wide:upper=np.minimum(1.5,upper)
        lower=np.full(len(upper),(floor or 0.) if wide else .5)
        def fun(x):return cost@((x-1)**2),2*cost*(x-1)
        def con(x):return np.r_[eq@x,q@(x*x)-1]
        def jac(x):return np.vstack([eq,2*q*x])
        opt=minimize(fun,np.ones(m+n),jac=True,method='SLSQP',bounds=list(zip(lower,upper)),constraints={'type':'eq','fun':con,'jac':jac},
                     options={'maxiter':400,'ftol':1e-11})
        x=opt.x
        err=abs(con(x)).max()
        ok=opt.success and err<1e-7
        attempts.append(dict(pair=tag,wide=wide,fraction=f,ok=ok,message=opt.message,error=err,objective=opt.fun,minratio=x.min(),maxratio=x.max()))
        if ok:
            h,l=np.zeros(N),np.zeros(N)
            h[i]=U*f*x[:m];l[j]=V*f*x[m:]
            assert abs(rms(h*stress)-rms(l*stress))<1e-5 and np.allclose(expo(a)@h,expo(b)@l,atol=1e-6)
            return h,l
    return None
for k in w0:
    if k!='count':record('annual','train',k,w0[k].values)
for a,b in [('A','count'),('A','VK'),('A','VK75'),('B','D'),('B','L'),('Bsolo','Dsolo')]:
    tag=a+'_'+b
    u,v=[w0[k].values for k in (a,b)]
    if b!='count':compare(tag,'train',a,b,u,v)
    target=min(rms(u*stress),rms(v*stress))
    u=u*target/rms(u*stress);v=v*target/rms(v*stress)
    compare(tag,'risk',a,b,u,v)
    m=match(tag,a,b,u,v)
    print(tag,attempts[-1])
    if m is not None:compare(tag,'joint',a,b,*m)
save(perf,'performance')
save(pd.concat(paths),'paths')
save(intervals,'differences')
save(drops,'removed')
save(attempts,'matching')
print('PASS strategies')



# Post-hoc diagnostics, after observing zero weights on long B holds.
from scipy.optimize import linprog
for f in [.25,.10]:
    w=w0.S1.values
    tag='floor'+str(int(f*100))
    sol=match(tag,'B','D',w,w,f)
    if sol is not None:compare(tag,'joint','B','D',*sol)
    print(tag,attempts[-1])
w=w0.S1.values
active=w>0
X=(legs['B'][['held','gamma','vega']]-legs['D'][['held','gamma','vega']]).values[active].T
X/=np.max(abs(X),axis=1)[:,None]
n=X.shape[1]
# Maximize the lowest ratio to mean. Equality normalizes sum; no return is used.
lp=linprog(np.r_[np.zeros(n),-1.],A_ub=np.c_[-np.eye(n),np.ones(n)],b_ub=np.zeros(n),
           A_eq=np.c_[np.vstack([X,np.ones(n)]),np.zeros(4)],b_eq=[0,0,0,n],bounds=(0,None),method='highs')
assert lp.success
print('max minimum common weight / mean',lp.x[-1])
if lp.x[-1]>1e-6:
    # Closest uniform weights among those retaining at least half the achievable floor.
    eq=np.vstack([X,np.ones(n)])
    res=minimize(lambda x:np.sum((x-1)**2),lp.x[:-1],method='SLSQP',jac=lambda x:2*(x-1),
        constraints={'type':'eq','fun':lambda x:eq@x-[0,0,0,n],'jac':lambda x:eq},
        bounds=[(.5*lp.x[-1],None)]*n,options={'ftol':1e-11,'maxiter':500})
    assert res.success and abs(X@res.x).max()<1e-7
    z=np.zeros(N)
    z[active]=res.x
    z*=min(1/z.max(),rms(w*stress)/rms(z*stress))
    compare('same','joint','B','D',z,z)
compare('same75','risk','A','count',.75*w0.A.values,.75*w0['count'].values)
save(perf,'performance')
save(pd.concat(paths),'paths')
save(intervals,'differences')
save(drops,'removed')
save(attempts,'matching')
h=pred[0].copy()
for name in ['base','A']:
    for yr,part in test.groupby('year'):
        prob,_=fit(d[d.expiry<part.index.min()],part,ctrl+['delta']+([] if name=='base' else ['A']))
        h.loc[part.index,'signed_'+name]=prob
h['VKlevel']=test.vk
h['Aflag']=test.A
def paircount(g,k):
    dif=g.loc[g.y==1,k].values[:,None]-g.loc[g.y==0,k].values
    return np.array([np.sum(dif>0)+.5*np.sum(dif==0),dif.size])
extra=[]
for k in ['base','A','signed_base','signed_A','Aflag','VKlevel']:
    z=np.sum([paircount(g,k) for _,g in h.groupby('year')],axis=0)
    a,b=paircount(h,k)
    extra.append(dict(model=k,auc=a/b,within=z[0]/z[1],pairs=z[1],brier=np.mean((h[k]-h.y)**2) if k not in ['Aflag','VKlevel'] else np.nan))
save(extra,'diagnostics')
save(h.reset_index(),'diagnostic_predictions')
print('PASS diagnostics')



# Additional diagnostic. Rebuild A from daily KOSPI closes (rolling 21-day sample sd).
if len(sys.argv)>1:
    root=Path(sys.argv[1])
    f=root/'data/interim/k200_ohlc.parquet'
    log(f)
    log(root/'src/volkit/rg2x2.py')
    px=pd.read_parquet(f,columns=['close']).sort_index().close
    vol=np.log(px.astype(float)).diff().rolling(21).std()
    mid=vol.shift(1).expanding(252).quantile(.5)
    assert np.array_equal((vol>mid).loc[pd.to_datetime(states.index)].values,states.A.values)
    d['rv21']=vol.loc[pd.to_datetime(d.known)].values*np.sqrt(252)*100
    d['cut21']=mid.loc[pd.to_datetime(d.known)].values*np.sqrt(252)*100
    assert np.array_equal(d.rv21>d.cut21,d.A)
    z=d.loc[idx,['year','rv21','cut21','A','y']].copy()
    stats=[];aux=[]
    for name in ['base','withA']:
        for yr,g in test.groupby('year'):
            tr=d[d.expiry<g.index.min()]
            z.loc[g.index,name]=fit(tr,d.loc[g.index],ctrl+['rv21']+(['A'] if name=='withA' else []))[0]
        dist=scores(z.y.values,z[name].values)
        stats.append(dict(model=name,auc=dist['auc'][0],brier=dist['brier'][0]))
        if name=='base':ref=dist
        else:
            for metric in dist:aux.append(dict(metric=metric,**ci(dist[metric]-ref[metric],4)))
    save(z.reset_index(),'rv21')
    save(stats,'rv_scores')
    save(aux,'rv_diff')
    q=d.loc[idx].query('enter==1').nsmallest(int((w0.A>0).sum()),'rv21')
    u=w0.A.values
    v=idx.isin(q.index).astype(float)
    target=min(rms(u*stress),rms(v*stress))
    u=u*target/rms(u*stress);v=v*target/rms(v*stress)
    legs['RV21']=legs['S1']
    print('RV21 overlap',((u>0)&(v>0)).sum())
    compare('A_RV21','risk','A','RV21',u,v)
    sol=match('A_RV21','A','RV21',u,v)
    if sol is not None:compare('A_RV21','joint','A','RV21',*sol)
    save(perf,'performance')
    save(pd.concat(paths),'paths')
    save(intervals,'differences')
    save(drops,'removed')
    save(attempts,'matching')
    print('PASS RV21')
