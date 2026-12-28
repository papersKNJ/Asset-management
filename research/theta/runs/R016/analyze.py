"""R016. Run in P001 with vol_forecast root argument."""
from pathlib import Path
import sys,hashlib,scipy
import numpy as np,pandas as pd
from scipy.special import ndtr,expit
from scipy.optimize import minimize,brentq
out=Path(__file__).parent
root=Path(sys.argv[1])/'data/interim'
files=[Path('runs/'+k+'.csv') for k in ['R006/paths','R007/targets','R012/ledger','R012/entry','R015/paths','R015/signals','R015/predictions','R015/models','R001/cycles']]+[root/(k+'.parquet') for k in ['k200_ohlc','vkospi']]
print(sys.version,np.__version__,pd.__version__,scipy.__version__)
for f in files+[Path(__file__)]:print(f.name,hashlib.sha256(f.read_bytes()).hexdigest())
def save(g,name):pd.DataFrame(g).to_csv(out/(name+'.csv'),index=False)
x,t,l,entry,path,q,prev,ref,old=map(pd.read_csv,files[:9])
s,vk=map(pd.read_parquet,files[9:])
s=s.sort_index()
b=x[x.day==0].set_index('roll').sort_index()
idx=b.index
t=t.set_index('roll').loc[idx]
def ledger(case,plan='S1'):return l[(l.case==case)&(l.plan==plan)].set_index('roll').loc[idx]
main=ledger('main')
a5=ledger('all5')
raw=ledger('raw')
assert len(idx)==133 and idx.is_unique and (b.expiry.values[:-1]<idx[1:]).all()
assert a5.entered.sum()==133 and main.entered.sum()==128
def price(S,K,h,r,v,c):
    w=v*np.sqrt(h)
    d=(np.log(S/K)+r*h)/w+w/2
    return c*(S*ndtr(c*d)-K*np.exp(-r*h)*ndtr(c*(d-w)))
# All feature dates strictly precede the option opening except explicitly marked open features.
def har(close):
    r2=np.log(close).diff().pow(2)*252
    A=pd.DataFrame({'x'+str(n):np.log(r2.rolling(n).mean().clip(lower=1e-8)) for n in [1,5,22]})
    A['const']=1.
    target=A.x22.shift(-22)
    return A,target
A,Y=har(s.close)
def forecast(A,Y,i):
    z=A.iloc[max(0,i-22-1260):i-22].dropna()
    y=Y.loc[z.index].values
    assert len(y)>=500 and np.isfinite(y).all()
    coef=np.linalg.lstsq(z.values,y,rcond=None)[0]
    est=np.exp(A.iloc[i-1].values@coef)*np.exp(y-z.values@coef).mean()
    return dict(rvhat=100*np.sqrt(est),rv22=100*np.exp(.5*A.x22.iloc[i-1]),origin=z.index[-1],known=A.index[i-1],train=len(y),**dict(zip(A.columns,coef)))
ix=s.index.get_indexer(pd.to_datetime(idx))
assert min(ix)>550 and np.allclose(s.open.iloc[ix],b.S0)
d=pd.DataFrame([forecast(A,Y,i) for i in ix],index=idx)
d['vk']=vk.close.reindex(s.index[ix-1]).values
d['expiry']=b.expiry
d['year']=idx.str[:4].astype(int)
d['enter']=main.entered
assert np.array_equal(d.known.dt.strftime('%Y-%m-%d'),entry.set_index('roll').loc[idx].previous)
assert (d.vk>0).all() and (d.rvhat>0).all()
d['iv']=50*(t.Copen+t.Popen)
d['vrp']=d.iv-d.rvhat
d['vrp22']=d.iv-d.rv22
d['priorSpread']=d.vk-d.rvhat
d['variance']=d.iv**2-d.rvhat**2
scale=1e4/b.Kp
d['premium']=(b.call+b.put)*scale
d['theta']=t.S1*scale
d['delta']=d['gamma']=d['vega']=0.
for cp,K,c,px in [('C',b.Kc,1,b.call),('P',b.Kp,-1,b.put)]:
    v=t[cp+'open']
    w=v*np.sqrt(b.h0)
    z=(np.log(b.S0/K)+t.r0*b.h0)/w+w/2
    assert abs(price(b.S0,K,b.h0,t.r0,v,c)-px).max()<1e-8
    phi=np.exp(-z**2/2)/np.sqrt(2*np.pi)
    d.delta-=c*ndtr(c*z)
    d.gamma+=.5*phi*b.S0/w/b.Kp
    d.vega+=100*b.S0*phi*np.sqrt(b.h0)/b.Kp
d['absdelta']=d.delta.abs()
d['cd']=b.cd
d['expiryNet']=(b.call+b.put-b.pay-np.where(b.call<10,.01,.05)-np.where(b.put<10,.01,.05))*scale
assert np.allclose((b.call+b.put-b.pay)*scale,(old.set_index('roll').loc[idx].XXX-b.cd)*10000)
d['raw']=raw.gross
d['s1']=a5.gross-a5.unit
d['main']=main.gross-main.unit
d['sessions']=main.held
d['rvReal']=[100*np.sqrt(252*np.mean(np.diff(np.log(np.r_[b.S0.iloc[i],s.close.loc[day:b.expiry.iloc[i]].values]))**2)) for i,day in enumerate(idx)]
for name in ['vrp','vrp22','priorSpread','variance']:d['low_'+name]=-d[name]
d['negiv']=-d.iv
d['shock']=np.maximum(.05,2*d.rvhat/100*np.sqrt(b.h0))
def pair(S,iv):
    return sum(price(S,K,b.h0,t.r0,iv,c) for K,c in [(1.05,1),(.95,-1)])
d['stress']=np.maximum(*[(pair(1+sign*d.shock,d.vk/100+.05)-pair(1.,d.vk/100))*1e4/.95 for sign in [-1,1]])
assert (d.stress>0).all()
d['y']=(d.s1<=-100).astype(int)
save(d.reset_index(),'entry')
print('risk',d[['iv','vrp','rvhat','stress']].mean().to_dict(),d.y.sum())
def boot(n):
    rng=np.random.default_rng(16016)
    a=rng.integers(n,size=(10000,n))
    reset=rng.random(a.shape)<1/3
    for j in range(1,n):a[:,j]=np.where(reset[:,j],a[:,j],(a[:,j-1]+1)%n)
    w=np.zeros(a.shape)
    np.add.at(w,(np.arange(len(a))[:,None],a),1)
    return a,w
def interval(x):return dict(lo=np.nanpercentile(x,2.5),hi=np.nanpercentile(x,97.5),valid=np.isfinite(x).sum())
def ratio(x,y):return x/np.where(y>0,y,np.nan)
def rank(y,z):
    if min(y)==max(y):return np.nan,np.nan
    order=np.argsort(-z)
    select=np.r_[np.diff(z[order])!=0,True]
    tp=y[order].cumsum()[select]
    fp=(1-y[order]).cumsum()[select]
    pos=np.diff(tp,prepend=0)
    return 1-((fp-.5*np.diff(fp,prepend=0))*pos).sum()/tp[-1]/fp[-1],(pos*tp/(tp+fp)).sum()/tp[-1]
def pairs(y,z,w):
    v=y==1
    a=z[v,None]-z[None,~v]
    return ((w[:,v]@((a>0)+.5*(a==0)))*w[:,~v]).sum(axis=1),w[:,v].sum(axis=1)*w[:,~v].sum(axis=1)
scores=['iv','premium','vk','rvhat','rv22','low_vrp','low_vrp22','low_variance','low_priorSpread','theta','absdelta','gamma','vega']
ranks=[];bins=[];cis=[]
for label,part in [('full',d),('post',d[d.year>=2021]),('liquid',d[d.enter==1]),('pre26',d[d.year<2026])]:
    _,W=boot(len(part))
    for result,level in [('s1',100),('s1',200),('s1',500),('raw',100),('expiryNet',100)]:
        y=(part[result].values<=-level).astype(int)
        draws={}
        for key in scores:
            z=part[key].values
            auc,ap=rank(y,z)
            ranks.append(dict(period=label,result=result,threshold=level,score=key,n=len(part),cases=y.sum(),auc=auc,ap=ap))
            if result=='s1' and level==100 and key in ['iv','low_vrp','vk','rvhat','low_vrp22']:
                draws[key]=ratio(*pairs(y,z,W))
                cis.append(dict(period=label,key=key,**interval(draws[key])))
        if draws:cis.append(dict(period=label,key='iv_minus_low_vrp',**interval(draws['iv']-draws['low_vrp'])))
    for key in ['iv','vrp','rvhat','vk','premium']:
        for k,g in part.groupby(pd.qcut(part[key],4,labels=False)):
            bins.append(dict(period=label,feature=key,quartile=k+1,n=len(g),low=g[key].min(),high=g[key].max(),cases=g.y.sum(),risk=g.y.mean(),mean=g.s1.mean(),median=g.s1.median(),worst=g.s1.min(),expiry=g.expiryNet.mean(),iv=g.iv.mean(),rv=g.rvReal.mean()))
save(ranks,'ranking');save(bins,'bins');save(cis,'rank_ci')
test=d[d.year>=2021]
I,W=boot(len(test))
assert len(test)==68
# Expanding-year regularized logit.
def fit(train,features,future):
    x=train[features].to_numpy(float)
    y=train.y.values
    wt=1/train.groupby('roll').day.transform('size').to_numpy()
    wt/=wt.sum()
    mu=wt@x
    std=np.sqrt(wt@((x-mu)**2))
    X=(x-mu)/std
    def fun(b):
        pred=X@b[1:]+b[0]
        err=wt*(expit(pred)-y)
        return wt@(np.logaddexp(0,pred)-y*pred)+.025*b[1:]@b[1:],np.r_[err.sum(),X.T@err+.05*b[1:]]
    opt=minimize(fun,np.zeros(len(features)+1),jac=True,method='BFGS',options={'gtol':1e-8})
    assert abs(opt.jac).max()<1e-6
    beta=opt.x
    return expit((future[features].values-mu)/std@beta[1:]+beta[0]),beta
pre=['iv','premium','absdelta','gamma','vega','theta']
emodel={'IV':['iv'],'spread':['vrp'],'RV':['rvhat'],'IVspread':['iv','vrp'],'pre':['vk'],'priorSpread':['priorSpread'],'entry':pre}
cmodel={'loss':['loss'],'gap':['gap'],'entry':pre,'entryGap':pre+['gap'],'entryLoss':pre+['loss'],'entryBoth':pre+['loss','target'],
        'entryRV':pre+['rvhat'],'entryRVGap':pre+['rvhat','gap']}
u=q[q.lag2.notna()].copy()
u['y']=u.y100
for col in pre+['rvhat']:
    if col in u:assert np.allclose(u[col],u.roll.map(d[col]))
    u[col]=u.roll.map(d[col])
mstats=[];checks=[];coefs=[]
def run(tag,frame,models,contrasts):
    preds=[]
    for year,g in test.groupby('year'):
        split=g.index.min()
        train=frame[frame.expiry<split]
        future=frame[frame.year==year].copy()
        if future.empty:continue
        for name,features in models.items():
            feats=(['day'] if tag=='panel' else [])+features
            prob,coef=fit(train,feats,future)
            future['p_'+name]=prob
            coefs.append(dict(sample=tag,year=year,model=name,train_through=train.expiry.max(),first=split,n=len(train),cycles=train.roll.nunique(),events=train[train.y==1].roll.nunique(),**dict(zip(['intercept']+feats,coef))))
        preds.append(future)
    h=pd.concat(preds)
    save(h[['roll','year','day','y']+['p_'+k for k in models]],'pred_'+tag)
    stats={};dist={}
    for name in models:
        col='p_'+name
        a=b=0.
        for day,g in h.groupby('day'):
            w=np.vstack((np.ones((1,len(g))),W[:,test.index.get_indexer(g.roll)]))
            num,den=pairs(g.y.values,g[col].values,w)
            a=a+num;b=b+den
        auc=ratio(a,b)
        err=((h[col]-h.y)**2).groupby(h.roll).mean()
        w=np.vstack((np.ones((1,len(err))),W[:,test.index.get_indexer(err.index)]))
        bs=ratio(w@err.values,w.sum(axis=1))
        dist[name]={'auc':auc,'brier':bs}
        mstats.append(dict(sample=tag,model=name,n=len(h),cycles=h.roll.nunique(),events=h[h.y==1].roll.nunique(),auc=auc[0],brier=bs[0],prob=h.groupby('roll')[col].mean().mean(),observed=h.groupby('roll').y.mean().mean()))
    for key,base in contrasts:
        for metric in ['auc','brier']:
            diff=dist[key][metric]-dist[base][metric]
            checks.append(dict(sample=tag,model=key,base=base,metric=metric,delta=diff[0],**interval(diff[1:])))
run('entry',d.reset_index().assign(day=0),emodel,[('spread','IV'),('IVspread','IV'),('entry','IV'),('priorSpread','pre')])
for tag,frame in [('day3',u[u.day==3]),('panel',u)]:
    run(tag,frame,cmodel,[('entryGap','entry'),('entryLoss','entry'),('entryGap','entryLoss'),('entryBoth','entryLoss'),('entryRVGap','entryRV'),('gap','loss')])
save(mstats,'models');save(checks,'model_ci');save(coefs,'fits')
print('models PASS',len(u))

# Sizing. Use only prior-date VKOSPI and predicted volatility for actionable controls.
def rms(x):return np.sqrt(np.mean(x**2))
def calibrate(w,risk,target):
    if rms(np.sign(w)*risk)<target:raise ValueError('risk budget infeasible')
    return brentq(lambda k:rms(np.minimum(1,k*w)*risk)-target,0.,1000.)
def metrics(y,c):
    nav=np.cumprod(1+c+y/1e4,axis=-1)
    dn=np.sqrt(np.mean(np.minimum(y,0)**2,axis=-1))
    return dict(cagr=100*(nav[...,-1]**(12/y.shape[-1])-1),avg=y.mean(axis=-1),
        mdd=100*(nav/np.maximum(1,np.maximum.accumulate(nav,axis=-1))-1).min(axis=-1),
        tail=np.sort(y,axis=-1)[...,:int(np.ceil(.05*y.shape[-1]))].mean(axis=-1),worst=y.min(axis=-1),
        sortino=np.sqrt(12)*y.mean(axis=-1)/np.where(dn>0,dn,np.nan))
def get(key):
    z=path[path.rule==key].set_index('roll').loc[test.index]
    assert (z.entered==test.enter).all()
    return z
S=get('S1');F=get('F8')
assert np.allclose(S.net,test.main)
plans={'S1':'S1','F8':'F8','D':'gap','DP':'gapP','filter':'S1','size':'S1','open_filter':'S1','open_size':'S1','spread_filter':'S1'}
schedules=[];budget=[]
for year,g in test.groupby('year'):
    tr=d[d.expiry<g.index.min()]
    target=.5*rms(tr.stress*tr.enter)
    for key,exit in plans.items():
        var='iv' if key.startswith('open') else 'priorSpread' if key=='spread_filter' else 'vk'
        qt=.25 if key=='spread_filter' else .75
        threshold=tr.loc[tr.enter==1,var].quantile(qt)
        def rawweights(z):
            if key=='spread_filter':return z.enter*(z[var]>=threshold)
            if key.endswith('filter'):return z.enter*(z[var]<=threshold)
            if key.endswith('size'):return z.enter*20/z[var]
            return z.enter
        k=calibrate(rawweights(tr),tr.stress,target)
        fitted=rms(np.minimum(1,k*rawweights(tr))*tr.stress)
        assert abs(fitted-target)<1e-6
        budget.append(dict(year=year,rule=key,train=len(tr),through=tr.expiry.max(),first=g.index.min(),cut=threshold,scale=k,target=target,fitted=fitted))
        w=np.minimum(1,k*rawweights(g))
        schedules.append(pd.DataFrame(dict(rule=key,year=year,weight=w,charge=w*g.stress,exit=exit,held=get(exit).loc[g.index].held*(w>0))))
save(budget,'budgets')
alloc=pd.concat(schedules).reset_index()
risk=alloc.groupby('rule').charge.apply(rms)
common=risk.loc[['S1','filter','size','D']].min()
print('ex post target',common)
save(alloc,'allocations')
op=(S.held>F.held)
rebound=(S.net-F.net).where(op,0.)
win=rebound>1e-7
flip=win&(F.net<0)&(S.net>0)
perf=[];paths=[];deltas=[];impact=[];recs=[]
for mode in ['prospective','equal','pre26']:
    pos=np.flatnonzero(test.year.values<2026) if mode=='pre26' else np.arange(len(test))
    for ticks in [1,2]:
        series={}
        for key,exit in plans.items():
            w=alloc[alloc.rule==key].set_index('roll').loc[test.index].weight
            if mode=='equal':w=w*common/risk[key]
            g=get(exit)
            net=w*(g.net-(ticks-1)*g.unit)
            y=net.values[pos];c=test.cd.values[pos]
            s0=w*test.stress
            series[key]=y
            perf.append(dict(mode=mode,ticks=ticks,rule=key,N=len(pos),entries=(w.iloc[pos]>0).sum(),meanweight=w.iloc[pos].mean(),maxweight=w.iloc[pos].max(),
                risk=rms(s0.iloc[pos]),riskmax=s0.iloc[pos].max(),exposure=(g.held*w).iloc[pos].sum(),**metrics(y,c)))
            if mode=='pre26' or ticks!=1:continue
            if mode=='equal':assert abs(rms(s0)-common)<1e-6
            saved=np.minimum((g.net-F.net).clip(lower=0),rebound.clip(lower=0)).where((g.held>F.held)&win,0)*w
            more=(g.net-F.net).clip(upper=0).where(g.held>F.held,0)*w
            budgetweight=.5*(common/risk['S1'] if mode=='equal' else 1.)
            paths.append(pd.DataFrame(dict(mode=mode,rule=key,roll=test.index,weight=w.values,net=net.values,stress=s0.values,
                 held=(g.held*(w>0)).values,opportunity=rebound.values,saved=saved.values,extra_loss=more.values,flip=flip.values)))
            recs.append(dict(mode=mode,rule=key,n=win.sum(),kept=(saved>1e-7).sum(),potential=(rebound[win]*budgetweight).sum(),amount=saved.sum(),
                fraction=saved.sum()/rebound[win].sum(),vs_equal_S1=saved.sum()/(budgetweight*rebound[win].sum()),
                allocation_loss=((budgetweight-w)*rebound)[win].sum(),exit_loss=(w*rebound)[win].sum()-saved.sum(),
                flip_n=flip.sum(),flip_saved=saved[flip].sum(),flip_share=saved[flip].sum()/(budgetweight*rebound[flip].sum()),
                extra_loss=more.sum(),late_net=saved.sum()+more.sum(),delta_F8=(net-budgetweight*F.net).sum()))
        if ticks==2 or mode=='pre26':continue
        for key in ['filter','size','DP','D','open_filter','open_size','spread_filter']:
            for base in ['S1','D','F8']:
                if key==base:continue
                a,b0=series[key],series[base]
                A0,B0=metrics(a,c),metrics(b0,c)
                A0s,B0s=metrics(a[I],c[I]),metrics(b0[I],c[I])
                for k in A0:
                    deltas.append(dict(mode=mode,rule=key,base=base,metric=k,diff=A0[k]-B0[k],**interval(A0s[k]-B0s[k])))
                order=np.argsort(b0-a)
                for count in (1,2,3):
                    loc=np.sort(order[count:])
                    aa,bb=metrics(a[loc],c[loc]),metrics(b0[loc],c[loc])
                    impact.append(dict(mode=mode,rule=key,base=base,drop=count,events=' '.join(test.index[order[:count]]),**{k:aa[k]-bb[k] for k in aa}))
save(perf,'performance');save(pd.concat(paths),'paths');save(recs,'recovery');save(deltas,'strategy_ci');save(impact,'removed')
print('PASS strategies',len(perf),win.sum(),flip.sum())

# Exploratory diagnostics after checking entry risk and information cutoffs.
riskfile=Path('runs/R007/risk.csv')
print(riskfile,hashlib.sha256(riskfile.read_bytes()).hexdigest())
r=pd.read_csv(riskfile)
totals=[]
for key in ['S1','F8','filter','size','D','DP','open_filter','open_size','spread_filter']:
    pos=alloc[alloc.rule==key].set_index('roll').loc[test.index]
    g=get(plans[key])
    held=r[r.day<r.roll.map(pos.held)].copy()
    held['w']=held.roll.map(pos.weight)
    G=(held.gamma*held.w)
    V=(held.vega*held.w)
    totals.append(dict(rule=key,gamma=G.sum(),vega=V.sum(),joint=np.sqrt((G**2+V**2).sum()),time=(pos.weight*pos.held).sum(),capital=rms(pos.weight),stress=risk[key]))
ex=pd.DataFrame(totals).set_index('rule')
save(ex.reset_index(),'exposures')
aux=[]
for unit in ['stress','gamma','vega','joint','time','capital']:
    cap=ex.loc[['S1','F8','filter','size','D','DP'],unit].min()
    for key in ['S1','F8','filter','size','D','DP']:
        z=alloc[alloc.rule==key].set_index('roll').loc[test.index]
        g=get(plans[key])
        factor=cap/ex.at[key,unit]
        w=z.weight*factor
        amount=np.minimum((g.net-F.net).clip(lower=0),rebound.clip(lower=0)).where((g.held>F.held)&win,0)*w
        aux.append(dict(unit=unit,rule=key,target=cap,scale=factor,stress=factor*risk[key],saved=amount.sum(),
           **metrics((w*g.net).values,g.cd.values)))
save(aux,'equalized')
# Freeze IV/VRP quartile definitions and separate the 5 excluded rows.
excl=[]
for feature in ['iv','vrp']:
    grp=pd.qcut(d[feature],4,labels=False)
    for k in range(4):
        for tag,mask in [('all',grp==k),('tradable',(grp==k)&(d.enter==1)),('excluded',(grp==k)&(d.enter==0))]:
            g=d[mask]
            excl.append(dict(feature=feature,q=k+1,scope=tag,n=len(g),mean=g.s1.mean(),extreme=g.y.sum()))
save(excl,'fixed_bins')
results=[]
for period,frame in [('full',d),('post',test),('eligible',d[d.enter==1])]:
    for key in ['rvhat','rv22','iv','vk']:
        err=frame[key]-frame.rvReal
        results.append(dict(period=period,score=key,meanerr=err.mean(),mae=abs(err).mean(),rmse=np.sqrt((err**2).mean())))
save(results,'forecast_diagnostics')
# Risk set concentration, constant historical probability comparator and per-year rankings.
details=[]
pred=pd.read_csv(out/'pred_entry.csv').set_index('roll')
for year,g in test.groupby('year'):
    tr=d[d.expiry<g.index.min()]
    const=tr.y.mean()
    h=pred.loc[g.index]
    details.append(dict(year=year,risk=g.y.mean(),n=len(g),train_rate=const,IV_prob=h.p_IV.mean(),const_bs=((g.y-const)**2).mean(),iv_bs=((g.y-h.p_IV)**2).mean(),
      spread_bs=((g.y-h.p_spread)**2).mean(),iv_auc=rank(g.y.values,g.iv.values)[0]))
save(details,'year_check')
print('PASS diagnostics')
# Conditional diagnostic on entry IV quartiles. Descriptive, not an execution cutoff.
conditional=[]
for label,g in [('full',d),('eligible',d[d.enter==1]),('post',test)]:
    for quart,h in g.groupby(pd.qcut(g.iv,4,labels=False)):
        above=h.vrp>h.vrp.median()
        for high,j in h.groupby(above):
            conditional.append(dict(sample=label,quartile=quart+1,above=high,n=len(j),events=j.y.sum(),risk=j.y.mean(),mean=j.s1.mean(),med=j.s1.median(),vrp=j.vrp.mean()))
save(conditional,'within_iv')
pred=pd.read_csv(out/'pred_panel.csv')
byday=[]
for day,g in pred.groupby('day'):
    for col in ['entry','entryGap','entryLoss']:
        auc,ap=rank(g.y.values,g['p_'+col].values)
        byday.append(dict(day=day,model=col,n=len(g),events=g.y.sum(),auc=auc,ap=ap,brier=np.mean((g['p_'+col]-g.y)**2)))
save(byday,'daycheck')
# Equal-risk recovery with each month's contribution capped at the reference weight.
bounded=[]
for key,g in pd.DataFrame(pd.concat(paths)).query("mode=='equal'").groupby('rule'):
    y=g.set_index('roll').loc[test.index]
    budgetweight=.5*common/risk.S1
    cap=np.minimum(y.saved,rebound.clip(lower=0)*budgetweight)
    bounded.append(dict(rule=key,capped=cap.sum(),base=budgetweight*rebound[win].sum(),share=cap.sum()/(budgetweight*rebound[win].sum())))
save(bounded,'capped')
print('PASS conditional checks')
