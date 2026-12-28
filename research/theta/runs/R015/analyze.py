"""R015 run at P001 root. All calibration windows end before the test year first entry."""
from pathlib import Path
import sys,hashlib,scipy
import numpy as np,pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
out=Path(__file__).parent
files=[Path('runs/'+k+'.csv') for k in ['R014/signals','R012/ledger','R012/walk','R007/targets','R006/paths','R009/paths','R013/events']]
print(sys.version,np.__version__,pd.__version__,scipy.__version__)
for f in files+[Path(__file__)]: print(f,hashlib.sha256(f.read_bytes()).hexdigest())
def save(z,key):pd.DataFrame(z).to_csv(out/(key+'.csv'),index=False)
q,L,F,t,x,p,e=map(pd.read_csv,files)
L=L[L.case=='main'].copy()
L['net']=L.gross-L.unit
def orig(key):return L[L.plan==key].set_index('roll').sort_index()
s=orig('S1')
test=s[s.year>=2021]
assert len(test)==68 and len(s)==133 and (s.expiry.iloc[:-1].values<s.index[1:].values).all()
q=q[q.day.between(1,12)].copy().sort_values(['roll','day']).reset_index(drop=True)
assert (q['fill']>q.day).all() and (q['fill']<=q.orig).all()
t=t.set_index('roll')
x=x[x.day==0].set_index('roll')
q['iv0']=q.roll.map((t.Copen+t.Popen)/2)
q['ivmove']=q.iv0*np.sqrt(q.elapsed/365)*q.roll.map(x.S0)*1e4/q.Kp
q['risk']=q.gamma+q.vega
q['premium']=q.prem*1e4/q.Kp
q['loss']=-q.gain*1e4/q.Kp
q['target']=q.S1goal*1e4/q.Kp
assert np.allclose(q.loss+q.target,q.gap)
q['lossP']=q.loss/q.premium
q['down']=q.loss.clip(lower=0)
q['gapP']=q.gap/q.premium
q['gapIV']=q.gap/q.ivmove
q['gapRisk']=q.gap/q.risk
q['year']=q.roll.str[:4].astype(int)
q['netS']=q.roll.map(s.net)
q['netExit']=q.netS+q.effect
q['marked']=(-q.loss-q.netS>=100).astype(int)
q['terminal']=(q.netS<=-100).astype(int)
for k in (100,200,500):q['y'+str(k)]=(q.effect>=k).astype(int)
assert (q.y100==q.save100).all()
for j in [1,2]:
    q['lag'+str(j)]=q.groupby('roll').gap.shift(j).where(q.groupby('roll').day.diff(j)==j)
q['speed']=(q.gap-q.lag2)/2
q['rises']=((q.gap>q.lag1).astype(int)+(q.lag1>q.lag2).astype(int)).where(q.lag2.notna())
scores=['target','iv0','premium','loss','lossP','down','gap','gapP','gapIV','gapRisk']
def evaluate(y,v,w=None):
    # Weighted ROC and AP. Tied observations enter together.
    if w is None:w=np.ones(len(y))
    order=np.argsort(-v)
    groups=np.r_[np.diff(v[order])!=0,True]
    tp=np.cumsum((w*y)[order])[groups]
    fp=np.cumsum((w*(1-y))[order])[groups]
    if not tp[-1] or not fp[-1]:return np.nan,np.nan
    pos=np.diff(tp,prepend=0)
    return 1-np.sum(pos*(fp-np.diff(fp,prepend=0)/2))/(tp[-1]*fp[-1]),np.sum(pos*tp/(tp+fp))/tp[-1]
def bootstrap(n):
    rng=np.random.default_rng(15015)
    ii=rng.integers(n,size=(10000,n))
    new=rng.random(ii.shape)<1/3
    for j in range(1,n):ii[:,j]=np.where(new[:,j],ii[:,j],(ii[:,j-1]+1)%n)
    W=np.zeros_like(ii,dtype=float)
    np.add.at(W,(np.arange(len(W))[:,None],ii),1)
    return ii,W
I,W=bootstrap(len(test))
def interval(d):
    return dict(lo=np.nanpercentile(d,2.5),hi=np.nanpercentile(d,97.5),valid=np.isfinite(d).sum())
def pairauc(g,col,W,ids):
    b=ids.get_indexer(g.roll)
    assert min(b)>=0
    w=W[:,b]
    pos=(g.y100==1).values
    vals=g[col].values
    a=vals[pos,None]-vals[None,~pos]
    n=w[:,pos].sum(axis=1)*w[:,~pos].sum(axis=1)
    hits=((w[:,pos]@((a>0)+.5*(a==0)))*w[:,~pos]).sum(axis=1)
    return hits,n
rank=[];diffs=[]
for period,part,ids in [('full',q,s.index),('post',q[q.year>=2021],test.index)]:
    _,weights=bootstrap(len(ids))
    for day,g in part.groupby('day'):
        for outcome in ['y100','y200','y500','marked','terminal']:
            for col in scores+(['speed','rises'] if day>=3 else []):
                h=g.dropna(subset=[col])
                roc,ap=evaluate(h[outcome].values,h[col].values)
                rank.append(dict(period=period,day=day,outcome=outcome,score=col,n=len(h),events=h[outcome].sum(),auc=roc,ap=ap))
        if day==3:
            rb={}
            for col in scores:
                u,v=pairauc(g,col,weights,ids)
                rb[col]=u/np.where(v>0,v,np.nan)
            for col,base in [('gap','loss'),('gap','lossP'),('gapP','lossP'),('gapP','gap'),('gapIV','gap'),('gapRisk','gap')]:
                diffs.append(dict(period=period,score=col,base=base,**interval(rb[col]-rb[base])))
save(rank,'landmarks');save(diffs,'rank_ci')
models={'day':[],'target':['target'],'lossIV':['loss','iv0'],'lossPremium':['loss','premium'],'loss':['loss'],'gap':['gap'],'lossP':['lossP'],'lossTarget':['loss','target'],
    'gapP':['gapP'],'gapIV':['gapIV'],'gapRisk':['gapRisk'],
    'scale':['gap','gapP','gapIV','gapRisk'],'speed':['gap','speed','rises'],
    'persist':['gap','priorHigh'],'history':['gap','speed','rises','priorHigh'],
    'all':['gap','gapP','gapIV','gapRisk','speed','rises','priorHigh']}
def fit(g,h,features):
    y=g.y100.to_numpy(float)
    w=1/g.groupby('roll').day.transform('size').to_numpy()
    w=w/w.sum()
    X=g[features].values.astype(float)
    mu=np.average(X,axis=0,weights=w)
    sd=np.sqrt(np.average((X-mu)**2,axis=0,weights=w))
    assert (sd>0).all()
    Z=(X-mu)/sd
    def fun(b):
        s0=Z@b[1:]+b[0]
        err=w*(expit(s0)-y)
        return np.dot(w,np.logaddexp(0,s0)-y*s0)+.025*np.dot(b[1:],b[1:]),np.r_[err.sum(),Z.T@err+.05*b[1:]]
    result=minimize(fun,np.zeros(len(features)+1),method='BFGS',jac=True,options={'gtol':1e-8})
    assert np.max(np.abs(result.jac))<1e-6
    b=result.x
    return expit((h[features].values-mu)/sd@b[1:]+b[0]),expit(Z@b[1:]+b[0]),b
pred=[];coef=[];cuts=[];book=[]
def path(key,group,signals):
    z=group[['net','unit','held','cd','year','entered','end']].copy()
    z['rule']=key
    z['alert']=0
    z['alert_date']=''
    for row in signals.sort_values('day').drop_duplicates('roll').itertuples():
        end=dates.loc[(row.roll,row.fill)]
        assert end>row.date
        z.loc[row.roll,['net','unit','held','end','alert','alert_date']]=[row.netExit,row.unit,row.fill,end,row.day,row.date]
    assert (z.held<=group.held).all()
    return z
dates=p.set_index(['roll','day']).date
for year,group in test.groupby('year'):
    start=group.index.min()
    train=q[q.expiry<start]
    assert train.year.max()<year
    threshold=train.groupby('day')[scores].median()
    assert len(threshold)==12
    cuts.append(threshold.reset_index().assign(year=year,first=start,through=train.expiry.max()))
    data=q[q.year<=year].copy()
    data['high']=(data.gap>=data.day.map(threshold.gap)).astype(float)
    data['priorHigh']=(data.groupby('roll').high.shift(1)+data.groupby('roll').high.shift(2)).where(data.lag2.notna())
    data['prevHigh']=data.groupby('roll').high.shift(1).where(data.lag1.notna())
    tr=data[(data.expiry<start)&data.lag2.notna()].copy()
    future=data[data.year==year].copy()
    subset=future[future.lag2.notna()].copy()
    for name,fs in models.items():
        ph,pt,beta=fit(tr,subset,['day']+fs)
        subset['m_'+name]=ph
        limit=np.quantile(pt,.75)
        coef.append(dict(year=year,model=name,n=len(tr),cycles=tr.roll.nunique(),through=tr.expiry.max(),first=start,limit=limit,**dict(zip(['bias','day']+fs,beta))))
        if name=='all':
            book.append(path('model',group,subset[ph>=limit]))
    pred.append(subset)
    for name in ['loss','lossP','gap','gapP','gapIV','gapRisk']:
        flag=future[name]>=future.day.map(threshold[name])
        book.append(path(name,group,future[flag]))
    large=future.high==1
    for name,flag in [('twice',large&(future.prevHigh==1)),('growing',large&(future.gap>future.lag1)),
                      ('late',large&future.day.ge(3)),('stopLoss',future.loss>=future.day.map(threshold.loss).clip(lower=0))]:
        book.append(path(name,group,future[flag]))
save(pd.concat(cuts),'thresholds');save(coef,'fits')
m=pd.concat(pred).sort_values(['roll','day'])
features=['roll','day','date','year','expiry','netExit','netS','effect','y100','y200','y500','marked','terminal','target','premium','ivmove','risk','speed','rises','lag1','lag2']+scores
save(q[features],'signals')
save(m[features+['priorHigh','high']+['m_'+k for k in models]],'predictions')
# Same-day positive-negative pair pooling, each observation compared only within day.
summary=[];modelCI=[];draws={};point={}
for name in models:
    col='m_'+name
    err=(m[col]-m.y100)**2
    E=err.groupby(m.roll).mean()
    w=W[:,test.index.get_indexer(E.index)]
    bs=w@E.values/np.where(w.sum(axis=1)>0,w.sum(axis=1),np.nan)
    num=den=0.
    count=hits=0
    for day,g in m.groupby('day'):
        a,b=pairauc(g,col,W,test.index)
        num=num+a;den=den+b
        y=g.y100.values
        n=int(y.sum()*(len(g)-y.sum()))
        if n:hits+=n*evaluate(y,g[col].values)[0];count+=n
    auc=num/np.where(den>0,den,np.nan)
    point[name]=[E.mean(),hits/count]
    draws[name]=[bs,auc]
    summary.append(dict(model=name,n=len(m),cycles=len(E),positive=m.y100.sum(),cases=m[m.y100==1].roll.nunique(),brier=E.mean(),auc=hits/count,mean_pred=m[col].groupby(m.roll).mean().mean(),observed=m.y100.groupby(m.roll).mean().mean()))
for name,ref in [('gap','loss'),('lossTarget','loss'),('gap','lossP'),('gapP','lossP')]+[(n,'gap') for n in models if n not in ['gap','loss','lossP']]:
    for j,key in enumerate(['brier','auc']):
        modelCI.append(dict(model=name,ref=ref,metric=key,diff=point[name][j]-point[ref][j],**interval(draws[name][j]-draws[ref][j])))
save(summary,'models');save(modelCI,'model_ci')
print('models',len(m),m.roll.nunique(),m.y100.sum(),m[m.y100==1].roll.nunique())

# Compare actual return paths and recovery opportunity costs.
for key in ['S1','H8']+['F'+str(k) for k in range(2,13)]:
    book.append(orig(key).loc[test.index].assign(rule=key))
fw=F[(F.rule=='FW')&(F.ticks==1)&(F.case=='main')].set_index('roll').loc[test.index]
book.append(fw)
paths={g.rule.iloc[0]:g[['rule','year','entered','held','net','unit','cd','end']].assign(alert=g.alert if 'alert' in g else np.nan,alert_date=g.alert_date if 'alert_date' in g else '') for g in book[-14:]}
for name,g in pd.concat(book[:-14]).groupby('rule'):
    z=g.loc[test.index]
    assert len(z)==68
    paths[name]=z
assert len(paths)==25 and len(paths['S1'])==68
save(pd.concat(paths.values()).reset_index(),'paths')
def metrics(y,c):
    nav=(1+y/1e4+c).cumprod(axis=-1)
    dn=np.sqrt((np.minimum(y,0)**2).mean(axis=-1))
    return dict(avg=y.mean(axis=-1),cagr=100*(nav[...,-1]**(12/y.shape[-1])-1),
        mdd=100*(nav/np.maximum(1,np.maximum.accumulate(nav,axis=-1))-1).min(axis=-1),
        sortino=np.sqrt(12)*y.mean(axis=-1)/np.where(dn>0,dn,np.nan),
        tail=np.sort(y,axis=-1)[...,:int(np.ceil(.05*y.shape[-1]))].mean(axis=-1),worst=y.min(axis=-1))
perf=[];rec=[];cost=[];boot=[];removed=[];annual=[]
def getnet(key,ticks=1):
    g=paths[key]
    return (g.net-(ticks-1)*g.unit).values
def split(g,base):
    a=paths[base]
    delta=g.net-a.net
    return dict(earlier=(g.held<a.held).sum(),later=(g.held>a.held).sum(),before_bp=delta[g.held<a.held].sum(),after_bp=delta[g.held>a.held].sum())
for key,g in paths.items():
    c=g.cd.values
    h=g.held.values
    for ticks in [1,2]:
        y=getnet(key,ticks)
        perf.append(dict(rule=key,ticks=ticks,n=len(g),entered=g.entered.sum(),days=h.sum()/g.entered.sum(),alerts=g.alert.gt(0).sum(),advanced=(h<test.held.values).sum(),**metrics(y,c)))
    for year,sub in g.groupby('year'):
        annual.append(dict(rule=key,year=year,**metrics(sub.net.values,sub.cd.values)))
    for base in ['F8','H8','FW','S1','F4','F12','loss']:
        if key==base:continue
        y=getnet(key); v=getnet(base)
        b=paths[base]
        if base!='S1':
            opportunity=(test.held.values>b.held.values)
            gain=np.where(opportunity,test.net.values-v,0.)
            later=h>b.held.values
            saved=np.where(later,np.minimum(np.maximum(y-v,0),np.maximum(gain,0)),0.)
            rec.append(dict(rule=key,base=base,opportunities=(gain>1.e-7).sum(),preserved=(saved>1e-7).sum(),amount=gain.clip(min=0).sum(),
                saved=saved.sum(),fraction=saved.sum()/gain.clip(min=0).sum() if max(gain)>1e-7 else np.nan,
                extra_loss=np.minimum((y-v)[later],0).sum(),extra_gain=np.maximum((y-v)[later],0).sum(),**split(g,base)))
            if base in ('H8','F8','FW'):
                for i in np.flatnonzero(opportunity):
                    cost.append(dict(rule=key,base=base,roll=test.index[i],base_day=b.held.iloc[i],close_day=h[i],s1_day=test.held.iloc[i],base_net=v[i],net=y[i],s1_net=test.net.iloc[i],opportunity=gain[i],saved=saved[i],diff=y[i]-v[i]))
        if key not in ['gap','twice','model','loss','gapIV','growing','gapP','gapRisk']:continue
        order=np.argsort(v-y)
        for j in (1,2,3):
            keep=np.sort(order[j:])
            A=metrics(y[keep],c[keep]);B=metrics(v[keep],c[keep])
            removed.append(dict(rule=key,base=base,drop=j,rolls=' '.join(test.index[order[:j]]),**{k:A[k]-B[k] for k in A}))
        if base not in ['F8','H8','FW','S1','loss']:continue
        A=metrics(y[I],c[I]);B=metrics(v[I],c[I])
        a0=metrics(y,c);b0=metrics(v,c)
        for k in A:boot.append(dict(rule=key,base=base,metric=k,delta=a0[k]-b0[k],**interval(A[k]-B[k])))
for key,obj in [('performance',perf),('recovery',rec),('opportunity',cost),('bootstrap',boot),('removed',removed),('annual',annual)]:save(obj,key)
print('PASS',len(paths),len(test),len(rec))

# Post-result diagnostics: later start and looser cutoffs, with threshold calibration frozen before test year.
extra=[];checked=[]
for year,group in test.groupby('year'):
    train=q[q.expiry<group.index.min()]
    f=q[q.year==year]
    for col in ['gap','loss','gapP']:
        for quantile in [.5,.75,.9]:
            med=train.groupby('day')[col].quantile(quantile)
            for start in [1,7]:
                tag=f'{col}_{start}_{int(100*quantile)}'
                flag=(f.day>=start)&(f[col]>=f.day.map(med))
                extra.append(path(tag,group,f[flag]))
def risktrade(tag,g):
    z=g.loc[test.index]
    h=z.held.values
    v=z.net.values
    c=z.cd.values
    base=paths['F8']
    potential=test.held.values>base.held.values
    diff=v-base.net.values
    recovery=(test.net-base.net).values
    def calc(mask,suffix):
        den=mask&(recovery>1e-7)
        later=mask&(h>base.held.values)
        saved=np.where(later&den,np.minimum(diff.clip(min=0),recovery),0.)
        return {'count'+suffix:den.sum(),'preserved'+suffix:(saved>1e-7).sum(),'share'+suffix:saved.sum()/recovery[den].sum(),'saved'+suffix:saved.sum(),'loss'+suffix:np.minimum(diff[later],0).sum(),'total'+suffix:recovery[den].sum()}
    checked.append(dict(rule=tag,held=h.sum()/z.entered.sum(),later=(h>base.held).sum(),advanced=(h<test.held).sum(),**calc(potential,''),**calc(potential&(base.net.values<0)&(test.net.values>0),'_flip'),**metrics(v,c)))
for k,g in pd.concat(extra).groupby('rule'):
    risktrade(k,g)
    if k=='gap_1_50':assert np.allclose(g.net,paths['gap'].net)
for k,g in paths.items():risktrade(k,g)
save(checked,'tradeoff')
save(pd.concat(extra).reset_index(),'variants')
# Same-period conditional H032 counts. PriorHigh is 0/1/2, no merging of future states.
by=[]
for key in ['speed','priorHigh','rises']:
    cat=m[key] if key!='speed' else (m.speed>0).astype(int)
    for (current,level),g in m.groupby([m.high,cat]):
        by.append(dict(feature=key,high=current,level=level,n=len(g),cycles=g.roll.nunique(),events=g.y100.sum(),rate=g.y100.mean(),mean_gap=g.gap.mean(),mean_effect=g.effect.mean()))
save(by,'history')
# What does theta add to information about option size already present at entry?
addon=[]
for ref in ['lossIV','lossPremium','day']:
    for name in ['gap','lossTarget','all']:
        for j,key in enumerate(['brier','auc']):
            addon.append(dict(model=name,ref=ref,metric=key,diff=point[name][j]-point[ref][j],**interval(draws[name][j]-draws[ref][j])))
save(addon,'entry_controls')
print('PASS supplementary',len(checked))
# Fixed benchmarks of similar duration, including strict sign reversals.
dur=[]
for rule in ['gap','gapP','loss','model','gapIV','twice']:
    g=paths[rule]
    for fixed in [f'F{j}' for j in range(2,13)]:
        a=paths[fixed]
        inc=(test.held>a.held)&(test.net>a.net+1e-7)
        rev=inc&(a.net<0)&(test.net>0)
        for kind,mask in [('all',inc),('flip',rev)]:
            later=g.held>a.held
            paid=(test.net-a.net)[mask]
            saved=np.minimum((g.net-a.net).where(later,0).clip(lower=0)[mask],paid)
            dur.append(dict(rule=rule,base=fixed,kind=kind,n=mask.sum(),preserved=(saved>1e-7).sum(),potential=paid.sum(),saved=saved.sum(),share=saved.sum()/paid.sum() if len(paid) else np.nan,later=later.sum(),loss=(g.net-a.net)[later].clip(upper=0).sum()))
save(dur,'duration')
# Day 3 decision concentration and contribution of the target to rank order.
rankchange=[]
for period,g in [('full',q[q.day==3]),('post',q[(q.day==3)&(q.year>=2021)])]:
    for name in ['loss','gap','lossP','gapP','gapIV','gapRisk','iv0','target']:
        head=g.nlargest(int(np.ceil(len(g)/4)),name)
        rankchange.append(dict(period=period,score=name,n=len(head),hits=int(head.y100.sum()),events=int(g.y100.sum()),precision=head.y100.mean()))
save(rankchange,'top_quarter')
print('PASS duration checks')

# Require an actual mark-to-market loss at the decision, in addition to missing the target.
strict=[]
for year,group in test.groupby('year'):
    train=q[q.expiry<group.index.min()]
    f=q[(q.year==year)&(q.loss>0)]
    for col in ['gap','gapP','loss']:
        for quant in [.5,.75,.9]:
            threshold=train.groupby('day')[col].quantile(quant)
            strict.append(path(f'{col}_red_{int(quant*100)}',group,f[f[col]>=f.day.map(threshold)]))
morepaths=pd.concat(strict)
count=len(checked)
for tag,g in morepaths.groupby('rule'):risktrade(tag,g)
save(checked[count:],'strict')
save(morepaths.reset_index(),'strict_paths')
print('PASS loss-only variants',len(checked)-count)
