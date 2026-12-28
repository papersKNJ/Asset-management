"""P001 H046-H050, from project root after build.py."""
from pathlib import Path
import numpy as np,pandas as pd,hashlib
from scipy.stats import norm,chi2
from scipy.special import expit
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

out=Path('runs/R020')
def log(f):print(f,hashlib.sha256(f.read_bytes()).hexdigest())
log(Path(__file__))
def read(k):
    f=Path('runs')/(k+'.csv')
    log(f)
    return pd.read_csv(f)
def save(z,k):pd.DataFrame(z).to_csv(out/(k+'.csv'),index=False)
m=read('R020/market')
m['slot']=m.index
by=m.set_index('date')
e=read('R019/months')[['roll','known','year','C','S1hit','rv22','iv','skew','rvhat','dte']].copy()
e['slot']=e.index
e['cyc']=1-e.C
e['post']=(e.year>=2021).astype(float)
e['prevret']=e.known.map(by.ret)
e['prevvol']=np.log1p(e.roll.map(read('R012/entry').set_index('roll').before))
assert np.allclose(e.rvhat,e.known.map(by.har)) and np.array_equal(e.cyc,e.known.map(by.cyc))
p=read('R009/paths')
risk=read('R007/risk')
p=p[p.days_left>0].merge(risk[['roll','date','Cclose','Pclose','imputed']].rename(columns={'Cclose':'cv','Pclose':'pv'}),on=['roll','date'],validate='1:1',how='left')
p['obsIV']=((p.cv+p.pv)*50).where((p.minvol>0)&(p.imputed==0))
controls=['iv','skew','rvhat','prevret','prevvol','dte','post']
p=p.merge(e[['roll','known','cyc','slot','year','S1hit','rv22']+controls],on='roll',validate='m:1').sort_values(['slot','day'])
p['delta']=p.obsIV-p.iv
p['rvchg']=p.date.map(by.har)-p.rvhat
p['rvAlt']=p.date.map(by.rv)-p.rv22
p['gapchg']=p.delta-p.rvchg
p['diff']=p.gapchg-p.rvchg
p['altDiff']=p.delta-2*p.rvAlt
p['lagVol']=np.log1p(p.groupby('roll').minvol.shift())
p['lagIV']=p.groupby('roll').delta.shift()
p['lagMissing']=p.lagIV.isna().astype(int)
p['lagIV']=p.lagIV.fillna(0.)
p['event']=p.S1pass.astype(int)
p['atRisk']=(p.day>=1)&((p.S1hit==0)|(p.day<=p.S1hit))
save(p[['roll','date','day','cyc','slot','known','obsIV','delta','rvchg','rvAlt','gapchg','lagIV','lagVol','lagMissing','event','atRisk']+controls],'panel')
def groups(z):
    for k,g in [('all',z),('pre',z[z.post==0]),('post',z[z.post==1])]:yield k,g
def ols(z,y,cols):
    cols=[c for c in cols if z[c].nunique()>1]
    x=np.column_stack([np.ones(len(z)),z[cols].to_numpy(float)])
    a=z[y].to_numpy(float)
    b,_,rank,_=np.linalg.lstsq(x,a,rcond=None)
    assert rank==len(cols)+1,(cols,rank)
    res=a-x@b
    inf=(x@np.linalg.inv(x.T@x))*res[:,None]
    return pd.Series(b,index=['const']+cols),pd.DataFrame(inf,columns=['const']+cols),res
def cov(z,inf,L):
    g=np.asarray(inf).reshape(len(z),-1)
    idx=z.slot.to_numpy(int)
    a=np.zeros((idx.max()+1,g.shape[1]))
    np.add.at(a,idx,g)
    v=a.T@a
    for h in range(1,L+1):
        w=(a[h:].T@a[:-h])*(1-h/(L+1))
        v+=w+w.T
    return v
def report(z,b,inf,L):
    se=np.sqrt(cov(z,inf,L)[0,0])
    return dict(n=len(z),est=b,se=se,lo=b-1.959964*se,hi=b+1.959964*se,p=2*norm.sf(abs(b/se)))
def effect(z,y,cols,test,L):
    b,i,_=ols(z,y,cols)
    return report(z,b[test],i[test],L)
primary=[]
roll=[]
hs=[1,2,3,5,10]
for h in hs:
    for sub,g in groups(p[(p.day==h)&p.delta.notna()]):
        for y in ['delta','rvchg','gapchg','diff','rvAlt','altDiff','raw']:
            r=effect(g,y if y!='raw' else 'delta',['cyc']+([] if y=='raw' else controls),'cyc',3)
            roll.append(dict(h=h,sample=sub,y=y,ncyc=int(g.cyc.sum()),**r))
            if h==2 and sub=='all' and y in ('delta','diff'):
                primary.append(dict(hyp='H046' if y=='delta' else 'H047',**r))
save(roll,'roll_lp')
# Discrete time hazard. Each monthly score combines every still-at-risk day.
a=p[p.atRisk].copy()
assert a.event.sum()==82 and a.roll.nunique()==133
a['y']=100*a.event
a['t2']=(a.day==2)*1
a['t3']=a.day.between(3,5)*1
a['t6']=a.day.between(6,10)*1
a['t11']=(a.day>10)*1
base=controls+['t2','t3','t6','t11']
ext=base+['lagIV','lagVol','lagMissing']
haz=[]
for sub,z in [('all',a),('early',a[a.day<=2]),('pre',a[a.post==0]),('post',a[a.post==1])]:
    prev=None
    for label,cs in [('base',base),('plus',ext)]:
        cols=['cyc']+[c for c in cs if z[c].nunique()>1]
        b,i,_=ols(z,'y',cols)
        X=sm.add_constant(z[cols].astype(float))
        fit=sm.GLM(z.event,X,family=sm.families.Binomial()).fit()
        assert fit.converged
        eta=X@fit.params-fit.params.cyc*z.cyc
        ame=100*(expit(eta+fit.params.cyc)-expit(eta)).mean()
        haz.append(dict(sample=sub,model=label,events=z.event.sum(),rolls=z.roll.nunique(),ame=ame,
            **report(z,b.cyc,i.cyc,3)))
        if prev is not None:
            r=report(z,prev[0]-b.cyc,prev[1]-i.cyc,3)
            haz.append(dict(sample=sub,model='reduction',events=z.event.sum(),rolls=z.roll.nunique(),ame=prev[2]-ame,**r))
            if sub=='all':primary.append(dict(hyp='H049',**r))
        prev=b.cyc,i.cyc,ame
save(haz,'hazard')
pred=[]
for year in range(2021,2027):
    tr=a[a.year<year]
    te=a[a.year==year]
    for label,cs in [('base',base),('plus',ext)]:
        for state in [0,1]:
            cols=[c for c in cs+['cyc']*state if tr[c].nunique()>1]
            b,_,_=ols(tr,'y',cols)
            prob=np.clip((b['const']+te[cols]@b[cols])/100,0,1)
            for k,r in te.iterrows():
                pred.append(dict(year=year,roll=r.roll,day=r.day,train_end=int(tr.year.max()),model=label,C=state,prob=prob[k],event=r.event))
pr=pd.DataFrame(pred)
pr['loss']=(pr.prob-pr.event)**2
save(pr,'predictions')
bs=[]
for k,z in [('all',pr),*pr.groupby('year')]:
    for label,w in z.groupby('model'):
        s=w.groupby('C').loss.mean()
        bs.append(dict(year=k,model=label,n=len(w)//2,nroll=w.roll.nunique(),withoutC=s[0],withC=s[1],gain=s[0]-s[1]))
save(bs,'brier')
# Conditional market LP. Regress using original calendar shifts before filtering.
lp=[]
for iv in ['iv30','vk']:
    z=m.copy()
    inputs=[iv,'ret','har','dry']+(['sk30'] if iv=='iv30' else [])
    z['state']=z.cyc.shift()
    z['shock']=z[iv].diff()
    z['dlag']=z.shock.shift()
    for x in inputs:z['lag_'+x]=z[x].shift()
    cs=['shock','dlag','ret','ab','post']+['lag_'+x for x in inputs]
    for x in cs:z['ix_'+x]=z.state*z[x]
    for h in hs:
        z['y']=z[iv].shift(-h)-z[iv]
        z['resp']=z[iv].shift(-h)-z[iv].shift()
        for sub,g in groups(z):
            g=g[g.slot+h<len(z)]
            if sub=='pre':g=g[g.slot+h<=z[z.post==0].slot.max()]
            if sub=='post':g=g[g.slot-2>=z[z.post==1].slot.min()]
            k=g.dropna(subset=inputs+['y'])
            r=effect(k,'y',['cyc','post']+inputs,'cyc',20)
            lp.append(dict(series=iv,sample=sub,h=h,model='C',**r))
            k=g.dropna(subset=cs+['resp','state'])
            co=[x for x in cs if k[x].nunique()>1]
            b,i,_=ols(k,'resp',['state']+co+['ix_'+x for x in co])
            r=report(k,b.ix_shock,i.ix_shock,20)
            lp.append(dict(series=iv,sample=sub,h=h,model='response',trend=b.shock,cyclic=b.shock+b.ix_shock,**r))
            if iv=='iv30' and h==5 and sub=='all':primary.append(dict(hyp='H050',**r))
save(lp,'market_lp')


# Adfuller equivalent OLS on unbroken p+2-session windows, MacKinnon approx only.
from statsmodels.tsa.adfvalues import mackinnonp
diagn=[]
for name in ['ret','ab','har','iv30','sk30','dry','vk']:
    z=pd.DataFrame(dict(dx=m[name].diff(),level=m[name].shift()))
    lag=['d'+str(j) for j in range(1,6)]
    for j,k in enumerate(lag):z[k]=z.dx.shift(j+1)
    z=z.dropna()
    x=sm.add_constant(z[['level']+lag])
    tstat=sm.OLS(z.dx,x).fit().tvalues.level
    diagn.append(dict(series=name,n=len(z),t=tstat,p_approx=mackinnonp(tstat,regression='c',N=1)))
save(diagn,'adf')
wald=[]
ir=[]
varinfo=[]
for iv in ['iv30','vk']:
    names=['ret','ab','har',iv]+(['sk30'] if iv=='iv30' else [])+['dry']
    n=len(names)
    for length in [1,2,5]:
        z=m.copy()
        cols=[]
        for j in range(1,length+1):
            for x in names:
                key=x+str(j)
                z[key]=z[x].shift(j)
                cols.append(key)
        for sub,g in groups(z):
            if sub!='all' and length!=2:continue
            if sub=='post':g=g.iloc[length:]
            g=g.dropna(subset=names+cols)
            mat=[]
            residuals=[]
            tests=[]
            for y in names:
                b,i,res=ols(g,y,cols+['post'])
                mat.append(b[cols].to_numpy())
                residuals.append(res)
                for source in names:
                    if source==y:continue
                    lag=[source+str(j) for j in range(1,length+1)]
                    v=cov(g,i[lag],20)
                    a1=b[lag].to_numpy()
                    W=a1@np.linalg.solve(v,a1)
                    r=dict(series=iv,sample=sub,lags=length,source=source,y=y,n=len(g),lag1=a1[0],
                        se1=np.sqrt(v[0,0]),W=W,p=chi2.sf(W,length))
                    wald.append(r)
                    if iv=='iv30' and sub=='all' and length==2 and source=='dry' and y in (iv,'ab'):
                        primary.append(dict(hyp='H048_'+y,n=len(g),est=a1[0],se=r['se1'],lo=a1[0]-1.959964*r['se1'],
                                     hi=a1[0]+1.959964*r['se1'],p=r['p'],W=W))
            A=np.vstack([mat,np.eye(n*(length-1),n*length)])
            rho=max(abs(np.linalg.eigvals(A)))
            E=np.asarray(residuals).T
            corr=[]
            for j,name in enumerate(names):
                er=pd.Series(E[:,j],index=g.slot).reindex(z.index)
                corr.append(er.autocorr(1))
            varinfo.append(dict(series=iv,sample=sub,lags=length,n=len(g),rho=rho,acIV=corr[3],acAbs=corr[1],max_abs_ac1=max(abs(np.array(corr)))))
            if length!=2:continue
            V=E.T@E/(len(g)-len(b))
            for order in ['last','first']:
                idx=list(range(n)) if order=='last' else [n-1]+list(range(n-1))
                impact=np.linalg.cholesky(V[np.ix_(idx,idx)])[np.argsort(idx),idx.index(n-1)]
                state=np.r_[impact,np.zeros(n*(length-1))]
                for h in range(11):
                    ir.append(dict(series=iv,sample=sub,order=order,h=h,iv=state[3],har=state[2],gap=state[3]-state[2],ab=state[1],ret=state[0],dry=state[n-1]))
                    state=A@state
save(ir,'responses')
save(wald,'granger')
save(varinfo,'varinfo')
f=pd.DataFrame(primary).sort_values('hyp')
assert len(f)==6 and np.isfinite(f.p).all()
f['holm']=multipletests(f.p,method='holm')[1]
save(f,'tests')
print(f.round(5).to_string(index=False))
