"""R022 daily reduced-form VAR, block confidence intervals and conditional associations."""
from hedge22 import R,D,A,read,holm,same,np,pd
import json,hashlib,statsmodels.api as sm
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import adfuller

names=['vix','rate','fx','index','middle','pnl']
def panel(sample):
    d=read(D/f'{sample}_daily.csv').set_index('date')
    frame=pd.DataFrame(index=d.index)
    for line in (A/'sources.jsonl').read_text().splitlines():
        rec=json.loads(line)
        f=A/(rec['name']+'.csv')
        assert hashlib.sha256(f.read_bytes()).hexdigest()==rec['sha']
        v=read(f).set_index('observation_date').iloc[:,0].dropna()
        assert v.index.is_unique and v.index.is_monotonic_increasing
        label=dict(VIXCLS='vix',DGS10='rate',DEXKOUS='fx')[rec['name']]
        idx=v.index.searchsorted(d.index,side='left')-1
        assert idx.min()>=1
        values=v.iloc[idx].values
        frame[label+'_date']=v.index[idx]
        frame[label+'_level']=values
        frame[label]=100*np.diff(values if label=='rate' else np.log(values),prepend=np.nan)
        assert (frame[label+'_date']<frame.index).all()
    frame['index']=d.market*10000
    frame[['middle','raw','hedged','pnl']]=d[['middle','raw','hedged','controlled']]
    frame=frame.iloc[1:].copy()
    assert frame.notna().all().all()
    frame.to_csv(D/f'{sample}_factors.csv')
    return frame
def design(y,p):
    return np.column_stack([np.ones(len(y)-p)]+[y[p-i:len(y)-i] for i in range(1,p+1)]+[y[p:]])
def response(q,n,p):
    k=6
    b=np.linalg.solve(q[:-k,:-k],q[:-k,-k:])
    cov=(q[-k:,-k:]-q[-k:,:-k]@b)/(n-len(b))
    a=b[1:].reshape(p,k,k).transpose(0,2,1)
    ir=[np.linalg.cholesky(cov)]
    for i in range(1,11):
        ir.append(sum(a[j]@ir[i-j-1] for j in range(min(i,p))))
    return np.stack(ir)
def ir_boot(z,p):
    n=len(z)
    rng=np.random.default_rng(4022)
    draws=[]
    # Resample predictor-response bundles together. Do not splice disjoint paths across block boundaries.
    for _ in range(1000):
        ix=((rng.integers(n,size=((n+19)//20,1))+np.arange(20))%n).ravel()[:n]
        a=z[ix]
        draws.append(response(a.T@a,n,p))
    return np.stack(draws)
def fit(f,sample,case,p,order,dep,save):
    v=f[order[:-1]+[dep]].copy()
    v.columns=order
    v=v.reset_index(drop=True)
    model=VAR(v).fit(p,trend='c')
    w=model.test_whiteness(15,adjusted=True)
    radius=max(abs(1/model.roots))
    assert radius<1
    save['diagnostics'].append([sample,case,p,len(v),model.nobs,radius,w.pvalue,model.aic,model.bic])
    z=design(v.values,p)
    ir=response(z.T@z,len(z),p)
    same(ir,model.orth_ma_rep(10),1e-7)
    j=order.index('pnl')
    main=case=='main'
    bands=case in ['main','long','raw','old']
    boot=ir_boot(z,p) if bands else None
    for k,shock in enumerate(order):
        for r,target in enumerate(order):
            if target not in ['pnl','index','middle','fx']:continue
            for label,start,stop in [('day0',0,1),('day1_5',1,6),('day0_5',0,6),('day1_10',1,11)]:
                value=ir[start:stop,r,k].sum()
                bounds=np.quantile(boot[:,start:stop,r,k].sum(1),[.025,.975]) if bands else [np.nan,np.nan]
                save['irf'].append([sample,case,shock,target,label,ir[0,k,k],value,*bounds])
        for h in [1,5,10]:
            a=np.square(ir[:h,j,:]).sum(0)
            save['fevd'].append([sample,case,shock,h,100*a[k]/a.sum()])
    reg=sm.OLS(z[:,-1],z[:,:-6]).fit(cov_type='HAC',cov_kwds={'maxlags':10,'use_correction':True})
    same(reg.params,model.params.iloc[:,-1])
    tests=[]
    for i in range(5):
        mat=np.eye(len(reg.params))[1+i+6*np.arange(p)]
        test=reg.wald_test(mat,scalar=True,use_f=False)
        tests.append([sample,case,order[i],p,float(test.statistic),float(test.pvalue)])
    for row,adj in zip(tests,holm([r[-1] for r in tests])):
        save['lagtests'].append(row+[adj])
    if main:
        pd.DataFrame(model.params).to_csv(R/f'{sample}_coefficients.csv')
        for k in range(6):
            for h in range(11):
                save['paths'].append([sample,order[k],h,ir[h,j,k],*np.quantile(boot[:,h,j,k],[.025,.975])])
def explain(f,sample,save):
    for c in names:
        a=adfuller(f[c],maxlag=10,autolag='BIC',result_object=False)
        save['adf'].append([sample,c,a[0],a[1],a[2],a[3]])
    for dep in ['raw','hedged','pnl']:
        for num,cols in enumerate([['index'],['index','vix','rate','fx'],['index','middle'],names[:-1]]):
            x=f[cols]
            mod=sm.OLS(f[dep],sm.add_constant(x)).fit(cov_type='HAC',cov_kwds={'maxlags':10,'use_correction':True})
            for c in cols:
                save['assoc'].append([sample,dep,num,c,mod.rsquared,mod.params[c],
                                     mod.params[c]*x[c].std(),mod.bse[c],mod.pvalues[c]])
    for c in names[:-1]:
        # Same-day associations, no use to form positions.
        g=pd.qcut(f[c].rank(method='average'),5,labels=False)
        for i,u in f.groupby(g):
            save['states'].append([sample,c,i+1,len(u),u[c].min(),u[c].max(),*u[['index','middle','raw','hedged','pnl']].mean().tolist()])
def main():
    headers={'diagnostics':'sample case lags days n radius whiteness_p aic bic','adf':'sample variable t p lag n',
        'irf':'sample case shock target period unit effect low high','fevd':'sample case shock horizon pct',
        'lagtests':'sample case source lags chi2 p holm','paths':'sample shock day effect low high',
        'assoc':'sample dep model factor r2 coef one_sd se p','states':'sample factor q days low high index middle raw hedged pnl'}
    out={k:[] for k in headers}
    for s in ['expanded','historical']:
        f=panel(s)
        explain(f,s,out)
        for case,p,order,dep in [('main',5,names,'pnl'),('short',1,names,'pnl'),('long',10,names,'pnl'),
                    ('swap',5,['fx','rate','vix','middle','index','pnl'],'pnl'),
                    ('raw',5,names,'raw'),('old',5,names,'hedged')]:
            fit(f,s,case,p,order,dep,out)
    for key,cols in headers.items():
        pd.DataFrame(out[key],columns=cols.split()).to_csv(R/f'{key}.csv',index=False)
    print('PASS VAR paths vs statsmodels, lag estimates, stability, 8x1000 blocks')
if __name__=='__main__':
    main()
