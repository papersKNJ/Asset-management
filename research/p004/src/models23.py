"""Calendar LP, recursive VAR and contemporaneous attribution; never use monthly reports as tradable signals."""
from data23 import R,D,read,np,pd,same,base,deps
from hedge22 import holm
import statsmodels.api as sm
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import adfuller
from scipy.stats import norm
def std(x):return (x-x.mean())/x.std()
def adjust(df,groups):
    df['adj']=df.groupby(groups).p.transform(holm)
    return df
def lp_one(d,freq,spec,names,dep,focus,horizons):
    day=freq=='day'
    z=std(d[names+['index',dep]])
    controls=z[names].copy()
    if spec=='market':controls['index']=z['index']
    X=sm.add_constant(pd.concat([controls]+[z.shift(i).add_suffix('_'+str(i)) for i in range(1,6 if day else 2)],axis=1))
    result=[]
    for h in horizons:
        y=d[dep] if not h else d[dep].rolling(h).sum().shift(-h)
        ok=X.notna().all(axis=1)&y.notna()
        if spec=='no2020':ok&=~(d.ym//100).eq(2020)
        if spec=='no201704':ok&=d.ym.ne(201704)
        model=sm.OLS(y[ok],X[ok]).fit(cov_type='HAC',cov_kwds={'maxlags':max(h+1,10 if day else 3),'use_correction':True})
        assert model.model.rank==X.shape[1]
        for col in focus:
            b=model.params[col];se=model.bse[col]
            result.append([freq,spec,dep,h,col,ok.sum(),d[col].std(),b,se,b-1.96*se,b+1.96*se,
                           model.pvalues[col],model.rsquared,model.rsquared_adj])
    return result
def projections(m,d):
    rows=[]
    for dep in deps:
        for spec in ['main','market','no2020','no201704']:
            rows+=lp_one(m,'month',spec,base,dep,base,[0,1,3,6])
            rows+=lp_one(m,'month',spec,['individual' if s=='foreign' else s for s in base],dep,['individual'],[0,1,3,6])
        for orig,alternatives in [('dhhi',['dtop5','dtop10','topperf','davailable']),('credit',['lower']),
                                ('margin',['leverage']),('rotation',['disp','it']),('foreign',['daily_sum'])]:
            for name in alternatives:
                rows+=lp_one(m,'month','replace_'+name,[name if v==orig else v for v in base],dep,[name],[0,3])
        for v in ['foreign','institution','individual']:
            rows+=lp_one(m,'month','single',[v,'credit','margin','rotation','dhhi'],dep,[v],[0,3])
        for spec in ['main','market']:
            rows+=lp_one(d,'day',spec,['credit','foreign'],dep,['credit','foreign'],[0,1,5,20])
    out=pd.DataFrame(rows,columns='freq spec dep h variable n unit effect se low high p r2 adj_r2'.split())
    adjust(out,['freq','spec','h']).to_csv(R/'lp.csv',index=False)
def impulse(z,n,p):
    k=8
    b=np.linalg.solve(z[:-k,:-k],z[:-k,-k:])
    cov=(z[-k:,-k:]-z[-k:,:-k]@b)/(n-len(b))
    lags=b[1:].reshape(p,k,k).transpose(0,2,1)
    ir=[np.linalg.cholesky(cov)]
    for h in range(1,7):
        ir.append(sum(lags[j]@ir[h-j-1] for j in range(min(h,p))))
    return np.array(ir)
def varsuite(m):
    diag=[];est=[];dec=[];wald=[]
    adf=[]
    for name in base+['individual','index',*deps]:
        a=adfuller(m[name],maxlag=6,autolag='BIC',result_object=False)
        adf.append([name,a[0],a[1],a[2]])
    pd.DataFrame(adf,columns=['variable','stat','p','lags']).to_csv(R/'adf.csv',index=False)
    for dep in deps:
        for spec in ['main','retail','market_first','reverse','lag2']:
            cols=base+['index']
            if spec=='retail':cols[1]='individual'
            if spec=='market_first':cols=['index']+base
            if spec=='reverse':cols=cols[::-1]
            cols=cols+[dep]
            k=2 if spec=='lag2' else 1
            y=m[cols]
            fit=VAR(y).fit(k)
            rho=max(abs(1/fit.roots))
            diag.append([spec,dep,k,fit.nobs,rho,fit.test_whiteness(6,adjusted=True).pvalue,fit.aic,fit.bic])
            if spec in ['main','retail']:fit.params.to_csv(R/f'{spec}_{dep}_coef.csv')
            vals=y.values
            z=np.column_stack([np.ones(len(y)-k)]+[vals[k-j:-j] for j in range(1,k+1)]+[vals[k:]])
            ir=impulse(z.T@z,len(z),k)
            same(ir,fit.orth_ma_rep(6),1e-6)
            if spec in ['main','retail']:
                rng=np.random.default_rng(4023)
                sim=[]
                for _ in range(2000):
                    ix=((rng.integers(len(z),size=((len(z)+5)//6,1))+np.arange(6))%len(z)).ravel()[:len(z)]
                    u=z[ix]
                    sim.append(impulse(u.T@u,len(z),k))
                sim=np.array(sim)
                assert np.isfinite(sim).all()
            for j,name in enumerate(cols):
                if j<7:
                    if spec=='main' or (spec=='retail' and name=='individual'):
                        test=fit.test_causality(dep,[name],kind='wald')
                        wald.append([dep,name,test.test_statistic,test.pvalue])
                    for target in ['index',dep]:
                        idx=cols.index(target)
                        for h in [0,1,3,6]:
                            a=0 if not h else 1
                            effect=ir[a:h+1,idx,j].sum()
                            lo,hi=(np.quantile(sim[:,a:h+1,idx,j].sum(axis=1),[.025,.975])
                                  if spec in ['main','retail'] else (np.nan,np.nan))
                            est.append([spec,dep,name,target,h,ir[0,j,j],effect,lo,hi])
                for h in [1,3,6]:
                    share=(ir[:h,-1,:]**2).sum(axis=0)
                    dec.append([spec,dep,h,name,100*share[j]/share.sum()])
    for data,fn,header in [(diag,'diagnostics','spec dep lags n radius white_p aic bic'),(est,'irf','spec dep shock target h unit effect low high'),(dec,'fevd','spec dep h source share')]:
        pd.DataFrame(data,columns=header.split()).to_csv(R/f'{fn}.csv',index=False)
    a=pd.DataFrame(wald,columns=['dep','variable','chi2','p'])
    a['adj']=holm(a.p)
    a.to_csv(R/'var_lags.csv',index=False)
def associations(m):
    rows=[];omit=[];bins=[]
    for dep in deps:
        for col in base+['individual']:
            g=pd.qcut(m[col],3,labels=False,duplicates='drop')
            for val,v in m.groupby(g):
                bins.append([dep,col,val+1,len(v),v[col].min(),v[col].max(),v[dep].mean(),v['index'].mean()])
        for spec,cols in [('market',['index']),('flows',base),('full',base+['index']),('breadth',base+['index','middle'])]:
            x=sm.add_constant(std(m[cols]))
            fit=sm.OLS(m[dep],x).fit(cov_type='HAC',cov_kwds={'maxlags':3,'use_correction':True})
            for c in cols:rows.append([dep,spec,c,fit.params[c],fit.pvalues[c],fit.rsquared,fit.rsquared_adj])
            if spec=='flows':
                for yr in sorted(set(m.ym//100)):
                    idx=m.ym//100!=yr
                    b=sm.OLS(m.loc[idx,dep],x[idx]).fit()
                    for c in cols:omit.append([dep,yr,c,b.params[c]])
    for data,fn,cols in [(rows,'association','dep spec variable effect p r2 adj_r2'),(omit,'omit','dep year variable effect'),(bins,'states','dep variable tercile n low high mean_bp market_bp')]:
        pd.DataFrame(data,columns=cols.split()).to_csv(R/f'{fn}.csv',index=False)
if __name__=='__main__':
    m=read(D/'monthly.csv');d=read(D/'daily.csv')
    projections(m,d)
    varsuite(m)
    associations(m)
    print('PASS LP, VAR and monthly states')
