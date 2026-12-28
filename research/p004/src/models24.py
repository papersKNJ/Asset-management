"""R024 conditional responses. P&L in bp, activity changes in percentage points."""
from data24 import ROOT,S,R,D,B,np,pd,same,read,metrics,variants,drop,deps,sa,sk,duckdb
from hedge22 import holm,slope
import statsmodels.api as sm
from scipy.stats import norm
controls=['credit','foreign','institution','margin','rotation']
def std(z):return (z-z.mean())/z.std()
def multileg():
    moves=duckdb.sql(f"""select d::varchar as day,ticker,gross_return from '{S.as_posix()}/R005/daily.parquet'
           where ticker in ('005930','000660') and d between '2017-02-02' and '2026-01-02' """).df()
    q=moves.pivot(index='day',columns='ticker',values='gross_return')
    d=read(D/'daily.csv')
    m=read(B/'daily.csv').set_index('date')
    prices=q.join(m.market)
    assert m.index.equals(prices.index) and prices.notna().all().all()
    val=(1+prices).groupby(m.signal).cumprod()
    changes=(val-val.groupby(m.signal).shift(fill_value=1))*1e4
    z=changes[[sa,sk]].sub(changes.market,axis=0)
    z.insert(0,'market_pnl',m.market_pnl)
    out=[];stats=[]
    for name,g in d.groupby('portfolio'):
        g=g.set_index('date').copy()
        co=[]
        for sig,sub in g.groupby('signal'):
            xx=z.loc[:sig].tail(252)
            if len(xx)==252:
                b=np.linalg.lstsq(np.column_stack([np.ones(252),xx]),g.loc[xx.index,'unadjusted'],rcond=None)[0][1:]
            else:b=np.array([sub.hedge_beta.iloc[0],0,0])
            co.append([sig,len(xx),*b])
        g=g.join(pd.DataFrame(co,columns=['signal','n','bm','bs','bk']).set_index('signal'),on='signal')
        g['triple']=g.raw-(g[['bm','bs','bk']].values*z.values).sum(axis=1)
        for warm in [False,True]:
            v=g[g.n==252] if warm else g
            for dep in ['controlled','triple']:
                coef=np.linalg.lstsq(np.column_stack([np.ones(len(v)),z.loc[v.index]]),v[dep],rcond=None)[0]
                stats.append([name,warm,dep,v.signal.nunique(),v[dep].sum()/v.signal.nunique(),*coef[1:]])
        out.append(g.reset_index()[['date','ym','portfolio','signal','n','bm','bs','bk','triple']])
    pd.DataFrame(stats,columns='portfolio warm dep months mean beta sa sk'.split()).to_csv(R/'triple.csv',index=False)
    out=pd.concat(out)
    out.to_csv(D/'triple.csv',index=False)
    return out.groupby(['portfolio','ym']).triple.sum()
def combine():
    p=read(D/'pnl.csv').join(multileg(),on=['portfolio','ym'])
    m=read(B/'monthly.csv').set_index('ym')
    c=read(D/'concentration.csv')
    a=read(D/'activity.csv').query('h==0').set_index('ym')
    for v,sub in c.groupby('universe'):
        for k in metrics+['samsung','hynix']:m[v+'_'+k]=sub.set_index('ym')['d_'+k]
    for k in variants:
        for dep in deps+['triple']:m[k+'_'+dep]=p[p.portfolio==k].set_index('ym')[dep]
    same(m.dhhi,m.all_hhi)
    for dep in deps:same(m[dep],m['all_'+dep])
    for v in ['turn','cap','util']:m[v]=a[v+'_gap']
    assert m.notna().all().all() and len(m)==106
    m.to_csv(D/'analysis.csv')
    return m
def design(m,shock,dep,extra=[]):
    z=std(m[controls+[shock]+extra+['index',dep]])
    return sm.add_constant(pd.concat([z.iloc[:,:-2],z.shift().add_suffix('_l1')],axis=1))
def result(X,y,col,h):
    ok=y.notna()&X.notna().all(axis=1)
    fit=sm.OLS(y[ok],X[ok]).fit(cov_type='HAC',cov_kwds={'maxlags':max(3,h+1),'use_correction':True})
    assert fit.model.rank==X.shape[1]
    b=fit.params[col];se=fit.bse[col]
    return [int(ok.sum()),b,se,b-1.96*se,b+1.96*se,fit.pvalues[col]]
def lp(m):
    rows=[]
    for v in drop:
        for port in variants:
            for dep in deps+['triple']:
                for k in metrics:
                    if k!='hhi' and (v,port) not in [('both','neutral'),('both','both'),('all','all')]:continue
                    shock=v+'_'+k
                    y=port+'_'+dep
                    cases={'base':[]}
                    if v=='both' and k=='hhi' and port in ['both','neutral','no26']:
                        cases.update(it=['it'],names=['all_samsung','all_hynix'],full=['it','all_samsung','all_hynix'])
                    for case,extra in cases.items():
                        X=design(m,shock,y,extra)
                        for h in [0,1,3,6,12]:
                            f=m[y] if h==0 else m[y].rolling(h).sum().shift(-h)
                            rows.append([v,port,k,dep,case,h,m[shock].std(),*result(X,f,shock,h)])
    heads='n effect se low high p'
    t=pd.DataFrame(rows,columns=('universe portfolio metric dep spec h unit '+heads).split())
    main=t.query("universe=='both' and portfolio=='neutral' and dep!='triple' and spec=='base' and h in [3,6]").index
    assert len(main)==20
    t.loc[main,'adj']=holm(t.loc[main,'p'])
    t.to_csv(R/'lp.csv',index=False)
    ref=read(ROOT/'runs/R023/family.csv').query("variable=='dhhi'").sort_values(['dep','h'])
    old=t.query("universe=='all' and portfolio=='all' and metric=='hhi' and dep!='triple' and h<12").sort_values(['dep','h'])
    same(ref[['effect','se']],old[['effect','se']],1e-6)
    a=read(D/'activity.csv')
    rows=[]
    for v in drop:
        shock=v+'_hhi'
        for key in ['turn','cap','util']:
            X=design(m,shock,key)
            for h in [0,1,3,6,12]:
                q=a[a.h==h].set_index('ym')
                y=q[key+'_change'].reindex(m.index)
                rows.append([v,key,h,*result(X,y,shock,h)])
    t=pd.DataFrame(rows,columns=('universe channel h '+heads).split())
    i=t.query("universe=='both' and h in [3,6]").index
    t.loc[i,'adj']=holm(t.loc[i,'p'])
    t.to_csv(R/'reallocation.csv',index=False)
def dl(m):
    rows=[];coeff=[]
    for v,port in [('all','all'),('ex_sa','ex_sa'),('ex_sk','ex_sk'),('both','both'),('both','common'),('both','neutral'),('both','no26')]:
        for dep in deps+['triple']:
            for metric in metrics:
                if metric!='hhi' and port!='neutral':continue
                for h,now in [(6,False),(12,False),(6,True)]:
                    key=v+'_'+metric
                    b=std(m[key])
                    x=std(m[controls+['index']]).shift(1)
                    for j in range(0 if now else 1,h+1):x['l'+str(j)]=b.shift(j)
                    X=sm.add_constant(x.dropna())
                    model=sm.OLS(m.loc[X.index,port+'_'+dep],X).fit(cov_type='HAC',cov_kwds={'maxlags':h+1,'use_correction':True})
                    vec=np.r_[np.zeros(len(X.columns)-h),np.ones(h)]
                    a=vec@model.params;se=np.sqrt(vec@model.cov_params()@vec)
                    item=[v,port,dep,metric,h,now]
                    rows.append([*item,len(X),a,se,a-1.96*se,a+1.96*se,2*norm.sf(abs(a/se))])
                    for j in range(0 if now else 1,h+1):coeff.append([*item,j,model.params['l'+str(j)],model.bse['l'+str(j)]])
    head='universe portfolio dep metric lags current '
    pd.DataFrame(rows,columns=(head+'n effect se low high p').split()).to_csv(R/'dl.csv',index=False)
    pd.DataFrame(coeff,columns=(head+'lag effect se').split()).to_csv(R/'dl_coef.csv',index=False)
if __name__=='__main__':
    m=combine();lp(m);dl(m)
    print('PASS R023 LP benchmark and 20/6 primary tests')
