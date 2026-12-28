from test7 import load,boot,nw,S,ROOT,duckdb,np,pd
dest=S/'R008'
run=ROOT/'runs/R008'
base=['delta','beta','size','mom','rev','liq']
models={'alone':['downside'],'beta_only':base[:2],'design':base,'full':base+['vol'],'direct':['downside']+base[1:]+['vol']}
def panel():
    p,l,m,_=load('supplemental')
    z=p.drop(columns='bought').merge(l,on=['signal','ticker','group_id'],validate='1:1')
    assert len(z)==len(l) and (z.signal<z.entry).all()
    z['delta']=z.downside-z.beta
    dates=pd.read_csv(S/'R001/ks200_price.csv').date
    cal=pd.DataFrame({'day':dates,'num':np.arange(len(dates))})
    z['idx']=z.signal.map(cal.set_index('day').num)
    z['start']=(pd.to_datetime(z.signal).dt.to_period('M')-11).dt.start_time.dt.strftime('%Y-%m-%d')
    z['month']=z.signal.str[:7]+'-01'
    s=S.as_posix()
    controls=duckdb.sql(f"""
    select z.signal,z.ticker,
    ln(max(a.cap) filter(where day=signal and a.cap>0)) as size,
    case when count(a.amt) filter(where day>=month)=count(*) filter(where day>=month)
    then ln(1+avg(a.amt) filter(where day>=month)) end as liq,
    case when count(r.gross_return) filter(where day>=start and day<month)=count(*) filter(where day>=start and day<month)
    then product(1+r.gross_return) filter(where day>=start and day<month)-1 end as mom,
    case when count(r.gross_return) filter(where day>=month)=count(*) filter(where day>=month)
    then product(1+r.gross_return) filter(where day>=month)-1 end as rev,
    case when count(r.beta_return) filter(where num>idx-252)>=200
    then stddev_samp(r.beta_return) filter(where num>idx-252) end as vol
    from z join cal on num between idx-270 and idx and (day>=start or num>idx-252)
    left join '{s}/R004/daily.parquet' a on a.ticker=z.ticker and a.d=cast(day as date)
    left join '{s}/R005/daily.parquet' r on r.ticker=z.ticker and r.d=cast(day as date)
    group by z.signal,z.ticker""").df()
    z=z.merge(controls,on=['signal','ticker'],validate='1:1')
    assert len(z)==len(l)
    z['eligible']=np.isfinite(z[models['full']]).all(axis=1)
    z['observed']=z.signal.isin(load('observed')[2].signal)
    z.to_csv(dest/'panel.csv',index=False)
    print(z[models['full']].isna().sum(),z.groupby('observed').eligible.agg(['sum','size']))
    return z
def cross(g,model):
    cols=models[model]
    a=g[cols].to_numpy()
    sd=a.std(axis=0)
    assert len(a)>=100 and min(sd)>0
    X=np.column_stack([np.ones(len(g)),(a-a.mean(axis=0))/sd])
    y=g.ret.to_numpy()*10000
    coef,_,rank,sv=np.linalg.lstsq(X,y,rcond=None)
    assert rank==X.shape[1]
    return dict(zip(['intercept']+cols,coef),raw=coef[1]/sd[0],vif=np.linalg.inv(X.T@X/len(g))[1,1],
                r2=1-np.var(y-X@coef)/np.var(y),condition=sv[0]/sv[-1])
def fit(z):
    rows=[]
    for d,h in z.groupby('signal'):
        g=h[h.eligible].sort_values(['downside','ticker'])
        q=5*np.arange(len(g))//len(g)
        spread=(g.ret[q==4].mean()-g.ret[q==0].mean())*10000
        for model in [*models,'bought','clean']:
            t=g if model in models else g[g.bought] if model=='bought' else g[g.bought & ~g.flagged & ~g.locked]
            rows.append(dict(signal=d,entry=h.entry.iloc[0],observed=h.observed.iloc[0],model=model,n=len(t),available=len(h),spread=spread,
                **cross(t,model if model in models else 'full')))
    f=pd.DataFrame(rows)
    f.to_csv(run/'monthly.csv',index=False)
    return f
def report(f):
    results=[]; checks=[]; years=[]
    for name,sub in [('primary',f[f.observed]),('extension',f),('development',f[f.entry<'2020']),('confirmation',f[f.entry>='2020'])]:
        for model,g in sub.groupby('model'):
            terms=models.get(model,models['full'])
            for term in terms+(['spread'] if model=='design' else []):
                x=g[term].to_numpy()
                r=dict(sample=name,model=model,term=term,months=len(x),n=g.n.sum(),mean_bp=x.mean(),t=nw(x),positive=(x>0).mean(),avg_r2=g.r2.mean(),target_vif=g.vif.mean())
                lo,hi,p=boot(x,6)
                results.append(dict(r,low=lo,high=hi,p=p))
                if term==terms[0] or term=='spread':
                    for k in [3,12]:
                        checks.append([name,model,term,k,*boot(x,k)])
                    yr=g.entry.str[:4]
                    for y in sorted(set(yr)):years.append([name,model,term,y,x[yr!=y].mean()])
    pd.DataFrame(results).to_csv(run/'results.csv',index=False)
    pd.DataFrame(checks,columns='sample model term length low high p'.split()).to_csv(run/'blocks.csv',index=False)
    pd.DataFrame(years,columns='sample model term year mean_bp'.split()).to_csv(run/'omit_year.csv',index=False)
if __name__=='__main__':
    report(fit(panel()))
