from test7 import ROOT,S,duckdb,np,pd
D=S/'R010'
R=ROOT/'runs/R010'
features=['rv20','volshock','shock','depth','momentum','amount']
outcomes=['raw','hedged','change']
def inputs(tag):
    cal=pd.read_csv(S/'R006/market_supplement.csv')
    assert cal.date.is_monotonic_increasing and cal.date.is_unique
    days=cal.date.to_list()
    members=pd.read_csv(S/'R003/month_end.csv',dtype={'ticker':str})
    assert not members.duplicated(['date','ticker']).any()
    amt=duckdb.sql(f"""select d::varchar as day,ticker,amt from '{S.as_posix()}/R004/daily.parquet'
        where d>='2009-12-01' and d<'2025-12-01'""").df().pivot(index='day',columns='ticker',values='amt')
    d=pd.read_csv(S/'R009'/(tag+'.csv'))
    m=pd.read_csv(S/'R007'/(tag+'_months.csv'))
    t=d.groupby('signal')[['raw','hedged','zero']].sum()
    assert np.allclose(t.raw.values,m.spread*10000,atol=1e-8,rtol=0)
    assert (m.signal<m.entry).all() and (m.entry<m.exit).all()
    t['change']=t.hedged-t.raw
    t['partial']=t.raw+.8*t.change
    t=t.join(m.set_index('signal')[['entry','exit','market','tail_locked','tail_flagged']])
    rows=[]
    for s in t.index:
        j=days.index(s)
        window=cal[tag].iloc[j-251:j+1].to_numpy()
        assert len(window)==252 and np.isfinite(window).all()
        price=np.cumprod(1+window)
        tick=members.loc[members.date==s,'ticker']
        a=amt.reindex(index=days[j-20:j+1],columns=tick).dropna(axis=1)
        assert a.shape[1]>=.9*len(tick) and (a>=0).all().all(),(s,a.shape)
        v=a.sum(axis=1).to_numpy()
        sd=lambda x:x.std(ddof=1)
        rows.append([s,sd(window[-20:])*np.sqrt(252),sd(window[-5:])/sd(window[-63:]),
                     window[-1]/sd(window[-21:-1]),1-price[-1]/price.max(),np.prod(1+window[-63:])-1,
                     v[-1]/v[:-1].mean(),len(tick),a.shape[1],v[-1],v[:-1].mean(),days[j-251]])
    controls=pd.DataFrame(rows,columns=['signal']+features+['members','balanced','amt_today','amt_base','first']).set_index('signal')
    z=t.join(controls)
    assert np.isfinite(z[features+outcomes]).all().all()
    z.to_csv(D/(tag+'.csv'))
    print(tag,len(z),(z.balanced/z.members).min(),z.balanced.min())
    return z
def holm(p):
    order=np.argsort(p)
    adj=np.empty_like(p,dtype=float)
    adj[order]=np.minimum(1,np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)))
    return adj
def fit(X,Y):
    x=X-X.mean(0)
    y=Y-Y.mean(0)
    ss=(x*x).sum(0)[:,None]
    b=x.T@y/ss
    u=x[:,:,None]*(y[:,None,:]-x[:,:,None]*b)
    v=(u*u).sum(0)+2*sum((1-i/7)*(u[i:]*u[:-i]).sum(0) for i in range(1,7))
    return b,b*ss/np.sqrt(v)
def bootstrap(X,Y,k):
    n=len(X)
    starts=np.random.default_rng(4001).integers(n,size=(10000,(n+k-1)//k))
    ix=((starts[:,:,None]+np.arange(k))%n).reshape(10000,-1)[:,:n]
    out=[]
    for j in np.split(ix,40):
        x,y=X[j],Y[j]
        x=x-x.mean(1,keepdims=True)
        y=y-y.mean(1,keepdims=True)
        ss=(x*x).sum(1)[:,:,None]
        assert ss.min()>1e-10
        out.append((x.transpose(0,2,1)@y)/ss)
    return np.concatenate(out)
def run():
    a=inputs('observed')
    b=inputs('supplemental')
    pd.testing.assert_frame_equal(a,b.loc[a.index],check_dtype=False)
    tests=[];cuts=[];sens=[];leave=[];cor=[]
    for name,g in [('primary',a),('extension',b),('development',b[b.entry<'2020']),('confirmation',b[b.entry>='2020'])]:
        X=g[features].to_numpy()
        sd=X.std(0)
        X=(X-X.mean(0))/sd
        Y=g[outcomes].to_numpy()
        coef,t=fit(X,Y)
        assert np.linalg.matrix_rank(X)==6
        joint=np.linalg.lstsq(X,Y-Y.mean(0),rcond=None)[0]
        alt=fit(X,g[['partial','zero']].to_numpy())[0]
        for k in [6,3,12]:
            z=bootstrap(X,Y,k)
            lo,hi=np.quantile(z,[.025,.975],axis=0)
            p=(1+(np.abs(z-coef)>=np.abs(coef)).sum(0))/10001
            adj=holm(p.ravel()).reshape(p.shape)
            for i,f in enumerate(features):
                for j,u in enumerate(outcomes):
                    tests.append([name,k,f,u,len(g),sd[i],coef[i,j],lo[i,j],hi[i,j],t[i,j],p[i,j],adj[i,j],len(z)])
        yr=g.entry.str[:4]
        for y in sorted(set(yr)):
            mask=yr!=y
            by=fit(X[mask],Y[mask])[0]
            for i,f in enumerate(features):leave.append([name,y,f,*by[i]])
        for i,f in enumerate(features):
            cor.append([name,f,*np.corrcoef(X.T)[i]])
            sens.append([name,f,*joint[i],*alt[i]])
            low,high=g[f].quantile([1/3,2/3])
            group=np.where(g[f]<=low,0,np.where(g[f]<=high,1,2))
            for q in range(3):
                h=g[group==q]
                assert len(h)>0
                cuts.append([name,f,q+1,len(h),low,high,h[f].mean(),*h[outcomes].mean(),h.market.mean()*10000,(h.raw>0).mean(),(h.hedged>0).mean()])
    for fn,rows,cols in [
        ('tests',tests,'sample block state series months sd slope_bp low high nw_t p holm draws'),
        ('terciles',cuts,'sample state group_id n lower upper state_mean raw hedged change market_bp raw_win hedged_win'),
        ('sensitivity',sens,'sample state joint_raw joint_hedged joint_change hedge80 zero'),
        ('omit_year',leave,'sample omitted state raw hedged change'),
        ('correlation',cor,'sample state '+' '.join(features))]:
        pd.DataFrame(rows,columns=cols.split()).to_csv(R/(fn+'.csv'),index=False)
if __name__=='__main__':run()
