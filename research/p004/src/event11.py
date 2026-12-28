import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
from state10 import S,ROOT,np,pd,duckdb,holm
R=ROOT/'runs/R011'
D=S/'R011'
H=[1,3,5,10,20,40,60]
levels=[90,95,99]
def signals(tag):
    m=pd.read_csv(S/'R006/market_supplement.csv',index_col='date')[tag]
    v=m.rolling(5).std()/m.rolling(63).std()
    n=v.shift().rolling(252,min_periods=180).count()
    rank=(v.rolling(253,min_periods=181).rank(method='max')-1)/n
    f=pd.DataFrame(dict(market=m,ratio=v,history=n,rank=rank,side=np.sign(m)))
    for k in levels:
        high=rank>=k/100
        f['first'+str(k)]=high & ~high.shift(fill_value=False)
    return f
def prices():
    src=(S/'R005/daily.parquet').as_posix()
    lut={}
    for t,d,c,r,h,s,u in duckdb.sql(f"""select ticker,d::varchar,can_trade,gross_return,holding_return,state,successor
        from '{src}' where d>='2010-02-01' and d<='2026-01-02' and
        (needed or ticker in (select successor from '{src}' where state='stock_exit'))""").fetchall():
        lut[t,d]=(c,r,h,s,u)
    return lut
def firstpart(group,e,dates,lut):
    # A one-unit equal weight leg purchased at the event entry close.
    val=np.zeros(len(dates));flag=np.zeros(len(dates),bool);lock=flag.copy()
    missed=0
    for t in group:
        if not lut[t,e][0]:
            missed+=1
            val+=1
            continue
        nav=1.
        for j,day in enumerate(dates):
            c,r,h,s,u=lut[t,day]
            assert r is not None and s!='after_exit',(e,t,day,s)
            nav*=1+r
            val[j]+=nav
            if h is None:flag[j]=True
            if s=='stock_exit':t=u
            if not lut[t,day][0]:lock[j]=True
    return np.diff(np.r_[1,val/len(group)])*10000,missed,flag,lock
def build(tag,lut):
    d=pd.read_csv(S/'R009'/(tag+'.csv'))
    p=pd.read_csv(S/'R007'/(tag+'_positions.csv'),dtype={'ticker':str})
    assert d.date.is_unique and (d.date.values[:-1]==d.prev.values[1:]).all()
    dates=[d.signal.iloc[0],d.prev.iloc[0]]+d.date.tolist()
    days=pd.read_csv(S/'R001/ks200_price.csv').date.tolist()
    assert dates==days[days.index(dates[0]):days.index(dates[-1])+1]
    f=signals(tag).loc[dates[:-61]].copy()
    f.index.name='shock_date'
    f['entry']=dates[1:-60]
    f['end']=dates[61:]
    f['formation']=d.signal.values[:len(f)]
    f['beta_gap']=d.a.values[:len(f)]
    assert f.notna().all().all() and (f.formation<=f.index).all()
    assert (f['rank'].between(0,1)).all()
    n=len(f)
    assert len(d)==n+59
    # Daily contributions after every regular monthly reset.
    q={}
    for col in ['q1','q5']:
        v=(1+d[col]).groupby(d.signal).cumprod()
        q[col]=(v-v.groupby(d.signal).shift(fill_value=1)).values*10000
    base=np.column_stack([q['q1'],q['q5'],d.raw,d.hedged])
    paths=np.empty((n,60,4))
    misses=np.zeros(n,int)
    flags=np.zeros(len(d),bool);locks=flags.copy()
    overrides=[]
    checks=0
    for s,block in d.groupby('signal'):
        stop=block.index[-1]+1
        hold=p[p.signal==s]
        low=hold[hold.group_id==1];high=hold[hold.group_id==5]
        a=high.beta.mean()-low.beta.mean()
        assert np.isclose(a,block.a.iloc[0])
        for i in block.index:
            if i>=n and i!=block.index[0]:break
            e=dates[i+1]
            ds=dates[i+2:stop+2]
            x,m1,b1,l1=firstpart(low.ticker,e,ds,lut)
            y,m5,b5,l5=firstpart(high.ticker,e,ds,lut)
            prem=np.diff(np.cumprod(1+d.market.values[i:stop])-np.cumprod(1+d.cash.values[i:stop]),prepend=0)*10000
            part=np.column_stack([x,y,y-x,y-x-a*prem])
            if i==block.index[0]:
                assert np.allclose(part,base[i:stop],atol=1e-7,rtol=0)
                flags[i:stop]=b1|b5
                locks[i:stop]=l1|l5
                checks+=1
            if i<n:
                paths[i]=base[i:i+60]
                paths[i,:stop-i]=part
                misses[i]=m1+m5
                overrides.append((b1|b5,l1|l5))
    # Event entries can differ from regular entries. Evaluate flags through 60 days.
    warn=[];locked=[]
    assert len(overrides)==n
    for i,(bad0,ill0) in enumerate(overrides):
        bad=flags[i:i+60].copy();ill=locks[i:i+60].copy()
        bad[:len(bad0)]=bad0
        ill[:len(ill0)]=ill0
        warn.append(bad.any())
        locked.append(ill[-1] or ill[:-1][d.signal.values[i:i+59]!=d.signal.values[i+1:i+60]].any())
    f['missed_initial']=misses;f['review60']=warn;f['locked60']=locked
    f=f.reset_index()
    cum=paths.cumsum(axis=1)
    assert np.allclose(cum[:,:,1]-cum[:,:,0],cum[:,:,2])
    print(tag,n,checks,f.shock_date.iloc[[0,-1]].tolist(),flush=True)
    f.to_csv(D/f'{tag}_signals.csv',index=False)
    sub=f.index[f['rank']>=.9].to_numpy()
    out=pd.DataFrame(cum[sub].reshape(-1,4),columns=['q1','q5','raw','hedged'])
    out['shock_date']=np.repeat(f.shock_date.values[sub],60)
    out['day']=np.tile(np.arange(1,61),len(sub))
    out['exit']=np.array(d.date)[sub[:,None]+np.arange(60)].ravel()
    out.to_csv(D/f'{tag}_paths.csv',index=False)
    np.save(D/f'{tag}.npy',cum,allow_pickle=False)
    return f,cum
if __name__=='__main__':
    lut=prices()
    a,x=build('observed',lut)
    b,y=build('supplemental',lut)
    assert np.allclose(x,y[-len(a):],rtol=0,atol=1e-7)


