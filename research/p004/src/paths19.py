"""R019 holding paths independently of membership after formation."""
import ml14,duckdb
from sort18 import panel,S,ROOT,pd,np,tags,targets
R=ROOT/'runs/R019';D=S/'R019'
horizons=[1,3,6,12]

def prepare():
    z=panel().sort_values(['signal','ticker'])
    m=pd.read_csv(S/'R018/members.csv',dtype={'ticker':str})
    for case in ['full','base']:
        a=m[m.universe==case][['signal','ticker','M','D']]
        z=z.merge(a.rename(columns={'M':case+'M','D':case+'D'}),on=['signal','ticker'],how='left',validate='1:1')
    assert z.fullM.notna().all()
    # Only extreme momentum groups of either investable universe can have nonzero trades.
    # Industry hedges also need the rest of the common universe.
    z=z[z.fullM.isin([1,5])|z.baseM.notna()].reset_index(drop=True)
    z['month']=pd.factorize(z.signal)[0]
    z['cap']=np.exp(z['size'])
    return z
def build():
    z=prepare()
    d=pd.read_csv(S/'R009/supplemental.csv')
    dates=[d.prev.iloc[0]]+d.date.tolist()
    ix={dt:j for j,dt in enumerate(dates)}
    calendar=z[['signal','entry','exit','observed','month']].drop_duplicates().reset_index(drop=True)
    assert calendar.exit.tolist()[:-1]==calendar.entry.tolist()[1:]
    assert len(calendar)==191
    endpts=[ix[dt] for dt in calendar.entry]+[ix[calendar.exit.iloc[-1]]]
    assert endpts[0]==0 and endpts[-1]==len(d)
    cal=d.groupby('signal')[['market','cash']].agg(lambda a:(1+a).prod())
    calendar=calendar.join(cal,on='signal')
    assert np.allclose(calendar.market-calendar.cash,z.groupby('month').supplemental_premium.first())
    obs=pd.read_csv(S/'R009/observed.csv')
    np.testing.assert_allclose(d.iloc[-len(obs):][['market','cash']],obs[['market','cash']],atol=1e-12,rtol=0)
    src=(S/'R005/daily.parquet').as_posix()
    table=duckdb.sql(f"""select ticker,d::varchar as dt,can_trade,gross_return,holding_return is null as flagged,state,successor
           from '{src}' where d between '{dates[0]}' and '{dates[-1]}' order by ticker,d""").df()
    codes=sorted(set(table.ticker)|set(table.successor.dropna()))
    ids={s:j for j,s in enumerate(codes)}
    allcodes=set(table.ticker)
    # one-month links by ticker and holding interval; chain successor transitions.
    groups={t:g.set_index('dt') for t,g in table.groupby('ticker')}
    lookup={}
    for t,g in groups.items():
        lookup[t]={ix[dt]:(r,flag,state,succ,c) for dt,_,c,r,flag,state,succ in g.itertuples(name=None)}
    unknown=[];events=[];memo={}
    def step(t,j):
        if (t,j) in memo:return memo[t,j]
        nav=1.;flag=False;locked=False;code=t;action='';loss=0.
        for k in range(endpts[j]+1,endpts[j+1]+1):
            rec=lookup[code].get(k)
            if rec is None:raise ValueError((code,dates[k],t,j))
            r,bad,state,successor,can=rec
            flag|=bad
            if state=='unpriced_exit':
                action=state;loss=nav;nav=0.;code='';break
            if not np.isfinite(r):raise ValueError((code,dates[k],state))
            nav*=1+r
            if state=='cash_exit':action=state;code='';break
            if state=='stock_exit':
                action=state
                if successor not in allcodes:action='outside';code='';break
                code=successor
        if code:locked=not lookup[code][endpts[j+1]][4]
        memo[t,j]=nav,code,flag,locked,action,loss
        return memo[t,j]
    n=len(z)
    value=np.ones((n,13));code=np.full((n,13),-1,dtype=np.int16)
    flags=np.zeros((n,12),bool);locks=flags.copy()
    recovery=np.zeros((n,13))
    for i,t,j,buy in zip(z.index,z.ticker,z.month,z.bought):
        if not buy:continue
        assert lookup[t][endpts[j]][4]
        code[i,0]=ids[t];a=t
        for h in range(min(12,len(calendar)-j)):
            nav,b,bad,ill,action,lost=step(a,j+h)
            flags[i,h]=bad;locks[i,h]=ill
            value[i,h+1]=value[i,h]*nav
            code[i,h+1]=ids.get(b,-1)
            if action:
                events.append([z.signal.iat[i],t,h+1,calendar.exit.iat[j+h],a,b,action,value[i,h],value[i,h+1],lost*value[i,h]])
            if not b:
                value[i,h+1:]=value[i,h+1];recovery[i,h+1:]=lost*value[i,h]
                break
            a=b
    np.testing.assert_allclose(value[:,1]-1,z.ret,rtol=0,atol=1e-10)
    z[['signal','entry','exit','observed','month','ticker','bought','cap','beta','downside','mom','industry','fullM','fullD','baseM','baseD']].to_csv(D/'universe.csv',index=False)
    calendar.to_csv(D/'calendar.csv',index=False)
    pd.DataFrame(dict(ticker=codes)).to_csv(D/'codes.csv',index=False)
    e=pd.DataFrame(events,columns='signal origin age date ticker successor event previous value recovery'.split())
    e.to_csv(R/'events.csv',index=False)
    print('rows',n,'one-month OK',e.event.value_counts().to_dict(),flush=True)
    np.savez(D/'paths.npz',value=value,code=code,flags=flags,locks=locks,recovery=recovery)
if __name__=='__main__':build()

