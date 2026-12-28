from event11 import firstpart,prices,ROOT,S,np,pd,duckdb,holm
D=S/'R013'
R=ROOT/'runs/R013'
breadth=['decline','drop3','drop5','ew_vw','amount_down','dispersion','corr_change','qgap']
base=['market','rv20','volshock','mom20','depth']
targets=['market5','raw','hedged','reversal']
def correlation(mat):
    a=mat[:,np.isfinite(mat).all(0)]
    z=a[:,a.std(0)>0]
    z=(z-z.mean(0))/z.std(0)
    n=z.shape[1]
    assert n>=mat.shape[1]*.8
    return ((z.sum(1)**2).mean()-n)/(n*(n-1)),n
def indicators(w,cap,amt,low,high):
    r=w[-1]
    ok=np.isfinite(r)
    a=r[ok]
    c=ok & np.isfinite(cap) & (cap>0)
    v=ok & np.isfinite(amt) & (amt>=0)
    a1=low[np.isfinite(low)]
    a5=high[np.isfinite(high)]
    assert min(c.sum(),v.sum())>=len(r)*.8 and len(a1)>=len(low)*.8 and len(a5)>=len(high)*.8
    assert amt[v].sum()>0
    old,nold=correlation(w[:20]);now,nnow=correlation(w[-20:])
    return [(a<0).mean(),(a<=-.03).mean(),(a<=-.05).mean(),r[c].mean()-np.average(r[c],weights=cap[c]),
        amt[v & (r<0)].sum()/amt[v].sum(),a.std(ddof=1),now-old,(a5<0).mean()-(a1<0).mean(),
        len(r),len(a),c.sum(),v.sum(),nold,nnow,len(a1),len(a5),old,now]
def cross_section(days):
    mem=pd.read_csv(S/'R003/month_end.csv',dtype={'ticker':str}).groupby('date').ticker.agg(set).to_dict()
    start=min(mem)
    swaps=pd.read_csv(S/'R003/events.csv',dtype=str).fillna('').sort_values('effective',kind='stable')
    changes=list(swaps[swaps.effective>start].itertuples())
    u=mem[start].copy()
    p=pd.read_csv(S/'R007/supplemental_positions.csv',dtype={'ticker':str})
    tick=sorted(set(p.ticker)|set.union(*mem.values())|set(' '.join(swaps.added).split()))
    ix={t:i for i,t in enumerate(tick)}
    def get(k,field):
        path=(S/f'R00{k}/daily.parquet').as_posix()
        df=duckdb.sql(f"""select d::varchar as day,ticker,{field} as val from '{path}' where d between '2009-10-01' and '2025-12-31'""").df()
        return df.pivot(index='day',columns='ticker',values='val').reindex(index=days,columns=tick).to_numpy(dtype=float,na_value=np.nan)
    r=get(5,'beta_return');cap=get(4,'cap');amt=get(4,'amt')
    res=[]
    for j in range(days.index(start),len(days)-6):
        date=days[j]
        while changes and changes[0].effective<=date:
            change=changes.pop(0)
            u.difference_update(change.removed.split());u.update(change.added.split())
        if date in mem:
            assert u==mem[date]
            formation=date
            h=p[p.signal==date]
            low=[ix[t] for t in h[h.group_id==1].ticker]
            high=[ix[t] for t in h[h.group_id==5].ticker]
        ids=[ix[t] for t in sorted(u)]
        res.append([date,formation,*indicators(r[j-39:j+1,ids],cap[j-1,ids],amt[j,ids],r[j,low],r[j,high])])
    return pd.DataFrame(res,columns=['signal','formation']+breadth+'members n_return n_cap n_amt n_corr_lag n_corr n1 n5 corr_lag corr'.split())
def portfolios(tag,lut):
    d=pd.read_csv(S/'R009'/f'{tag}.csv')
    p=pd.read_csv(S/'R007'/f'{tag}_positions.csv',dtype={'ticker':str})
    groups={(s,k):g.ticker.tolist() for (s,k),g in p.groupby(['signal','group_id']) if k in [1,5]}
    rows=[]
    mr=d.market.to_numpy();cash=d.cash.to_numpy()
    signals=d.signal.to_numpy();gaps=d.a.to_numpy()
    dates=[signals[0],d.prev.iloc[0]]+d.date.tolist()
    assert (d.prev.values[1:]==d.date.values[:-1]).all()
    for i in range(len(d)-4):
        x=y=hedge=0.
        misses=0;flag=lock=False
        j=i
        while j<i+5:
            k=j+1
            while k<i+5 and signals[k]==signals[j]:k+=1
            vals=[]
            for q in [1,5]:
                part,miss,bad,ill=firstpart(groups[signals[j],q],dates[j+1],dates[j+2:k+2],lut)
                vals.append(part.sum())
                misses+=miss;flag|=bool(bad.any());lock|=bool(ill[-1])
            x+=vals[0];y+=vals[1]
            hedge+=10000*gaps[j]*(np.prod(1+mr[j:k])-np.prod(1+cash[j:k]))
            j=k
        rows.append([dates[i],signals[i],dates[i+1],dates[i+6],10000*(np.prod(1+mr[i:i+5])-1),
            x,y,y-x,y-x-hedge,misses,flag,lock])
    z=pd.DataFrame(rows,columns='signal formation entry exit market5 q1 q5 raw hedged missed review locked'.split())
    prev=np.load(S/'R011'/f'{tag}.npy')
    np.testing.assert_allclose(z.iloc[:len(prev)][['q1','q5','raw','hedged']],prev[:,4],atol=1e-7,rtol=0)
    return z
def build():
    price=pd.read_csv(S/'R001/ks200_price.csv',index_col=0).close.loc[:'2026-01-02']
    days=price.index.tolist()
    state=cross_section(days)
    state.to_csv(D/'breadth.csv',index=False)
    print(state.iloc[:,10:18].min(),flush=True)
    lut=prices()
    m=pd.read_csv(S/'R006/market_supplement.csv',index_col=0)
    for tag in ['observed','supplemental']:
        z=portfolios(tag,lut)
        g=z.merge(state,on=['signal','formation'],validate='1:1')
        assert len(g)==len(z)
        series=m[tag]
        for i,day in enumerate(g.signal):
            j=series.index.get_loc(day)
            w=series.iloc[j-251:j+1].to_numpy()
            assert len(w)==252 and np.isfinite(w).all()
            nav=np.cumprod(1+w)
            g.loc[i,base]=[w[-1],w[-20:].std(ddof=1)*np.sqrt(252),w[-5:].std(ddof=1)/w[-63:].std(ddof=1),np.prod(1+w[-20:])-1,1-nav[-1]/nav.max()]
        g['down']=g.market<0
        g['price_move']=g.exit.map(price)/g.signal.map(price)-1
        g['reversal']=(g.price_move>0).astype(float).where(g.down)
        g['up_entry']=(g.exit.map(price)>g.entry.map(price)).astype(float).where(g.down)
        assert g.drop(columns=['reversal','up_entry']).notna().all().all()
        g.to_csv(D/f'{tag}.csv',index=False)
        print(tag,len(g),g.down.sum(),g.signal.iloc[0],g.signal.iloc[-1],g.exit.iloc[-1])
if __name__=='__main__':build()
