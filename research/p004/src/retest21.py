"""Calendar P&L with R020 corrections attached to securities, never to stale portfolio groups."""
from market21 import D,S,R,pd,np,ROOT,RAW,inputs,same
from retest20 import inference,portfolios
def read(f):
    return pd.read_csv(f,dtype={'ticker':str,'final_code':str})
def weights(p):
    a=portfolios(p)
    assert (a.bin==a.group_id).all()
    c=portfolios(p[p.eligible]).set_index(['signal','ticker'])
    a['complete']=c.signed.reindex(pd.MultiIndex.from_frame(a[['signal','ticker']]),fill_value=0.).values
    assert a.groupby('signal').eligible.sum().min()>=100
    return a

def coefficient(a):
    g=a[a.eligible]
    x=g[['delta','beta','size','mom','rev','liq']].to_numpy()
    x=(x-x.mean(0))/x.std(0)
    y=g.revised.to_numpy()*1e4
    b,_,rank,_=np.linalg.lstsq(np.column_stack([np.ones(len(x)),x]),y,rcond=None)
    assert rank==7
    return b[1]

def prepare():
    p=read(D/'panel.csv')
    m=read(D/'market.csv').set_index('date')
    z=inputs()
    quotes=z.pivot(index='day',columns='ticker',values='gross_return')
    tradable=z.pivot(index='day',columns='ticker',values='can_trade')
    ledger=read(S/'R020/ledger.csv')
    keys=['signal','ticker']
    p=p.merge(ledger[keys+['revised','late']],on=keys,how='left',validate='1:1')
    assert (p.revised.notna()==(p.locked|p.flagged)).all()
    assert (p.final_code!=p.ticker).sum()==2
    switches={(r.ticker,r.successor):r.day for r in z[z.state=='stock_exit'].itertuples()}
    p['revised']=p.revised.fillna(p.ret)
    p['late']=p.late.fillna(0)
    p['wealth']=1+p.revised
    rates=pd.read_csv(RAW/'R009/bok.csv').set_index('date').pct
    assert rates.index.is_monotonic_increasing
    inc=read(S/'R020/increments.csv')
    within=inc[inc.type=='within'].pivot(index='day',columns='ticker',values='correction')
    late=inc[inc.type=='late']
    return p,m,quotes,tradable,within,late,rates,switches

def path(bundle,mode):
    p,m,quotes,tradable,within,late,rates,switches=bundle
    panel=p.copy()
    if mode=='supplemental':
        for col in ['beta','downside','upside','group_id']:
            panel[col]=panel[col+'_old']
        panel['delta']=panel.downside-panel.beta
    a=weights(panel)
    rows=[]
    for sig,g in a.groupby('signal'):
        entry,end=g.entry.iloc[0],g.exit.iloc[0]
        assert entry==m.index[m.index.get_loc(sig)+1]
        dates=m.loc[entry:end].index
        assert len(dates)>=15 and g.ticker.is_unique
        prev=dates[:-1];dates=dates[1:]
        buy=tradable.loc[entry,g.ticker].values.astype(bool)
        assert (buy==g.bought.values).all()
        rr=quotes.loc[dates,g.ticker].to_numpy(copy=True)
        for j in np.flatnonzero(g.ticker.to_numpy()!=g.final_code.to_numpy()):
            r=g.iloc[j]
            switch=switches[r.ticker,r.final_code]
            assert entry<switch<=end
            rr[dates>switch,j]=quotes.loc[dates[dates>switch],r.final_code].values
        rr[:,~buy]=0.
        assert np.isfinite(rr).all()
        value=np.cumprod(1+rr,axis=0)
        same(value[-1]-1,g.ret)
        changes=np.diff(value,axis=0,prepend=np.ones((1,len(g))))
        changes+=within.reindex(index=dates,columns=g.ticker).fillna(0).values
        same(changes.sum(axis=0),g.revised)
        mr=m.loc[dates,mode].values
        ir=rates.index.searchsorted(prev,side='left')-1
        assert ir.min()>=0
        cash=rates.values[ir]/100*np.diff(pd.to_datetime(m.loc[entry:end].index).values).astype('timedelta64[D]').astype(int)/365
        prem=1e4*np.diff(np.cumprod(np.r_[1,1+mr])-np.cumprod(np.r_[1,1+cash]))
        h=g.groupby('group_id').beta.mean()
        lag=h.loc[5]-h.loc[1]
        q1,q5=[changes[:,g.group_id.values==k].mean(1)*1e4 for k in (1,5)]
        rows.append(pd.DataFrame(dict(date=dates,signal=sig,entry=entry,market=mr,cash=cash,market_pnl=prem,
            hedge_beta=lag,hedge=lag*prem,long_hedge=h.loc[5]*prem,q1=q1,q5=q5,
            marked=q5-q1,complete_marked=1e4*(changes@g.complete.values),
            threshold=g.market_mean.iloc[0] if mode=='market' else m.loc[:sig,mode].tail(252).mean())))
    d=pd.concat(rows).set_index('date')
    assert d.index.is_unique and d.index.equals(m.loc[a.entry.min():a.exit.max()].index[1:])
    f=late.merge(a[['signal','ticker','entry','signed','complete','group_id','weight']],on=['signal','ticker'],validate='1:1')
    f['bp']=1e4*f.correction*f.signed
    f['complete_bp']=1e4*f.correction*f.complete
    f['q5_bp']=1e4*f.correction*f.weight*(f.group_id==5)
    f['q1_bp']=1e4*f.correction*f.weight*(f.group_id==1)
    a.to_csv(D/f'{mode}_positions.csv',index=False)
    f.to_csv(D/f'{mode}_residuals.csv',index=False)
    return a,d,f

def summarize(label,data,lo,hi,klist):
    a,base,f=data
    a=a[a.entry.between(lo,hi)].copy()
    d=base[base.entry.between(lo,hi)].copy()
    f=f[f.entry.between(lo,hi)]
    assert list(a.signal.unique())==list(d.signal.unique())
    for orig,col in [('bp','late_bp'),('complete_bp','late_complete'),('q5_bp','late_q5'),('q1_bp','late_q1')]:
        d[col]=f.groupby('day')[orig].sum().reindex(d.index,fill_value=0.)
    d['raw']=d.marked+d.late_bp
    d['hedged']=d.raw-d.hedge
    d['q5_raw']=d.q5+d.late_q5
    d['q5_hedged']=d.q5_raw-d.long_hedge
    d['spread']=d.complete_marked+d.late_complete
    d['crash']=d.index.isin(d.market.nsmallest(len(d)//20).index)
    m=d.groupby('signal')[['spread','raw','hedged','marked','late_bp','hedge','q5_raw','q5_hedged']].sum()
    m.insert(1,'delta',[coefficient(g) for _,g in a.groupby('signal')])
    m['cohort_raw']=1e4*((a.revised+a.late)*a.signed).groupby(a.signal).sum()
    m['cohort_hedged']=m.cohort_raw-m.hedge
    same(m.raw.sum()+f[~f.day.isin(d.index)].bp.sum(),m.cohort_raw.sum(),1e-7)
    same(m.marked,1e4*(a.revised*a.signed).groupby(a.signal).sum(),1e-7)
    loss=1e4*(a.signed*a.wealth*((a.ticker=='001570')&a.locked)).sum()
    for series in ['raw','hedged']:
        m[series+'_zero']=m[series]
        m.loc[m.index[-1],series+'_zero']-=loss
    results=[];summ=[]
    for k in klist:
        tests,s=inference(label,m,d,k)
        results.append(tests);summ.append(s)
    yr=d.groupby('signal').entry.first().str[:4]
    m.assign(entry=d.groupby('signal').entry.first()).to_csv(D/f'{label}_monthly.csv')
    d.to_csv(D/f'{label}_daily.csv')
    if label in ('expanded','historical'):
        prefix='' if label=='expanded' else 'historical_'
        m.groupby(yr).mean().to_csv(R/f'{prefix}years.csv',index_label='year')
        pd.DataFrame({v:m[yr!=v].mean() for v in sorted(yr.unique())}).T.to_csv(R/f'{prefix}omit.csv',index_label='omitted')
    out=[]
    for frac in [.01,.05,.1]:
        tail=d.index.isin(d.market.nsmallest(int(len(d)*frac)).index)
        for col in ['raw','hedged','q5_raw','q5_hedged']:
            x=d[col];u=x[~tail];v=x[tail]
            out.append([label,frac,col,len(m),len(x),len(v),x.sum()/len(m),u.mean(),100*(u>0).mean(),v.mean(),
                -v.mean()-u[u>0].mean(),100*v.clip(upper=0).sum()/x.clip(upper=0).sum(),u.sum()/len(m),v.sum()/len(m),
                x.cov(d.market)/(1e4*d.market.var())])
    # Holding-period downside beta from daily Q portfolios, before delayed settlements.
    subset=d.market<d.threshold
    beta=[]
    for col in ['q1','q5']:
        daily=(d[col]/1e4)/(1+(d[col].groupby(d.signal).cumsum()-d[col])/1e4)
        beta.append(daily[subset].cov(d.market[subset])/d.market[subset].var())
    exp=[label,len(a),a.eligible.sum(),a.ticker.nunique(),subset.sum(),*beta,beta[1]-beta[0]]
    return results,summ,out,exp

def main():
    env=prepare()
    measured=path(env,'market')
    proxy=path(env,'supplemental')
    cases=[('expanded',measured,'2017-02','2026',[6,3,12]),
           ('historical',measured,'2012-02','2026',[6,3,12]),
           ('bridge',measured,'2018-12','2026',[6]),
           ('backfill',measured,'2012-02','2017-01-31',[6]),
           ('matched_historical',proxy,'2012-02','2026',[6]),
           ('previous',measured,'2021-02','2026',[6]),
           ('added',measured,'2017-02','2021-01-31',[6]),('confirmation',measured,'2020-01','2026',[6]),
           ('matched',proxy,'2017-02','2026',[6]),('matched_added',proxy,'2017-02','2021-01-31',[6])]
    tests=[];summ=[];attr=[];exp=[]
    for label,*args in cases:
        ts,s,x,e=summarize(label,*args)
        print(label,s[0],flush=True)
        tests.extend(ts);summ.extend(s);attr.extend(x);exp.append(e)
    pd.concat(tests).to_csv(R/'tests.csv',index=False)
    pd.DataFrame(summ,columns='sample block months days crash H001 H002 adj1 adj2'.split()).to_csv(R/'holm.csv',index=False)
    pd.DataFrame(attr,columns='sample tail series months days crashes mean_bp normal_bp win_pct crash_bp severity_bp loss_share_pct normal_month crash_month realized_beta'.split()).to_csv(R/'attribution.csv',index=False)
    pd.DataFrame(exp,columns='sample rows eligible tickers below q1_down q5_down gap'.split()).to_csv(R/'exposure.csv',index=False)
if __name__=='__main__':main()
