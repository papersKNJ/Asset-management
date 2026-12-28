from analyze11 import multipliers,ROOT,S,np,pd,duckdb,holm
D=S/'R012'
R=ROOT/'runs/R012'
state=['rv20','r5','r20','r60','depth','corr','ratio','shock','amount','breadth','dispersion']
metrics=state+['raw','hedged','change']
def wide(k,col):
    path=(S/f'R00{k}/daily.parquet').as_posix()
    return duckdb.sql(f"""select d::varchar as day,ticker,{col} as val from '{path}'
        where d between '2009-11-01' and '2025-09-29'""").df().pivot(index='day',columns='ticker',values='val')
def build():
    price=pd.read_csv(S/'R001/ks200_price.csv',index_col=0).close
    dates=price.index
    m=pd.read_csv(S/'R006/market_supplement.csv',index_col=0)
    members=pd.read_csv(S/'R003/month_end.csv',dtype={'ticker':str}).groupby('date').ticker.agg(set)
    swaps=pd.read_csv(S/'R003/events.csv',dtype=str).fillna('').sort_values('effective',kind='stable')
    vol=wide(4,'amt');ret=wide(5,'beta_return')
    for tag in ['observed','supplemental']:
        f=pd.read_csv(S/'R011'/f'{tag}_signals.csv')
        x=np.load(S/'R011'/f'{tag}.npy')
        f=f[(f.side<0)&(f.first90|f.first95|f.first99)].copy()
        rows=[]
        for i,e in f.iterrows():
            t=e.shock_date
            j=dates.get_loc(t)
            assert dates[j+1]==e.entry and dates[j+61]==e.end
            before=dates[j-252:j]
            w=m.loc[before,tag].to_numpy()
            assert len(w)==252 and np.isfinite(w).all()
            level=np.cumprod(1+w)
            u=members[e.formation].copy()
            for a in swaps[(swaps.effective>e.formation)&(swaps.effective<=t)].itertuples():
                u.difference_update(a.removed.split())
                u.update(a.added.split())
            tick=sorted(u)
            amt=vol.reindex(index=dates[j-20:j+1],columns=tick).dropna(axis=1)
            v=amt.sum(axis=1)
            now=ret.loc[t].reindex(tick).dropna()
            old=ret.reindex(index=dates[j-20:j],columns=tick).dropna(axis=1)
            old=old.loc[:,old.std()>0]
            counts=[len(tick),amt.shape[1],len(now),old.shape[1]]
            assert min(counts)>=.8*len(tick),(t,counts)
            cor=old.corr().to_numpy()
            sd=np.std(w[-20:],ddof=1)
            info=[sd*np.sqrt(252),*[np.prod(1+w[-h:])-1 for h in [5,20,60]],1-level[-1]/max(level),
                  cor[np.triu_indices(len(cor),1)].mean(),e.ratio,e.market/sd,v.iloc[-1]/v.iloc[:-1].mean(),
                  (now<0).mean(),now.std()]
            row=dict(calendar_id=i,**e.to_dict())
            row.update(zip(state,info))
            row.update(zip(['members','n_amount','n_today','n_corr'],counts))
            row.update(pre_close=price.iloc[j-1],shock_close=price.iloc[j],entry_close=price.iloc[j+1],
                       close5=price.iloc[j+5],price_day=price.iloc[j]/price.iloc[j-1]-1)
            for h in (3,5,10,20):
                end=j+1+h
                row[f'exit{h}']=dates[end]
                row[f'close_exit{h}']=price.iloc[end]
                row[f'from_shock{h}']=price.iloc[end]/price.iloc[j]-1
                row[f'from_entry{h}']=price.iloc[end]/price.iloc[j+1]-1
                for leg,value in zip(['q1','q5','raw','hedged'],x[i,h-1]):
                    row[leg+str(h)]=value
            rows.append(row)
        a=pd.DataFrame(rows)
        a['group']=np.sign(a.from_shock5).map({1:'reversal',-1:'continuation',0:'flat'})
        a['recovered']=a.close_exit5>=a.pre_close
        a['next_raw']=a.raw20-a.raw5
        a['next_hedged']=a.hedged20-a.hedged5
        assert a.notna().all().all()
        print(tag,len(a),a[state].shape,a[['members','n_amount','n_today','n_corr']].min().to_dict())
        a.to_csv(D/(tag+'.csv'),index=False)
def split(g,rule):
    h=int(rule[1:]) if rule.startswith('h') else 5
    r=g[f'from_shock{h}'].copy()
    if rule=='entry':r=g.from_entry5
    if rule=='t5':r=g.close5/g.shock_close-1
    if rule=='band':r=r.where(r.abs()>.01,0)
    if rule=='separate':
        last=-5
        for i in g.index:
            if i-last<5:r.loc[i]=0
            else:last=i
    z=g.assign(**{leg:g[f'{leg}{h}'] for leg in ['q1','q5','raw','hedged']})
    z['change']=z.hedged-z.raw
    return z[r>0],z[r<0]
def samples(name):
    tag='observed' if name=='primary' else 'supplemental'
    f=pd.read_csv(S/'R011'/f'{tag}_signals.csv')
    g=pd.read_csv(D/(tag+'.csv'),index_col='calendar_id')
    if name=='development':f=f[f.end<='2020-01-02']
    if name=='confirmation':f=f[f.entry>='2020-01-02']
    return f,g[g.index.isin(f.index)]
def boot(n,first,pair,k):
    draws=[];means=[]
    for g in pair:
        v=g[metrics].to_numpy()
        weights=multipliers(n,g.index.to_numpy()-first,k)
        size=weights.sum(axis=1)
        draws.append((weights.astype(float)@v)/np.where(size>0,size,np.nan)[:,None])
        means.append(v.mean(0))
    delta=means[0]-means[1]
    b=draws[0]-draws[1]
    b=b[np.isfinite(b).all(1)]
    lo,hi=np.quantile(b,[.025,.975],axis=0)
    ok=min(map(len,pair))>=5 and len(b)>=9500
    p=(1+(abs(b-delta)>=abs(delta)).sum(0))/(1+len(b)) if ok else np.full(len(metrics),np.nan)
    adj=holm(p) if ok else p
    return pd.DataFrame(dict(metric=metrics,rev=means[0],cont=means[1],diff=delta,low=lo,high=hi,p=p,holm=adj,valid=len(b),eligible=ok))
def run():
    tests=[];out=[];omit=[]
    for name in ['primary','extension','development','confirmation']:
        f,g=samples(name)
        for level in [90,95,99]:
            s=g[g['first'+str(level)]]
            for rule in (['h5','entry','t5','band','separate','h3','h10','h20'] if level==90 else ['h5']):
                pair=split(s,rule)
                for lab,u in zip(['reversal','continuation'],pair):
                    row=dict(sample=name,level=level,rule=rule,group=lab,n=len(u),excluded=len(s)-sum(map(len,pair)))
                    if len(u):
                        row.update(u[state].mean().to_dict())
                        h=int(rule[1:]) if rule.startswith('h') else 5
                        row.update(market_bp=10000*u[f'from_entry{h}'].mean(),full=int((u[f'close_exit{h}']>=u.pre_close).sum()),
                                   entry_up=int((u.entry_close>u.shock_close).sum()),beta_gap=u.beta_gap.mean(),
                                   q1=u.q1.mean(),q5=u.q5.mean(),change=u.change.mean())
                        for leg in ['raw','hedged']:
                            row[leg]=u[leg].mean()
                            row[leg+'_median']=u[leg].median()
                            row[leg+'_win']=(u[leg]>0).mean()
                            if h==5:row['next_'+leg]=u['next_'+leg].mean()
                    out.append(row)
                if level==90 and rule=='h5':
                    for k in [63,126]:
                        tests.append(boot(len(f),f.index[0],pair,k).assign(sample=name,block=k))
                    for i in s.index:
                        a,b=split(s.drop(i),rule)
                        omit.append([name,s.loc[i,'shock_date'],*(a[metrics].mean()-b[metrics].mean())])
    pd.concat(tests).to_csv(R/'tests.csv',index=False)
    pd.DataFrame(out).to_csv(R/'summary.csv',index=False)
    pd.DataFrame(omit,columns=['sample','omitted']+metrics).to_csv(R/'omit.csv',index=False)
if __name__=='__main__':
    build()
    run()

