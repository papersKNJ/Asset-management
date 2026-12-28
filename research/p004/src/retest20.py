"""R020 calendar attribution and identical H001/H002 inference."""
from settle20 import S,R,D,ROOT,pd,np
from pathlib import Path
def read(t):
    return pd.read_csv(D/(t+'.csv'),dtype={'ticker':str})
def portfolios(panel):
    a=panel.sort_values(['signal','downside','ticker']).copy()
    a['rank']=a.groupby('signal').cumcount()
    a['bin']=1+5*a['rank']//a.groupby('signal').ticker.transform('size')
    a['signed']=a.bin.map({1:-1.,5:1.}).fillna(0.)/a.groupby(['signal','bin']).ticker.transform('size')
    return a

def inference(label,m,d,k=6,reps=10000):
    # Month blocks replicate complete daily paths. The repeated 5% boundary may split copies.
    n=len(m)
    ix=pd.factorize(d.signal)[0]
    assert list(d.signal.unique())==list(m.index)
    order=np.argsort(d.market.values,kind='stable')
    group=ix[order]
    y=d[['raw','hedged']].values[order].T.copy()
    labels=list(m.columns)
    metrics=['normal_bp','hit_excess_pp','crash_loss_bp','severity_bp','concentration_pp']
    cols=labels+[f'{s}_{metric}' for s in ['raw','hedged'] for metric in metrics]
    def evaluate(draw):
        copies=np.bincount(draw,minlength=n)[group]
        a=np.repeat(y,copies,axis=1)
        cut=a.shape[1]//20
        out=[]
        for x in a:
            c,u=x[:cut],x[cut:]
            loss=np.maximum(0,-x)
            out.extend([u.mean(),100*((u>0).mean()-.5),-c.mean(),-c.mean()-u[u>0].mean(),
                        100*(loss[:cut].sum()/loss.sum()-cut/len(x))])
        return out
    starts=np.random.default_rng(4001).integers(n,size=(reps,(n+k-1)//k))
    draw=((starts[:,:,None]+np.arange(k))%n).reshape(reps,-1)[:,:n]
    point=np.r_[m.mean().values,evaluate(np.arange(n))]
    sim=np.column_stack([m.values[draw].mean(1),np.array([evaluate(block) for block in draw])])
    assert np.isfinite(sim).all()
    p=(1+(sim-point>=point).sum(axis=0))/(reps+1)
    lo,hi=np.quantile(sim,[.025,.975],axis=0)
    t=pd.DataFrame(dict(sample=label,block=k,months=n,days=len(y[0]),metric=cols,estimate=point,low=lo,high=hi,p=p))
    a,b=max(p[:2]),max(p[-10:])
    adj=min(1.,2*min(a,b))
    return t,[label,k,n,len(d),len(d)//20,a,b,max(a,adj),max(b,adj)]

def evaluate(label,panel,daily):
    leg=read('ledger').rename(columns={'old':'baseline'})
    key=['signal','ticker']
    panel=panel.merge(leg[key+['revised','late']],on=key,how='left',validate='1:1')
    panel['revised']=panel.revised.fillna(panel.ret)
    panel['final']=panel.revised+panel.late.fillna(0)
    p=portfolios(panel)
    assert (p.bin==p.group_id).all()
    c=portfolios(panel[panel.eligible])
    assert c.groupby('signal').size().min()>=100
    x=read('increments').merge(p[key+['signed','bin','weight']],on=key,validate='m:1')
    x=x.merge(c[key+['signed']].rename(columns={'signed':'complete'}),how='left',on=key,validate='m:1')
    x['bp']=1e4*x.signed*x.correction
    x['complete_bp']=1e4*x.complete.fillna(0)*x.correction
    x['stress_bp']=1e4*x.signed*x.stress
    x['q5_bp']=1e4*x.weight*x.correction*(x.bin==5)
    d=daily[daily.signal.isin(p.signal)].copy().set_index('date')
    assert d.index.is_unique and d.index.is_monotonic_increasing
    assert x[~x.day.isin(d.index)].day.gt(d.index.max()).all()
    assert (x[x.type=='late'].merge(p[key+['exit']],on=key).eval('day > exit')).all()
    d=d.rename(columns={'raw':'before_raw','hedged':'before_hedged'})
    for col in ['bp','complete_bp','stress_bp','q5_bp']:
        d[col]=x.groupby('day')[col].sum().reindex(d.index,fill_value=0)
    d['late_bp']=x[x.type=='late'].groupby('day').bp.sum().reindex(d.index,fill_value=0)
    d['raw']=d.before_raw+d.bp
    d['hedged']=d.before_hedged+d.bp
    d['q5_raw']=d.long+d.q5_bp
    d['q5_hedged']=d.long_hedged+d.q5_bp
    d['crash']=False
    d.loc[d.market.nsmallest(len(d)//20).index,'crash']=True
    d['sample']=label
    # R008 historical predictors and groups fixed. FMB is marked at exit, no post-exit lookahead.
    rows=[]
    for sig,g in c.groupby('signal'):
        X=g[['delta','beta','size','mom','rev','liq']].values
        X=(X-X.mean(axis=0))/X.std(axis=0)
        X=np.column_stack([np.ones(len(g)),X])
        Y=g[['ret','revised','final']].values*1e4
        b,_,rank,_=np.linalg.lstsq(X,Y,rcond=None)
        assert rank==X.shape[1]
        rows.append([sig,*b[1],*(g.signed.values@Y)])
    coef=pd.DataFrame(rows,columns='signal original_coef delta final_coef original_spread marked_spread final_spread'.split()).set_index('signal')
    sums=d.groupby('signal')[['before_raw','before_hedged','raw','hedged','late_bp','stress_bp','complete_bp','q5_raw','q5_hedged']].sum()
    m=coef.join(sums)
    m['spread']=m.original_spread+m.complete_bp
    m['correction']=m.raw-m.before_raw
    m['within_bp']=m.correction-m.late_bp
    m['excess_hedge']=m.hedged-m.raw
    m['stress_raw']=m.before_raw+m.stress_bp
    m['stress_hedged']=m.before_hedged+m.stress_bp
    m['cohort_raw']=1e4*(p.signed*p.final).groupby(p.signal).sum()
    m['cohort_hedged']=m.cohort_raw+m.before_hedged-m.before_raw
    for recovery in [0,.5,1.]:
        item=p[(p.ticker=='001570') & p.locked]
        adjust=1e4*(item.signed*(1+item.revised)*(recovery-1)).sum()
        m[f'hedged_mark_{int(recovery*100)}']=m.hedged
        m.iloc[-1,m.columns.get_loc(f'hedged_mark_{int(recovery*100)}')]+=adjust
        m[f'mark_{int(recovery*100)}']=m.raw
        m.iloc[-1,m.columns.get_loc(f'mark_{int(recovery*100)}')]+=adjust
    np.testing.assert_allclose(m.before_raw,1e4*(p.signed*p.ret).groupby(p.signal).sum(),atol=1e-7)
    np.testing.assert_allclose(m.raw-m.late_bp,1e4*(p.signed*p.revised).groupby(p.signal).sum(),atol=1e-7)
    np.testing.assert_allclose(m.cohort_raw.sum()-m.raw.sum(),x[~x.day.isin(d.index)].bp.sum(),atol=1e-7)
    np.testing.assert_allclose(m.final_spread.sum()-m.spread.sum(),x[~x.day.isin(d.index)].complete_bp.sum(),atol=1e-7)
    ref=pd.read_csv(ROOT/'runs/R008/results.csv').query('sample==@label and model=="design"').set_index('term')
    np.testing.assert_allclose(m[['original_spread','original_coef']].mean(),ref.loc[['spread','delta'],'mean_bp'],atol=1e-7)
    m=m[['spread','delta']+[v for v in m if v not in ['spread','delta']]]
    t,h=inference(label,m,d)
    # Diagnostics for the audit's hindsight exclusion, tabulated by original holding month.
    issues=panel[(panel.locked | panel.flagged)&panel.group_id.isin([1,5])].signal.unique()
    group=pd.Series(np.where(m.index.isin(issues),'flagged_month','other_month'),index=m.index)
    selection=m.groupby(group)[['before_raw','before_hedged','raw','hedged','cohort_raw','cohort_hedged']].mean()
    selection['months']=group.value_counts()
    selection.to_csv(R/f'{label}_selection.csv',index_label='selection')
    # Annual and leave-one-year-out views use the entry year of the calendar bucket.
    m[['before_raw','before_hedged','raw','hedged','correction']].assign(year=d.groupby('signal').entry.first().str[:4]).groupby('year').mean().to_csv(R/f'{label}_years.csv')
    yr=d.groupby('signal').entry.first().str[:4]
    pd.DataFrame({name:m.loc[yr!=name,['raw','hedged','correction','spread','delta']].mean()
                  for name in yr.unique()}).T.to_csv(R/f'{label}_omit.csv',index_label='omitted')
    assert np.isfinite(m.values).all()
    m.assign(sample=label).to_csv(D/f'{label}_monthly.csv')
    d.to_csv(D/f'{label}_daily.csv')
    g=x.groupby(key+['bin','type'])[['bp','complete_bp','stress_bp']].sum().reset_index()
    g['sample']=label
    attrib=[]
    for col in ['before_raw','before_hedged','raw','hedged','q5_raw','q5_hedged','stress_raw','stress_hedged']:
        vals=d[col] if col in d else d[col.replace('stress','before')]+d.stress_bp
        u=vals[~d.crash];v=vals[d.crash]
        attrib.append([label,col,len(m),vals.sum()/len(m),u.mean(),100*(u>0).mean(),v.mean(),
                       100*v.clip(upper=0).sum()/vals.clip(upper=0).sum(),u.sum()/len(m),v.sum()/len(m),
                       vals.cov(d.market)/(d.market.var()*1e4)])
    sens=[]
    if label=='primary':
        for k in (3,12):
            st,sh=inference(label,m,d,k)
            sens.append(sh)
    return t,h,g,attrib,sens

def main():
    z=pd.read_csv(S/'R008/panel.csv',dtype={'ticker':str})
    tests=[];summ=[];legs=[];stats=[];sensitivity=[]
    for label,idx,tag in [('primary',z.observed,'observed'),('confirmation',z.entry>='2020-01-01','supplemental'),
                          ('extension',z.entry>='2010','supplemental')]:
        t,h,g,attrib,sens=evaluate(label,z[idx].copy(),pd.read_csv(S/f'R009/{tag}.csv'))
        print(h,flush=True)
        tests.append(t);summ.append(h);legs.append(g);stats.extend(attrib);sensitivity.extend(sens)
    pd.concat(tests).to_csv(R/'tests.csv',index=False)
    pd.concat(legs).to_csv(R/'contributions.csv',index=False)
    pd.DataFrame(summ+sensitivity,columns='sample block months days crash H001 H002 adj1 adj2'.split()).to_csv(R/'holm.csv',index=False)
    pd.DataFrame(stats,columns='sample series months mean_bp normal_bp win_pct crash_bp loss_share_pct normal_month crash_month realized_beta'.split()).to_csv(R/'attribution.csv',index=False)
if __name__=='__main__':main()
