"""Sequential predictions of value traps conditional on deterioration."""
import trap_identification as ti
from core_study import np,pd,root,old,inputs,load,json,hashlib
from scipy.optimize import minimize
from scipy.special import expit
import duckdb
dest=root/'runs/rebound'
def write(df,key):df.to_csv(dest/(key+'.csv'),encoding='utf-8-sig',index=False)
fund=['deep','logBM','size','profit','cfo','leverage','growth','op_change']
features=fund+['r126','rel126','r21','activity']
def history():
    f=root/'data/processed/krx.parquet'
    key=f.relative_to(root).as_posix()
    with open(f,'rb') as fh: digest=hashlib.file_digest(fh,'sha256').hexdigest()
    assert digest==json.loads((root/'runs/versions.json').read_text('utf8'))[key]
    inputs[key]=digest
    daily=duckdb.sql(f"""select d,id, price/(price-diff)-1 as r, pct/100 as rounded, value as amt
        from '{f.as_posix()}' order by d,id""").df()
    assert (daily.r-daily.rounded).abs().max()<.000051 and daily.r.min()>-1
    p=load(old/'tables/panel.csv').query("spec=='strict' and month<='2025-12'")[['month','id','sector','cutoff']]
    days=pd.Index(daily.d.unique())
    dates=days[days.isin(p.cutoff.astype(str))]
    daily=daily[daily.id.isin(p.id.unique())]
    r=np.log1p(daily.pivot(index='d',columns='id',values='r').reindex(days))
    v=daily.pivot(index='d',columns='id',values='amt').reindex(days)
    idx=pd.MultiIndex.from_arrays([p.cutoff.astype(str),p.id])
    def look(x):return x.loc[dates].stack().reindex(idx).to_numpy()
    for n in (21,63,126,252):
        p['r'+str(n)]=np.expm1(look(r.rolling(n).sum()))
    p['activity']=look(np.log1p(v.rolling(21).mean())-np.log1p(v.shift(21).rolling(105).mean()))
    p['rel126']=p.r126-p.groupby(['month','sector']).r126.transform('median')
    p['lookback_start']=p.cutoff.astype(str).map(pd.Series(days,index=days).shift(125))
    assert (p.lookback_start<p.cutoff.astype(str)).all()
    return p
def dataset():
    oldwrite=ti.write
    try:
        ti.write=lambda *args:None
        p=ti.panel()
    finally:ti.write=oldwrite
    p=p.merge(history(),on=['month','id','sector','cutoff'],validate='1:1')
    assert len(p)==7566 and p.F.eq(0).all() and p.trap[p.A.eq(1)].equals(p.B[p.A.eq(1)])
    p['eligible']=np.isfinite(p[features]).all(axis=1)
    p['fall']=p.r126.lt(0)
    p['bounce']=p.stock12.gt(0).astype(float).where(p.stock12.notna())
    p['cond']=p.B.where(p.A.eq(1))
    p['positive']=p.bounce.where(p.A.eq(1)&p.fall)
    p['direct']=p.joint
    p['decline']=p.A
    p['group']=np.select([p.cond.eq(1),p.cond.eq(0)&p.bounce.eq(1),p.cond.eq(0)&p.bounce.eq(0)],['trap','up_beat','nonpositive_beat'],default='outside')
    p['deterioration']=p.profit-p.profit4
    return p.sort_values(['month','id']).reset_index(drop=True)
def fit(train,test,target,cols):
    y=train[target].to_numpy(float)
    x=train[cols].to_numpy(float);z=test[cols].to_numpy(float)
    scale=x.std(axis=0);scale[scale<1e-9]=1.
    X=np.column_stack([np.ones(len(x)),(x-x.mean(axis=0))/scale])
    W=np.column_stack([np.ones(len(z)),(z-x.mean(axis=0))/scale])
    def fun(b):
        eta=X@b
        return np.logaddexp(0,eta).sum()-y@eta+5*b[1:]@b[1:],X.T@(expit(eta)-y)+10*np.r_[0,b[1:]]
    res=minimize(fun,np.zeros(X.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':300})
    assert res.success
    return expit(W@res.x)
def predict(p):
    x=p[p.eligible].copy()
    out=[];audit=[]
    for m,q in x.groupby('month'):
        cut=q.cutoff.iloc[0]
        assert q.cutoff.nunique()==1
        a=x[x.ready<cut]
        t=q.copy()
        for y in ['cond','direct','positive','decline']:
            train=a[a[y].notna()]
            if len(train)<150 or train.month.nunique()<18 or train[y].value_counts().reindex([0,1],fill_value=0).min()<15:continue
            assert train.month.max()<m and train.ready.max()<cut
            audit.append([m,cut,y,len(train),train.month.nunique(),train[y].sum(),train.month.max(),train.ready.max()])
            t[y+'_base']=train[y].mean()
            for tag,cols in [('fund',fund),('price',features)]:t[y+'_'+tag]=fit(train,q,y,cols)
        out.append(t)
    x=pd.concat(out).sort_index()
    for k in ['base','fund','price']:x['combined_'+k]=x['decline_'+k]*x['cond_'+k]
    write(pd.DataFrame(audit,columns='month cutoff outcome n months ones through latest'.split()),'training')
    outcols=['month','id','name','kind','end','available','cutoff','lookback_start','sector','value_group','fall','eligible','r63','r252',*features,'stock12','peer12','profit4','date_target','ready','A','B','trap','group','deterioration','bounce','cond','direct','positive','decline']
    scores=[j+'_'+k for j in ['cond','direct','positive','decline','combined'] for k in ['base','fund','price']]
    z=p[outcols].join(x[scores])
    write(z,'predictions')
    return z
def block(m):
    s=m.dropna().sort_index()
    if s.empty:return [0,np.nan,np.nan,np.nan,0]
    v=s.reindex(pd.period_range(s.index.min(),s.index.max(),freq='M').astype(str)).to_numpy()
    if len(v)<24 or len(s)<8:return [len(s),s.mean(),np.nan,np.nan,0]
    rng=np.random.default_rng(271011)
    take=(rng.integers(0,len(v)-11,(5000,(len(v)+11)//12,1))+np.arange(12)).reshape(5000,-1)[:,:len(v)]
    q=v[take];n=np.isfinite(q).sum(axis=1)
    b=np.nansum(q,axis=1)[n>0]/n[n>0]
    return [len(s),s.mean(),*np.quantile(b,[.025,.975]),len(b)]
def auc(v,label,score):
    n=v[label].sum()
    if not (0<n<len(v)):return np.nan
    return (v[score].rank()[v[label]==1].sum()-n*(n+1)/2)/(n*(len(v)-n))
def rank_pairs(v,y,match):
    keys=['month','sector'] if match else ['month']
    w=v[v[y].eq(1)].merge(v[v[y].eq(0)],on=keys,suffixes=('_1','_0'))
    assert not w.id_1.eq(w.id_0).any()
    return w,keys
def rank_metrics(w,keys,score):
    d=w[score+'_1']-w[score+'_0']
    correct=d.gt(0).astype(float)+.5*d.eq(0)
    s=correct.groupby([w[k] for k in keys]).mean().groupby(level=0).mean()
    return [len(w),*block(s)]

def analyze(p):
    d=p[(p.value_group=='D')&p.eligible].copy()
    q=d[d.cond_price.notna()].copy()
    cases=q[q.cond.notna()].copy()
    pure=cases[cases.fall&cases.group.ne('nonpositive_beat')].copy()
    write(pure,'primary')
    print('conditional start',q.month.min(),'sample',len(cases),'primary',len(pure))
    rows=[];ranks=[];diagnostics=[]
    prob=[('underperform',cases,'cond',['cond']),('after_fall',cases[cases.fall],'cond',['cond']),
          ('positive',d.dropna(subset=['positive','positive_price']),'positive',['positive']),
          ('all_candidates',q.dropna(subset=['direct','direct_price','combined_price']),'direct',['direct','combined']),
          ('all_fallen',q[q.fall].dropna(subset=['direct','direct_price','combined_price']),'direct',['direct','combined'])]
    for label,v,y,groups in prob:
        for group in groups:
            for mod in ['base','fund','price']:
                f=group+'_'+mod
                loss=(v[f]-v[y])**2
                base=(v[groups[0]+'_base']-v[y])**2
                orig=(v[group+'_fund']-v[y])**2
                m=loss.groupby(v.month).mean()
                rows.append([label,f,v.month.min(),v.month.max(),len(v),v.id.nunique(),v[y].sum(),v[y].mean(),v[f].mean(),auc(v,y,f),m.mean(),*block((loss-base).groupby(v.month).mean()),*block((loss-orig).groupby(v.month).mean())[1:4]])
    scopes=[('primary',pure),('trap_losses',pure[(pure.cond==0)|(pure.stock12<0)]),
            ('all_A',cases),('fall_all_A',cases[cases.fall]),
            ('first_filing',q[q.fall].drop_duplicates(['id','kind']).query("cond==cond and group!='nonpositive_beat'")),
            ('fall63',cases[(cases.r63<0)&(cases.group!='nonpositive_beat')]),
            ('fall252',cases[(cases.r252<0)&(cases.group!='nonpositive_beat')]),
            ('fall10pct',pure[pure.r126<=-.10])]
    scopes.extend(('omit_'+yr,pure[pure.month.str[:4]!=yr]) for yr in sorted(pure.month.str[:4].unique()))
    for label,v in scopes:
        for matched in [False,True]:
            w,keys=rank_pairs(v,'cond',matched)
            if label=='primary' and matched:write(w,'sector_pairs')
            for similar in ([False,True] if matched and label in ['primary','all_A'] else [False]):
                u=w[(w.deterioration_1-w.deterioration_0).abs()<=.01] if similar else w
                for f in ['cond_base','cond_fund','cond_price','direct_price','combined_price']:
                    if v[f].isna().any():continue
                    ranks.append([label,matched,similar,f,len(v),v.id.nunique(),v.cond.sum(),auc(v,'cond',f),*rank_metrics(u,keys,f)])
                if matched and label in ['primary','all_A']:
                    for f in ['r126','r21','rel126','activity','logBM','size','profit','cfo','leverage','growth','op_change','deterioration','stock12','peer12']:
                        hi=u[f+'_1'];lo=u[f+'_0']
                        diff=(hi-lo).groupby([u[k] for k in keys]).mean().groupby(level=0).mean()
                        diagnostics.append([label,similar,f,len(u),*block(diff)])
    write(pd.DataFrame(rows,columns='scope model first last n firms events observed forecast pooled_auc monthly_brier months delta_base lo_base hi_base draws delta_fund lo_fund hi_fund'.split()),'scores')
    write(pd.DataFrame(ranks,columns='scope sector_matched similar model n firms traps pooled_auc pairs months concordance lo hi draws'.split()),'ranking')
    write(pd.DataFrame(diagnostics,columns='scope similar feature pairs months trap_minus_recovery lo hi draws'.split()),'differences')
    counts=[]
    for key,u in [('full',p[p.value_group=='D']),('forecast',q),('prior_fall',q[q.fall])]:
        for lab,v in [('all',u),*u.groupby(u.month.str[:4])]:
            a=v[v.A.eq(1)]
            b=a.dropna(subset=['B'])
            counts.append([key,lab,len(v),v.A.count(),len(a),a.stock12.count(),len(b),b.id.nunique(),(b.B==1).sum(),((b.B==0)&(b.stock12>0)).sum(),((b.B==0)&(b.stock12<=0)).sum(),((b.B==1)&(b.stock12>0)).sum()])
    write(pd.DataFrame(counts,columns='scope period candidates A_observed A_true return_known B_known firms traps up_beat nonpositive_beat up_traps'.split()),'coverage')
def absolute(p):
    """Secondary endpoint only. No industry-relative label is assigned to missing peers."""
    d=p[p.deep.eq(1)&p.fall&p.positive_price.notna()].copy()
    # Positive outcome models and the simple depth of the past decline point toward a rebound.
    d['recovery']=(d.B.eq(0)&d.bounce.eq(1)).astype(float).where(d.B.notna())
    d['depth']=-d.r126
    d['recent_depth']=-d.r21
    d['deleveraged']=-d.leverage
    d['rev_sector']=-d.rel126
    d['bm']=np.exp(d.logBM)
    scores=['positive_fund','positive_price','depth','recent_depth','rev_sector','cfo','deleveraged','bm','profit','op_change','growth','activity']
    rec=[];disp=[]
    for label,a in [('conditional',d),('first_report',d.drop_duplicates(['id','kind'])),('all_fallen',d),
                    ('without_2021',d[d.month.str[:4]!='2021']),('without_2024',d[d.month.str[:4]!='2024'])]:
        y='bounce' if label=='all_fallen' else 'positive'
        a=a.dropna(subset=[y])
        w,keys=rank_pairs(a,y,True)
        for gap in ([None] if label=='all_fallen' else [None,.01]):
            pairs=w if gap is None else w[(w.deterioration_1-w.deterioration_0).abs()<=gap]
            if label=='conditional' and gap is not None:write(pairs,'absolute_pairs')
            for col in scores:
                rec.append([label,gap is not None,col,len(a),a.id.nunique(),a[y].sum(),*rank_metrics(pairs,keys,col)])
            if label=='conditional':
                for col in ['r126','r21','rel126','cfo','leverage','bm','profit','op_change','growth','activity','deterioration','stock12']:
                    m=(pairs[col+'_1']-pairs[col+'_0']).groupby([pairs[k] for k in keys]).mean().groupby(level=0).mean()
                    disp.append([gap is not None,col,len(pairs),*block(m)])
    write(pd.DataFrame(rec,columns='sample similar signal n firms gains pairs months concordance lo hi draws'.split()),'absolute_ranking')
    write(pd.DataFrame(disp,columns='similar signal pairs months positive_minus_nonpositive lo hi draws'.split()),'absolute_gaps')
    # Initial selection from all eligible fallen names. No filtering on future earnings or returns.
    groups=['month','sector']
    checks=[]
    for col in ['positive_fund','positive_price','depth','combined_price','direct_price']:
        v=d.dropna(subset=[col]).sort_values([col,'id'])
        high=v.drop_duplicates(groups,keep='last')
        low=v.drop_duplicates(groups,keep='first')
        w=high.merge(low,on=groups,suffixes=('_hi','_lo'))
        w=w[w[col+'_hi']>w[col+'_lo']]
        for outcome in ['stock12','bounce','direct','decline','recovery']:
            both=w.dropna(subset=[outcome+'_hi',outcome+'_lo'])
            means=both.groupby('month')[[outcome+'_hi',outcome+'_lo']].mean()
            checks.append([col,outcome,len(w),len(both),*means.mean().tolist(),*block(means.iloc[:,0]-means.iloc[:,1])])
    write(pd.DataFrame(checks,columns='score outcome selected observed high low months diff lo hi draws'.split()),'initial_selection')
    summary=[]
    for name,g in [('relative',p[(p.deep==1)&p.fall&p.cond_price.notna()&p.cond.notna()]),
                   ('absolute',d.dropna(subset=['positive']))]:
        for k,x in g.groupby('group' if name=='relative' else 'bounce'):
            summary.append([name,k,len(x),x.id.nunique(),x.month.nunique(),*x[['r126','r21','profit','cfo','leverage','deterioration','stock12','peer12']].median().tolist()])
    write(pd.DataFrame(summary,columns='sample group n firms months r126 r21 profit cfo leverage deterioration stock12 peer12'.split()),'medians')
def checks(p):
    # Follow-up diagnostic. Match on the probability known before investment, never on a future price.
    g=p[p.deep.eq(1)&p.fall&p.positive_price.notna()&p.decline_price.notna()].copy()
    g['depth']=-g.r126
    g['bm']=np.exp(g.logBM)
    # Candidate selection is entirely prospective. Disagreement-pair evaluation uses realized labels.
    rows=[]
    for target in ['bounce','direct']:
        a=g.dropna(subset=[target])
        u,keys=rank_pairs(a,target,True)
        for sub,mask in [('all',np.ones(len(u),dtype=bool)),
                         ('both_high',(u.decline_price_1>=.5)&(u.decline_price_0>=.5)),
                         ('near',(u.decline_price_1-u.decline_price_0).abs()<=.10),
                         ('near_high',((u.decline_price_1-u.decline_price_0).abs()<=.10)&(u.decline_price_1>=.5)&(u.decline_price_0>=.5))]:
            v=u[mask]
            for k in ['profit','depth','cfo','bm','positive_fund','positive_price','combined_price']:
                rows.append([target,sub,k,*rank_metrics(v,keys,k)])
    write(pd.DataFrame(rows,columns='outcome restriction score pairs months concordance lo hi draws'.split()),'prospective')
    tests=[]
    for k in ['positive_fund','positive_price','depth','profit']:
        keys=['month','sector']
        b=g.sort_values([k,'id'])
        v=b.drop_duplicates(keys,keep='last').merge(b.drop_duplicates(keys,keep='first'),on=keys,suffixes=('_hi','_lo'))
        v=v[v[k+'_hi']>v[k+'_lo']]
        r=v.dropna(subset=['stock12_hi','stock12_lo']).copy()
        r['diff']=r.stock12_hi-r.stock12_lo
        r['pos']=r.bounce_hi-r.bounce_lo
        r['higher']=np.sign(r['diff'])*.5+.5
        if k=='positive_fund':write(v,'financial_selection')
        ix=v.drop_duplicates(['id_hi','id_lo','kind_hi','kind_lo']).index
        variants=[('all',r),('winsor50',r.assign(diff=r.stock12_hi.clip(-.5,.5)-r.stock12_lo.clip(-.5,.5))),
                  ('first_report',r[r.index.isin(ix)])]
        for year in sorted(r.month.str[:4].unique()):variants.append(('omit_'+year,r[r.month.str[:4]!=year]))
        for sector in sorted(r.sector.unique()):variants.append(('omit_'+sector,r[r.sector!=sector]))
        for label,t in variants:
            means=t.groupby('month')[['diff','pos','higher']].mean()
            tests.append([k,label,len(t),means.pos.mean(),means.higher.mean(),*block(means['diff'])])
    write(pd.DataFrame(tests,columns='score variant pairs positive_gap higher_share months gap lo hi draws'.split()),'selection_checks')
if __name__=='__main__':
    p=predict(dataset())
    analyze(p)
    absolute(p)
    checks(p)
    (dest/'inputs.json').write_text(json.dumps(inputs,indent=2),encoding='utf8')
    files=[root/'src'/f for f in ['rebound_study.py','trap_identification.py','core_study.py']]+[dest/'inputs.json',dest/'DESIGN.md']+sorted(dest.glob('*.csv'))
    (dest/'versions.json').write_text(json.dumps({f.relative_to(root).as_posix():hashlib.sha256(f.read_bytes()).hexdigest() for f in files},indent=2),encoding='utf8')
