"""Additional R017 study of initial accounts and the joint value-trap event."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from core_study import root,old,inputs,load,np,pd,json,hashlib
import duckdb
from scipy.optimize import minimize
from scipy.special import expit
dest=root/'runs/identification'
dest.mkdir(exist_ok=True,parents=True)
baseline=['deep','logBM','size','turn','age','rank','interaction','H','stress']
extra=['cfo','leverage','growth','op_change']
def write(a,n):
    a.to_csv(dest/(n+'.csv'),index=False,encoding='utf-8-sig')
def accounts():
    m=root/'data_manifest.csv'
    digest=hashlib.sha256(m.read_bytes()).hexdigest()
    assert digest==json.loads((root/'runs/versions.json').read_text('utf8'))['data_manifest.csv']
    inputs['data_manifest.csv']=digest
    meta=pd.read_csv(m).set_index('file')
    folder=root/'data/raw/dartlab/dart'
    paths=sorted((folder/'finance').glob('*.parquet'))+[folder/'scan/finance.parquet']
    for f in paths:
        item=meta.loc[f.relative_to(root/'data/raw').as_posix()]
        assert item.url.startswith('https://huggingface.co/datasets/eddmpython/dartlab-data/resolve/')
        with f.open('rb') as h:assert hashlib.file_digest(h,'sha256').hexdigest()==item.sha256
    print('DART finance files',len(paths))
    cols='rcept_no,fs_div,currency,account_id,sj_div,thstrm_amount'
    a=duckdb.sql(f"""with base as (
      select {cols} from read_parquet('{folder.as_posix()}/finance/*.parquet',union_by_name=true) where bsns_year<'2021'
      union all select {cols} from '{paths[-1].as_posix()}' where bsns_year>='2021'),
    spec as (select rcept_no,fs_div,case
        when sj_div='CF' and replace(account_id,'ifrs-full_','ifrs_')='ifrs_CashFlowsFromUsedInOperatingActivities' then 'flow'
        when sj_div='BS' and replace(account_id,'ifrs-full_','ifrs_')='ifrs_Liabilities' then 'debt' end field,
        try_cast(thstrm_amount as bigint) v from base where currency='KRW' and sj_div in ('CF','BS'))
    select rcept_no,fs_div,field,max(v) amount from spec where field is not null and v is not null
    group by all having count(distinct v)=1""").df()
    return a.pivot(index=['rcept_no','fs_div'],columns='field',values='amount').reset_index()
def panel():
    u=load(old/'tables/panel.csv').query("spec=='strict' and month<='2025-12' and value_group in ['D','S']").copy()
    y=load(old/'tables/outcomes.csv').query("spec=='strict' and mature")
    keys=['month','id','sector','value_group']
    p=u.merge(y[keys+['A','B','trap','F','profit4','date_target','stock12','peer12']],on=keys,validate='1:1')
    assert len(p)==len(y)==len(u)==7566
    fin=load(old/'tables/versions_linked.csv')
    fin['rcept_no']=fin.rcept_no.astype('Int64').astype('string')
    fin=fin.merge(accounts(),on=['rcept_no','fs_div'],how='left',validate='m:1')
    for suf in ['','_prior','_annual']:
        t=fin[['kind','id','corp_code','fs_div','date','ym','op','assets','flow','debt','rcept_no']].copy()
        t=t.rename(columns={c:c+suf for c in t if c not in ['id','corp_code','fs_div']})
        p=p.merge(t,on=['kind'+suf,'id','corp_code','fs_div','date'+suf],validate='m:1',how='left')
        assert p['assets'+suf].gt(0).all() and p['date'+suf].lt(p.cutoff).all()
    assert (p.ym==p.ym_prior+100).all()
    assert np.allclose((p.assets+p.assets_prior)/2,p.avg_assets)
    def ttm(k):return np.where(p.ym%100==12,p[k],p[k]+p[k+'_annual']-p[k+'_prior'])
    assert np.allclose(ttm('op'),p.ttm)
    p['cfo']=ttm('flow')/p.avg_assets
    p['growth']=p.assets/p.assets_prior-1
    p['op_change']=(p.op-p.op_prior)/p.avg_assets
    p['leverage']=p.debt.where(p.debt>=0)/p.assets
    p['deep']=p.value_group.eq('D').astype(int)
    p['logBM']=np.log(p.bm)
    p['size']=np.log(p.cap)
    p['turn']=np.log(p.adv/p.cap)
    p['age']=(pd.to_datetime(p.cutoff.astype(str))-pd.to_datetime(p.end)).dt.days
    p['rank']=p.groupby(['month','sector']).profit.rank(pct=True)
    p['interaction']=p.deep*(1-p['rank'])
    p['stress']=p.interaction*p.H
    p['complete']=np.isfinite(p[baseline+extra]).all(axis=1)
    p['joint']=p.trap.where(p.A.notna()&p.B.notna()&p.F.notna())
    p['loss']=p.profit4.lt(0).astype(float).where(p.profit.ge(0)&p.A.notna())
    p['change']=p.profit4-p.profit
    p['rel']=p.stock12-p.peer12
    p['buffer']=(pd.to_datetime(p.month+'-01')+pd.offsets.MonthEnd(18)).dt.strftime('%Y%m%d').astype(int)
    p['ready']=np.maximum(p.buffer,p.date_target.fillna(0).astype(int))
    assert (p.available.astype(int)<p.cutoff).all()
    assert (p.loc[p.A.notna(),'date_target']>p.loc[p.A.notna(),'cutoff']).all()
    assert (p.F==0).all() and (p.loc[p.joint.notna(),'joint']==(p.A*p.B).dropna()).all()
    write(p[['month','id','name','sector','value_group','cutoff','available','kind','kind_prior','kind_annual','rcept_no','rcept_no_prior','rcept_no_annual','profit',*extra,'complete','A','B','trap','joint','F','ready']],'accounts')
    print('observed accounts',p[extra+['joint','A','B']].count().to_dict(),p.complete.sum())
    return p
def logit(a,test,cols,k):
    x=a[cols].to_numpy(float);z=test[cols].to_numpy(float)
    y=a[k].to_numpy(float)
    sd=x.std(axis=0);sd[sd<1e-10]=1
    X=np.column_stack([np.ones(len(a)),(x-x.mean(0))/sd])
    Z=np.column_stack([np.ones(len(test)),(z-x.mean(0))/sd])
    def loss(b):
        v=X@b
        return np.logaddexp(0,v).sum()-y@v+2.5*(b[1:]@b[1:]),X.T@(expit(v)-y)+5*np.r_[0,b[1:]]
    fit=minimize(loss,np.zeros(X.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':500})
    assert fit.success
    return expit(Z@fit.x)
def forecasts(p):
    pred=[]
    p=p[p.complete].copy()
    for k in ['joint','A','B']:
        for mon,t in p.groupby('month'):
            cut=t.cutoff.iloc[0]
            a=p[p[k].notna()&(p.ready<cut)]
            if len(a)<150 or a.month.nunique()<18 or a[k].sum()<15:continue
            assert a.month.max()<mon and a.ready.max()<cut and t.cutoff.nunique()==1
            test=t[['id','name','sector','value_group','month','cutoff','joint','A','B','trap','loss','change','rel','profit','profit4','stock12','peer12',*extra]].copy()
            test['target']=k
            test['actual']=t[k]
            test['training_n']=len(a)
            test['through']=a.month.max()
            test['last_label']=a.ready.max()
            test['base']=a[k].mean()
            test['original']=logit(a,t,baseline,k)
            test['financial']=logit(a,t,baseline+extra,k)
            pred.append(test)
    z=pd.concat(pred,ignore_index=True)
    write(z,'predictions')
    return z
def interval(x,index):
    v=x.reindex(index).to_numpy()
    n=len(v)
    assert np.isfinite(v).sum()>0
    rng=np.random.default_rng(17003)
    pick=(rng.integers(0,n-11,(5000,(n+11)//12,1))+np.arange(12)).reshape(5000,-1)[:,:n]
    a=v[pick];cnt=np.isfinite(a).sum(axis=1)
    samples=np.nansum(a,axis=1)[cnt>0]/cnt[cnt>0]
    return [x.count(),x.mean(),*np.quantile(samples,[.025,.975]),len(samples)]
def auc(y,p):
    pos=y.sum()
    return (p.rank()[y==1].sum()-pos*(pos+1)/2)/(pos*(len(y)-pos)) if 0<pos<len(y) else np.nan
def evaluate(z):
    metrics=[];pairs=[];effects=[];coverage=[]
    for (k,band),g in z.groupby(['target','value_group']):
        index=pd.period_range(g.month.min(),g.month.max(),freq='M').astype(str)
        v=g.dropna(subset=['actual']).copy()
        v['year']=v.month.str[:4]
        for scope,u in [('all',v),*v.groupby('year'),*v.groupby('sector')]:
            coverage.append([k,band,scope,u.id.nunique(),u.month.nunique(),len(u),u.actual.sum(),u.month.min(),u.month.max()])
        for label in ['base','original','financial']:
            b=(v[label]-v.actual)**2
            per=b.groupby(v.month).mean()
            deltas=per-((v.original-v.actual)**2).groupby(v.month).mean()
            metrics.append([k,band,label,len(v),v.actual.sum(),v.actual.mean(),v[label].mean(),auc(v.actual,v[label]),b.mean(),per.mean(),*interval(deltas,pd.period_range(v.month.min(),v.month.max(),freq='M').astype(str))])
        # Choose within each known sector before checking future outcomes.
        cols=['month','sector']
        for label in ['original','financial']:
            s=g.sort_values(cols+[label,'id'])
            top=s.drop_duplicates(cols,keep='last')
            bottom=s.drop_duplicates(cols,keep='first')
            t=top.merge(bottom,on=cols,suffixes=('_hi','_lo'),validate='1:1')
            t=t[t[label+'_hi']>t[label+'_lo']].copy()
            t['model']=label;t['target']=k;t['band']=band
            pairs.append(t)
            for key in (['joint','A','B','trap','loss','change','rel'] if k=='joint' else [k]):
                obs=t.dropna(subset=[key+'_hi',key+'_lo'])
                if obs.empty:continue
                means=obs.groupby('month')[[key+'_hi',key+'_lo']].mean()
                diff=means.iloc[:,0]-means.iloc[:,1]
                lo=hi=np.nan
                if key in ['joint','trap','A','B']:
                    x,y=('trap_hi','trap_lo') if key=='joint' else (key+'_hi',key+'_lo')
                    lo=(t[x].fillna(0)-t[y].fillna(1)).groupby(t.month).mean().mean()
                    hi=(t[x].fillna(1)-t[y].fillna(0)).groupby(t.month).mean().mean()
                active_index=pd.period_range(v.month.min(),v.month.max(),freq='M').astype(str) if key==k else index
                effects.append([k,band,label,key,len(t),len(obs),*means.mean().tolist(),*interval(diff,active_index),lo,hi])
    write(pd.DataFrame(metrics,columns='target band model n events actual score auc brier monthly_brier months delta lo hi draws'.split()),'scores')
    write(pd.DataFrame(coverage,columns='target band scope firms months n events first last'.split()),'coverage')
    write(pd.DataFrame(effects,columns='target band model outcome total observed high low months difference lo hi draws missing_low missing_high'.split()),'contrasts')
    write(pd.concat(pairs,ignore_index=True),'pairs')
def mechanism(z):
    # Post hoc checks, never used for estimation. Evaluate relative ranking within the same sector and month.
    g=z.query("target=='joint' and value_group=='D'").copy()
    g['negative']=g.profit4.lt(0).astype(float).where(g.A.notna())
    g['large_drop']=g.change.le(-.01).astype(float).where(g.A.notna())
    g['negative_and_B']=g.negative*g.B
    g['large_drop_and_B']=g.large_drop*g.B
    g['low_profit']=-g.profit
    g['cash_gap']=g.profit-g.cfo
    scores=['financial','original','low_profit','cash_gap','leverage','growth','op_change']
    stats=[];ranks=[];examples=[]
    for population,v in [('complete',g.dropna(subset=['joint'])),('earnings',g.dropna(subset=['A']))]:
        idx=pd.period_range(v.month.min(),v.month.max(),freq='M').astype(str)
        metrics=['profit','profit4','change','A','large_drop','negative','loss']
        if population=='complete':metrics+=['B','joint','negative_and_B','large_drop_and_B','rel']
        # Groups selected on the entire investment universe, then the same pairs retained for each endpoint.
        t=g.sort_values(['financial','id'])
        keys=['month','sector']
        x=t.drop_duplicates(keys,keep='last').merge(t.drop_duplicates(keys,keep='first'),on=keys,suffixes=('_hi','_lo'))
        x=x[x.financial_hi>x.financial_lo]
        field='joint' if population=='complete' else 'A'
        x=x.dropna(subset=[field+'_hi',field+'_lo'])
        for k in metrics:
            w=x.dropna(subset=[k+'_hi',k+'_lo'])
            m=w.groupby('month')[[k+'_hi',k+'_lo']].mean()
            stats.append([population,k,len(w),w[['id_hi','id_lo']].drop_duplicates().shape[0],*m.mean().tolist(),*interval(m.iloc[:,0]-m.iloc[:,1],idx)])
        # Conditional concordance. Exactly one positive and one negative per contrast.
        ab=v.merge(v,on=keys,suffixes=('_a','_b'))
        for y in (['A','B','joint','negative_and_B','large_drop_and_B'] if population=='complete' else ['A','loss','large_drop']):
            w=ab[(ab[y+'_a']==1)&(ab[y+'_b']==0)]
            for k in scores:
                delta=w[k+'_a']-w[k+'_b']
                concordance=delta.gt(0).astype(float)+.5*delta.eq(0)
                m=concordance.groupby([w.month,w.sector]).mean().groupby(level=0).mean()
                ranks.append([population,y,k,len(w),*interval(m,idx)])
        if population=='complete':
            for y,w in v.groupby(['A','B']):
                r=w.sort_values(['financial','month','id'],ascending=[False,True,True]).iloc[0]
                examples.append(r)
    # Conditional diagnostics isolate which half of the joint event the score captures.
    # A and B here are outcomes, never information in the fitted model.
    v=g.dropna(subset=['joint'])
    idx=pd.period_range(v.month.min(),v.month.max(),freq='M').astype(str)
    for field,y in [('A','B'),('B','A')]:
        part=v[v[field]==1]
        a=part.merge(part,on=['month','sector'],suffixes=('_a','_b'))
        w=a[(a[y+'_a']==1)&(a[y+'_b']==0)]
        for k in scores:
            gap=w[k+'_a']-w[k+'_b']
            m=(gap.gt(0)+.5*gap.eq(0)).groupby([w.month,w.sector]).mean().groupby(level=0).mean()
            ranks.append(['given_'+field,y,k,len(w),*interval(m,idx)])
    write(pd.DataFrame(stats,columns='scope outcome pairs distinct_pairs high low months diff lo hi draws'.split()),'mechanism')
    write(pd.DataFrame(ranks,columns='scope outcome score pairs months concordance lo hi draws'.split()),'ranking')
    write(pd.DataFrame(examples),'cases')
    v=g.dropna(subset=['joint']).copy()
    v['year']=v.month.str[:4]
    assert not v.profit.eq(0).any() and not v.profit4.eq(0).any()
    v['path']=np.select([v.profit4.gt(0),v.profit.gt(0)],['stays_positive_or_recovers','turns_negative'],default='stays_negative')
    v['positive_return']=v.stock12.gt(0)
    v=v.merge(pd.read_csv(dest/'accounts.csv',dtype={'id':str})[['month','id','kind']],on=['month','id'],validate='1:1')
    v=v.sort_values(['month','id'])
    first=v.drop_duplicates(['id','kind'])
    subsets={'full':v,'first_per_filing':first,'without_2021':v[v.year!='2021'],'without_transport':v[v.sector!='운송장비·부품'],'positive_start':v[v.profit>0]}
    paths=[];checks=[]
    for label,group in subsets.items():
        a=group[group.joint==1]
        for phase,z0 in a.groupby('path'):
            paths.append([label,phase,len(z0),z0.id.nunique(),z0.profit.median(),z0.profit4.median(),z0.stock12.median(),z0.rel.median(),z0.positive_return.sum(),z0.financial.mean()])
        for model in ['base','original','financial']:
            err=(group[model]-group.joint)**2
            checks.append([label,model,len(group),group.id.nunique(),len(a),a.id.nunique(),group.joint.mean(),group[model].mean(),err.groupby(group.month).mean().mean()])
    write(pd.DataFrame(paths,columns='subset path n issuers initial future stock12 rel positive_return prediction'.split()),'paths')
    write(pd.DataFrame(checks,columns='subset model n firms events event_firms observed score monthly_brier'.split()),'sensitivity')
    write(v[['month','id','kind','name','sector','profit','profit4','stock12','peer12','joint','A','B','financial','original','base','path']],'complete')
    counts=v.groupby(['A','B']).agg(n=('id','size'),firms=('id','nunique'),profit=('profit','median'),future=('profit4','median'),stock12=('stock12','median'),rel=('rel','median'),score=('financial','mean'))
    write(counts.reset_index(),'events')
    v['financial_error']=(v.financial-v.joint)**2
    v['base_error']=(v.base-v.joint)**2
    v['original_error']=(v.original-v.joint)**2
    write(v.groupby('year').agg(n=('id','size'),firms=('id','nunique'),events=('joint','sum'),observed=('joint','mean'),base=('base','mean'),original=('original','mean'),financial=('financial','mean'),base_error=('base_error','mean'),original_error=('original_error','mean'),financial_error=('financial_error','mean')).reset_index(),'years')
    rows=[]
    for key in ['base','original','financial']:
        m=v.groupby('month')[key+'_error'].mean()
        for other in ['original','base']:
            d=m-v.groupby('month')[other+'_error'].mean()
            for omitted in ['none',*v.year.unique()]:
                gap=d.where(d.index.str[:4]!=omitted)
                rows.append([key,other,omitted,*interval(gap,pd.period_range(d.index.min(),d.index.max(),freq='M').astype(str))])
    write(pd.DataFrame(rows,columns='model reference omit months delta lo hi draws'.split()),'robust')
if __name__=='__main__':
    z=forecasts(panel())
    evaluate(z)
    mechanism(z)
    (dest/'inputs.json').write_text(json.dumps(inputs,indent=2),encoding='utf8')
