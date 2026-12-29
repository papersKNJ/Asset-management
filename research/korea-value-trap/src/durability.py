"""P002. Point-in-time profitability recovery and prolonged impairment."""
import rebound_study as rs
from rebound_study import ti, np,pd,root,old,load,inputs,hashlib,json,duckdb
dest=root/'runs/durability'
def save(x,name):
    x.to_csv(dest/(name+'.csv'),index=False,encoding='utf-8-sig')
base=['deep','logBM','size','profit','drop']
prof=['positive_share','slope','curve']
cash=['gap','old_gap','both_cash']
survival=['leverage','liquid','wc']
full=base+prof+cash+survival
models={'level':base,'persistence':base+prof,'cash':base+cash,'survival':base+survival,'full':full}
def balance():
    folder=(root/'data/raw/dartlab/dart').as_posix()
    cols='rcept_no,fs_div,sj_div,account_id,thstrm_amount,currency'
    x=duckdb.sql(f"""with f as (
        select {cols} from read_parquet('{folder}/finance/*.parquet',union_by_name=true) where bsns_year<'2021'
        union all select {cols} from '{folder}/scan/finance.parquet' where bsns_year>='2021'),
        a as (select rcept_no,fs_div,case replace(account_id,'ifrs-full_','ifrs_')
        when 'ifrs_CurrentAssets' then 'ca' when 'ifrs_CurrentLiabilities' then 'cl'
        when 'ifrs_CashAndCashEquivalents' then 'money' end as field,
        try_cast(thstrm_amount as bigint) as amt from f where sj_div='BS' and currency='KRW')
        select rcept_no,fs_div,field,max(amt) as amount from a where field is not null and amt is not null
        group by all having count(distinct amt)=1 and min(amt)>=0""").df()
    return x.pivot(index=['rcept_no','fs_div'],columns='field',values='amount').reset_index()
keys=['id','corp_code','fs_div']
def period(ym):return ym//100*4+ym%100//3
def statements(p):
    f=load(old/'tables/versions_linked.csv')
    exe=root/'runs/execution'
    interest=load(exe/'tables/rmw_accounts.csv',exe)
    f=f.merge(interest[keys+['kind','date','interest']],on=keys+['kind','date'],validate='1:1')
    assert len(f)==len(interest)
    f['rcept_no']=f.rcept_no.astype('Int64').astype('string')
    f=f.merge(ti.accounts(),on=['rcept_no','fs_div'],how='left',validate='m:1')
    f=f.merge(balance(),on=['rcept_no','fs_div'],how='left',validate='m:1')
    f['q']=period(f.ym)
    ex=root/'runs/extension'
    k=load(ex/'tables/kind.csv',ex)
    k=k[k.ym.mod(100).isin([3,6,9,12])].copy()
    k['q']=period(k.ym).astype(int)
    k=k.sort_values(['date','tm','kind']).drop_duplicates(['id','q','date'],keep='last')
    k=k.merge(f.drop(columns=['ym','end','revised']),on=['id','q','date','kind'],how='left',validate='1:1')
    # Search the full filing register before testing whether an amount is linked.
    def past(q):
        a=p[['id','cutoff']].assign(q=q.astype('int64')).sort_values('cutoff')
        b=pd.merge_asof(a,k.sort_values('date'),left_on='cutoff',right_on='date',by=['id','q'],allow_exact_matches=False)
        b.index=a.index
        b=b.sort_index()
        b=b.where(b.fs_div.eq(p.fs_div)&b.corp_code.eq(p.corp_code))
        assert (b.date.isna()|(b.date<p.cutoff)).all()
        return b
    prior={j:past(p.q-j) for j in range(9)}
    assert (prior[0].kind==p.kind).all() and (prior[4].kind==p.kind_prior).all()
    for j in range(9):
        p['hist_kind'+str(j)]=prior[j].kind.astype('Int64')
        p['hist_date'+str(j)]=prior[j].date.astype('Int64')
    def ttm(j,k):
        a=prior[j];b=prior[j+4]
        offset=(p.q-j-1)%4+1
        annual=pd.Series(np.nan,index=p.index)
        for i in range(1,4):
            annual=annual.where(offset.ne(i),prior[j+i][k])
        return a[k].where(offset.eq(4),a[k]+annual-b[k])
    for j in range(5):
        a=prior[j];b=prior[j+4]
        assets=((a.assets+b.assets)/2).where(a.assets.gt(0)&b.assets.gt(0))
        p['lag'+str(j)]=ttm(j,'op')/assets
        if j in [0,4]:p['cf'+str(j)]=ttm(j,'flow')/assets
    assert np.allclose(p.lag0,p.profit)
    a=prior[0]
    p['leverage']=a.debt.where(a.debt.ge(0))/a.assets
    p['liquid']=a.money/a.assets
    p['wc']=(a.ca-a.cl)/a.assets
    p['int_cost']=ttm(0,'interest')
    p['int_cost']=p.int_cost.where(p.int_cost>=0)
    p['uncovered']=(p.ttm<p.int_cost).astype(float).where(p.int_cost>0)
    p['interest_burden']=p.int_cost/p.avg_assets
    p['gap']=p.cf0-p.profit
    p['old_gap']=p.cf4-p.lag4
    p['both_cash']=(p.cf0.gt(0)&p.cf4.gt(0)).astype(float).where(p.gap.notna()&p.old_gap.notna())
    history=p[['lag'+str(j) for j in range(5)]]
    p['positive_share']=history.gt(0).mean(axis=1).where(history.notna().all(axis=1))
    p['slope']=p.profit-p.lag1
    p['curve']=(p.lag1+p.lag2+p.lag3)/3-(p.profit+p.lag4)/2
    p['drop']=p.lag4-p.profit
    p['deep']=p.value_group.eq('D').astype(int)
    p['logBM']=np.log(p.bm)
    p['size']=np.log(p.cap)
    p['complete']=np.isfinite(p[full]).all(axis=1)
    # Same first-release convention and duplicates rule as the frozen outcomes.
    g=f[(~f.revised)&(f.date<=20261130)].drop_duplicates(['id','corp_code','q'],keep=False)
    def future(q):
        return p[keys].assign(q=q).merge(g,on=keys+['q'],how='left',validate='m:1')
    for h in [4,8]:
        q=p.q+h
        a,b,c=future(q),future(q-4),future((q-1)//4*4)
        op=a.op.where(q.mod(4).eq(0),a.op+c.op-b.op)
        value=op/((a.assets+b.assets)/2)
        ok=(a.date>p.cutoff)&a.assets.gt(0)&b.assets.gt(0)
        p['f'+str(h)]=value.where(ok)
        p['published'+str(h)]=pd.concat([a.date,b.date,c.date.where(q.mod(4).ne(0),0)],axis=1).max(axis=1).where(ok&value.notna())
        for label,r in [('end',a),('start',b),('fy',c)]:
            p[f'f{h}_{label}']=r.kind.astype('Int64')
    assert np.allclose(p.f4,p.profit4,equal_nan=True)
    return p
def labels(p):
    fallen=p['drop'].ge(.01)
    first=fallen&p.f4.notna()
    both=first&p.f8.notna()
    mid=(p.lag4+p.profit)/2
    p['miss']=(p.f4<mid).astype(float).where(first)
    p['full_miss']=(p.f4<p.lag4).astype(float).where(first)
    p['later']=(p.f8<mid).astype(float).where(both)
    p['lasting']=(p.miss*p.later).where(both)
    p['worse']=(p.f4<p.profit).astype(float).where(first)
    p['neg4']=p.f4.lt(0).astype(float).where(first)
    p['value_trap']=p.trap.where(first&p.B.notna())
    p['positive']=p.stock12.gt(0).astype(float).where(p.stock12.notna())
    p['rel']=p.stock12-p.peer12
    pre=(p.profit-p.f4).ge(.01)
    p['pre_miss']=p.f8.lt((p.profit+p.f4)/2).astype(float).where(pre&p.f8.notna())
    p['joint']=(pre&p.pre_miss.eq(1)).astype(float).where(p.f4.notna()&p.f8.notna())
    for h,n in [(4,18),(8,30)]:
        buffer=(pd.to_datetime(p.month+'-01')+pd.offsets.MonthEnd(n)).dt.strftime('%Y%m%d').astype(int)
        p['ready'+str(h)]=pd.concat([buffer,p.published4]+([p.published8] if h==8 else []),axis=1).max(axis=1).astype(int)
    return p
def panel():
    p=load(old/'tables/panel.csv').query("spec=='strict' and month<='2025-12' and value_group in ['D','S']").copy()
    y=load(old/'tables/outcomes.csv').query("spec=='strict' and mature")
    k=['month','id','sector','value_group']
    p=p.merge(y[k+['profit4','A','B','F','trap','stock12','peer12']],on=k,validate='1:1')
    assert len(p)==7566 and p.F.eq(0).all()
    p['q']=pd.to_datetime(p.end).dt.year*4+pd.to_datetime(p.end).dt.quarter
    p=labels(statements(p))
    p=p.sort_values(['month','id']).reset_index(drop=True)
    print('coverage',p.groupby('value_group')[['profit','lag4','positive_share','gap','old_gap','leverage','liquid','wc','interest_burden','miss','lasting']].count().to_string())
    print(p[p.complete].groupby('value_group')[['miss','lasting','pre_miss','joint']].count())
    return p

def run(p):
    p['neg_both']=(p.f4.lt(0)&p.f8.lt(0)).astype(float).where(p.lasting.notna())
    p['severe']=p.lasting*p.neg_both
    p['neg_stay']=p.neg4.where(p.profit<0)
    p['neg_new']=p.neg4.where(p.profit>=0)
    save(p,'panel')
    audit=[];rows=[]
    for y in ['miss','lasting','later','full_miss','pre_miss','joint','neg4','neg_both','severe','neg_stay','neg_new']:
        h=8 if y in ['lasting','later','pre_miss','joint','neg_both','severe'] else 4
        selection=p.complete.copy()
        if y not in ['pre_miss','joint']:selection&=p['drop'].ge(.01)
        if y=='neg_stay':selection&=p.profit.lt(0)
        if y=='neg_new':selection&=p.profit.ge(0)
        u=p[selection]
        ready='ready'+str(h)
        for m,v in u[u.deep.eq(1)].groupby('month'):
            cut=v.cutoff.iloc[0]
            a=u[u[ready].lt(cut)&u[y].notna()]
            if len(a)<150 or a.month.nunique()<18 or min(a[y].sum(),len(a)-a[y].sum())<15:continue
            assert v.cutoff.nunique()==1 and a.month.max()<m and a[ready].max()<cut
            audit.append([y,h,m,cut,len(a),a[y].sum(),a.month.nunique(),a.month.max(),a[ready].max()])
            s=v[['month','id','name','sector','kind','cutoff','end','profit','drop','f4','f8','miss','later','neg4','neg_both','stock12','positive','rel','B','value_trap','uncovered']].copy()
            s['target']=y;s['actual']=v[y];s['history']=a[y].mean()
            for k,features in models.items():s[k]=rs.fit(a,v,y,features)
            rows.append(s)
    z=pd.concat(rows,ignore_index=True)
    save(pd.DataFrame(audit,columns='target h month cutoff n events months through latest'.split()),'training')
    save(z,'predictions')
    return z

def interval(x,b):
    if b==12:return rs.block(x)
    v=x.dropna().sort_index()
    if len(v)<8:return [len(v),v.mean(),np.nan,np.nan,0]
    a=v.reindex(pd.period_range(v.index.min(),v.index.max(),freq='M').astype(str)).to_numpy()
    if len(a)<2*b:return [len(v),v.mean(),np.nan,np.nan,0]
    starts=np.random.default_rng(995).integers(0,len(a)-b+1,size=(5000,(len(a)+b-1)//b,1))
    sims=a[(starts+np.arange(b)).reshape(5000,-1)[:,:len(a)]]
    n=np.isfinite(sims).sum(axis=1)
    w=np.nansum(sims,axis=1)[n>0]/n[n>0]
    return [len(v),v.mean(),*np.quantile(w,[.025,.975]),len(w)]

def analyze(z):
    stats=[];checks=[];pick=[];choices=[]
    for y,x in z.groupby('target'):
        u=x.dropna(subset=['actual'])
        if u.empty:continue
        w,keys=rs.rank_pairs(u,'actual',True)
        for k in ['history',*models]:
            losses=(u[k]-u.actual)**2
            current=losses.groupby(u.month).mean()
            diff=current-((u.level-u.actual)**2).groupby(u.month).mean()
            null=current-((u.history-u.actual)**2).groupby(u.month).mean()
            stats.append([y,k,u.month.min(),u.month.max(),len(x),len(u),u.id.nunique(),u.actual.sum(),u.actual.mean(),u[k].mean(),rs.auc(u,'actual',k),current.mean(),*rs.block(diff),*rs.block(null)[1:4],*interval(diff,24)[2:4],*rs.rank_metrics(w,keys,k)])
            if k=='history':continue
            # Select before testing outcome availability.
            s=x.sort_values([k,'id'])
            hi=s.drop_duplicates(keys,keep='last')
            lo=s.drop_duplicates(keys,keep='first')
            t=hi.merge(lo,on=keys,suffixes=('_hi','_lo'),validate='1:1')
            t=t[t[k+'_hi']>t[k+'_lo']].copy()
            t['model']=k
            if k=='full':choices.append(t)
            for label in ['actual','neg4','neg_both','value_trap','B','stock12','positive','rel']:
                if label!='actual' and (k!='full' or y not in ['miss','neg4','lasting','joint']):continue
                r=t.dropna(subset=[label+'_hi',label+'_lo'])
                a=r.groupby('month')[[label+'_hi',label+'_lo']].mean()
                pick.append([y,k,label,len(t),len(r),*a.mean().tolist(),*rs.block(a.iloc[:,0]-a.iloc[:,1])])
        options=[('all',u),('first',u.sort_values('month').drop_duplicates(['id','kind'])),
                 ('drop2',u[u['drop']>=.02]),('profit',u[u.profit>=0]),('loss',u[u.profit<0]),
                 ('to2024',u[u.month<'2025'])]
        for col in ['month','sector','id']:
            seq=u.month.str[:4] if col=='month' else u[col]
            for v in seq.unique():options.append((col+'_'+str(v),u[seq.ne(v)]))
        for name,g in options:
            if g.empty:continue
            loss=g[['history',*models]].sub(g.actual,axis=0).pow(2).groupby(g.month).mean()
            checks.append([y,name,len(g),g.id.nunique(),len(loss),*loss.mean().tolist(),*(loss.sub(loss.level,axis=0).mean()[['history',*models]].tolist())])
    save(pd.DataFrame(stats,columns=('target model first last forecasts n firms events rate forecast auc brier months diff lo hi draws vs_history lo_history hi_history lo24 hi24 pairs pair_months rank rank_lo rank_hi rank_draws').split()),'scores')
    save(pd.DataFrame(checks,columns=['target','scope','n','firms','months','history',*models,*['diff_'+c for c in ['history',*models]]]),'sensitivity')
    save(pd.DataFrame(pick,columns='target model outcome selected observed high low months diff lo hi draws'.split()),'selection')
    save(pd.concat(choices,ignore_index=True),'pairs')
def evidence(p):
    d=p[p.deep==1].copy()
    rows=[];paths=[];interest=[]
    d['year']=d.month.str[:4]
    for label,v in [('all',d),*d.groupby('year')]:
        a=v[v['drop']>=.01]
        b=a[a.complete]
        rows.append([label,len(v),v.lag4.count(),len(a),a.miss.count(),len(b),b.miss.count(),b.later.count(),b.neg4.sum(),b.miss.sum(),b.value_trap.count(),b.uncovered.count(),v[v.complete].pre_miss.count()])
    save(pd.DataFrame(rows,columns='year deep past decline known complete known_complete two_year neg4 missed trap_known interest pre_miss'.split()),'coverage')
    m=d[d.miss.notna()]
    for key,u in [('all',m),('complete',m[m.complete]),('incomplete',m[~m.complete]),('first',m[m.complete].drop_duplicates(['id','kind'])),('through2024',m[m.complete&m.year.lt('2025')])]:
        for (a,b),g in u.groupby(['miss','later'],dropna=False):
            paths.append([key,a,b,len(g),g.id.nunique(),g.neg4.sum(),g.neg_both.sum(min_count=1),g.profit.median(),g.f4.median(),g.f8.median(),g.stock12.count(),g.stock12.median(),g.value_trap.count(),g.value_trap.sum(min_count=1)])
        for l,g in u.groupby('uncovered',dropna=False):
            interest.append([key,l,len(g),g.id.nunique(),g.miss.mean(),g.neg4.mean(),g.lasting.count(),g.lasting.mean()])
    save(pd.DataFrame(paths,columns='sample miss later n firms losses double_loss profit f4 f8 returns median_return trap_known traps'.split()),'paths')
    save(pd.DataFrame(interest,columns='sample uncovered n firms miss loss n2 lasting'.split()),'interest')
    c=m[m.complete].copy()
    c['band']=pd.cut(c.profit,[-np.inf,0,.02,.05,np.inf])
    groups=[]
    for col in ['band','miss','neg4','lasting','neg_both']:
        for k,g in c.groupby(col,observed=True):
            items=['lag4','profit','drop',*prof,*cash,*survival,'cf0','f4','f8','miss','later','lasting','neg4','neg_both','worse','value_trap','stock12','positive','rel']
            for metric in items:
                s=g[metric]
                groups.append([col,str(k),metric,len(g),g.id.nunique(),s.count(),s.mean(),s.median()])
    save(pd.DataFrame(groups,columns='by group metric n firms observed mean median'.split()),'characteristics')
def audit_models(p,z):
    # Disjoint issuers in each time-ordered fold. All choices fixed by immutable stock code.
    folds=p.id.map(lambda i:int(hashlib.sha256(i.encode()).hexdigest()[:8],16)%5)
    detail=[];parts=[];matched=[];sensitivity=[]
    for y in ['miss','lasting','neg_both','severe','neg4']:
        x=z[z.target.eq(y)].copy()
        if x.empty:continue
        h=4 if y in ['miss','neg4'] else 8
        v=x.dropna(subset=['actual'])
        w,keys=rs.rank_pairs(v,'actual',True)
        near=(w.drop_1-w.drop_0).abs()<=.01
        for scope,mask in [('same_drop',near),('same_drop_level',near&((w.profit_1-w.profit_0).abs()<=.01))]:
            for k in models:
                a=w[mask]
                matched.append([y,scope,k,len(a.drop_duplicates(['id_1','id_0'])),*rs.rank_metrics(a,keys,k)])
        # Alternate standalone and incremental financial features.
        cols={k:base+[k] for k in survival}
        cols.update({'without_'+k:[j for j in full if j not in features] for k,features in [('prof',prof),('cash',cash),('survival',survival)]})
        for m,t in x.groupby('month'):
            cut=t.cutoff.iloc[0]
            train=p[p.complete&p['drop'].ge(.01)&p[y].notna()&p['ready'+str(h)].lt(cut)]
            test=p[p.month.eq(m)&p.id.isin(t.id)].copy()
            assert len(test)==len(t)
            for k,features in cols.items():
                pred=rs.fit(train,test,y,features)
                # Standardized log odds change by one training standard deviation.
                coef=np.nan
                if k in survival:
                    temp=test.iloc[[0,0]].copy().reset_index(drop=True)
                    temp.loc[1,k]+=train[k].std(ddof=0)
                    probs=rs.fit(train,temp,y,features)
                    coef=np.diff(np.log(probs/(1-probs)))[0]
                delta=(pred-test[y])**2
                parts.append([y,m,k,coef,delta.mean()])
            for f,sub in test.groupby(folds.loc[test.index]):
                a=train[folds.loc[train.index].ne(f)]
                if len(a)<150 or a.month.nunique()<18 or min(a[y].sum(),len(a)-a[y].sum())<15:continue
                assert not set(a.id)&set(sub.id)
                q=sub[['month','id','kind','sector','cutoff']].copy()
                q['target']=y;q['actual']=sub[y];q['fold']=f;q['history']=a[y].mean()
                q['training_n']=len(a);q['latest']=a['ready'+str(h)].max()
                for k,c in models.items():q[k]=rs.fit(a,sub,y,c)
                detail.append(q)
        # Sensitivity of the realized high-low selection to sectors and duplicate filings.
        a=x.sort_values(['full','id'])
        u=a.drop_duplicates(keys,keep='last').merge(a.drop_duplicates(keys,keep='first'),on=keys,suffixes=('_hi','_lo'))
        u=u[u.full_hi>u.full_lo].sort_values('month')
        groups=[('all',u),('first',u.drop_duplicates(['id_hi','kind_hi','id_lo','kind_lo']))]
        for col in ['sector','month']:
            seq=u.sector if col=='sector' else u.month.str[:4]
            groups.extend([(col+'_'+str(k),u[seq.ne(k)]) for k in seq.unique()])
        for label,s in groups:
            for metric in ['actual','stock12','neg4','value_trap']:
                r=s.dropna(subset=[metric+'_hi',metric+'_lo'])
                diff=(r[metric+'_hi']-r[metric+'_lo']).groupby(r.month).mean()
                sensitivity.append([y,label,metric,len(s),len(r),len(diff),diff.mean()])
    save(pd.DataFrame(matched,columns='target scope model distinct_pairs pairs months rank lo hi draws'.split()),'matched')
    save(pd.DataFrame(sensitivity,columns='target scope outcome selected observed months diff'.split()),'selection_sensitivity')
    r=pd.concat(detail,ignore_index=True)
    save(r,'unseen')
    scores=[]
    for y,a in r.dropna(subset=['actual']).groupby('target'):
        loss=a[['history',*models]].sub(a.actual,axis=0).pow(2).groupby(a.month).mean()
        for k in loss:
            scores.append([y,k,len(a),a.id.nunique(),loss[k].mean(),*rs.block(loss[k]-loss.level)])
    save(pd.DataFrame(scores,columns='target model n firms brier months diff lo hi draws'.split()),'unseen_scores')
    a=pd.DataFrame(parts,columns='target month model coefficient brier'.split())
    ref=z.assign(level_loss=(z.level-z.actual)**2,full_loss=(z.full-z.actual)**2).groupby(['target','month'])[['level_loss','full_loss']].mean()
    a=a.join(ref,on=['target','month'])
    a['vs_level']=a.brier-a.level_loss;a['vs_full']=a.brier-a.full_loss
    save(a,'components')

def industry(p,z):
    results=[]
    for y in ['miss','lasting','neg_both','severe']:
        h=4 if y=='miss' else 8
        x=z[z.target.eq(y)]
        for m,t in x.groupby('month'):
            a=p[p.complete&p['drop'].ge(.01)&p[y].notna()&p['ready'+str(h)].lt(t.cutoff.iloc[0])].copy()
            b=p[p.month.eq(m)&p.id.isin(t.id)].copy()
            sectors=sorted(a.sector.unique())
            industry_cols=['sector_'+k for k in sectors]
            for field,k in zip(industry_cols,sectors):
                a[field]=a.sector.eq(k).astype(int)
                b[field]=b.sector.eq(k).astype(int)
            r=b[['month','sector','id','kind','profit','lag4','drop','leverage','wc','liquid','cf0','f4','f8','name']].copy()
            r['actual']=b[y];r['target']=y
            for label,c in [('level',base),('survival',base+survival),('leverage_only',base+['leverage']),('full',full)]:
                r[label]=rs.fit(a,b,y,c+industry_cols)
            results.append(r)
    u=pd.concat(results,ignore_index=True)
    save(u,'industry')
    rows=[]
    for y,t in u.dropna(subset=['actual']).groupby('target'):
        loss=t[['level','survival','leverage_only','full']].sub(t.actual,axis=0).pow(2).groupby(t.month).mean()
        for k in loss:
            rows.append([y,k,len(t),loss[k].mean(),*rs.block(loss[k]-loss.level)])
    save(pd.DataFrame(rows,columns='target model n brier months diff lo hi draws'.split()),'industry_scores')
    t=z[z.target.eq('miss')].merge(p[['month','id','lag4','cf0','liquid','leverage','wc']],on=['month','id'],validate='1:1')
    w,_=rs.rank_pairs(t,'actual',True)
    w=w[(w.drop_1-w.drop_0).abs().le(.01)&(w.profit_1-w.profit_0).abs().le(.01)]
    save(w,'close_pairs')
if __name__=='__main__':
    p=panel();z=run(p);analyze(z);evidence(p);audit_models(p,z);industry(p,z)
    (dest/'inputs.json').write_text(json.dumps(inputs,indent=2),encoding='utf8')
    files=[root/'src'/f for f in ['durability.py','rebound_study.py','trap_identification.py','core_study.py']]+[dest/'inputs.json',dest/'DESIGN.md']+sorted(dest.glob('*.csv'))
    (dest/'versions.json').write_text(json.dumps({f.relative_to(root).as_posix():hashlib.sha256(f.read_bytes()).hexdigest() for f in files},indent=2),encoding='utf8')
