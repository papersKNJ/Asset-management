"""P002 - point-in-time signals for the original joint value trap."""
import rebound_study as rs
from rebound_study import pd,np,root,load,inputs,hashlib,json,duckdb
dest=root/'runs/drivers'
dest.mkdir(exist_ok=True,parents=True)
def save(x,k):
    x.to_csv(dest/(k+'.csv'),encoding='utf-8-sig',index=False)
def raw():
    m=root/'data_manifest.csv'
    inputs['data_manifest.csv']=hashlib.sha256(m.read_bytes()).hexdigest()
    assert inputs['data_manifest.csv']==json.loads((root/'runs/versions.json').read_text('utf8'))['data_manifest.csv']
    meta=pd.read_csv(m).set_index('file')
    folder=root/'data/raw/dartlab/dart'
    paths=sorted((folder/'finance').glob('*.parquet'))+[folder/'scan/finance.parquet']
    for f in paths:
        item=meta.loc[f.relative_to(root/'data/raw').as_posix()]
        assert item.url.startswith('https://huggingface.co/datasets/eddmpython/dartlab-data/resolve/')
        with f.open('rb') as h:assert hashlib.file_digest(h,'sha256').hexdigest()==item.sha256
    print('DART files verified',len(paths))
    cols='rcept_no,fs_div,sj_div,account_id,account_nm,thstrm_amount,currency'
    a=duckdb.sql(f"""with raw as (
      select {cols} from read_parquet('{folder.as_posix()}/finance/*.parquet',union_by_name=true) where bsns_year<'2021'
      union all select {cols} from '{paths[-1].as_posix()}' where bsns_year>='2021'),
    amounts as (select rcept_no,fs_div,sj_div,replace(account_id,'ifrs-full_','ifrs_') field,
      replace(replace(replace(account_nm,' ',''),'ㆍ',''),'·','') nm,try_cast(thstrm_amount as bigint) amt
      from raw where currency='KRW' and sj_div in ('BS','CF')),
    named as (select rcept_no,fs_div,amt,case when sj_div='BS' then case field
        when 'ifrs_CurrentAssets' then 'ca' when 'ifrs_CurrentLiabilities' then 'cl'
        when 'ifrs_CashAndCashEquivalents' then 'cash' when 'ifrs_PropertyPlantAndEquipment' then 'ppe'
        when 'ifrs_Inventories' then 'inv' when 'ifrs_TradeAndOtherCurrentReceivables' then 'ar'
        when 'ifrs_TradeAndOtherCurrentPayables' then 'ap'
        when 'dart_ShortTermTradeReceivable' then 'trade_ar' when 'dart_ShortTermTradePayables' then 'trade_ap' end
      when field='ifrs_PurchaseOfPropertyPlantAndEquipmentClassifiedAsInvestingActivities' then 'capex'
      when field='dart_AdjustmentsForAssetsLiabilitiesOfOperatingActivities' then 'wflow'
      when field='-표준계정코드 미사용-' and nm in ('순운전자본의변동','운전자본의변동','운전자본조정','운전자본의조정',
          '영업활동으로인한자산부채의변동','영업활동으로인한자산부채의증감','영업활동자산부채의증감','순운전자본의증감') then 'wflow' end k
      from amounts)
    select rcept_no,fs_div,k,max(amt) val from named where k is not null and amt is not null
    group by all having count(distinct amt)=1""").df()
    return a.pivot(index=['rcept_no','fs_div'],columns='k',values='val').reset_index()
def ratio(a,b):
    return a/b.where(b.gt(0))
def panel():
    old=root/'runs/durability'
    p=load(old/'panel.csv',old).copy()
    ex=root/'runs/execution'
    f=load(ex/'tables/rmw_accounts.csv',ex)
    f['rcept_no']=f.rcept_no.astype('Int64').astype('string')
    f=f.merge(raw(),on=['rcept_no','fs_div'],how='left',validate='m:1').set_index('kind')
    assert f.index.is_unique
    def lag(j):
        r=f.reindex(p['hist_kind'+str(j)]).reset_index(drop=True)
        v=r.date.notna()
        assert v.equals(p['hist_kind'+str(j)].notna())
        assert (r.loc[v,'date']<p.loc[v,'cutoff']).all()
        assert (r.loc[v,'date']==p.loc[v,'hist_date'+str(j)]).all()
        assert (r.loc[v,'ym']//100*4+r.loc[v,'ym']%100//3==p.loc[v,'q']-j).all()
        for col in ['id','corp_code','fs_div']:assert r.loc[v,col].eq(p.loc[v,col]).all()
        return r
    hist=[lag(i) for i in range(9)]
    def annualized(j,c):
        offset=p.q.mod(4)
        a=hist[j][c]
        prev=pd.concat([hist[j+i][c].where(offset.eq(i)) for i in [1,2,3]],axis=1).sum(axis=1,min_count=1)
        return a.where(offset.eq(0),a+prev-hist[j+4][c])
    for j in [0,4]:
        r=hist[j]
        for k in ['assets','ppe','inv','ar','ap','trade_ar','trade_ap','ca','cl','cash']:
            p[k+str(j)]=r[k].where(r[k].ge(0))
        for k in ['sales','op','capex','wflow']:
            p[k+str(j)]=annualized(j,k)
        p['avg'+str(j)]=(r.assets+hist[j+4].assets)/2
        p['ytd_sales'+str(j)]=r.sales
        p['ytd_op'+str(j)]=r.op
    assert np.allclose(p.op0,p.ttm)
    assert np.allclose(p.avg0,p.avg_assets)
    ok=p.lag4.notna()
    assert np.allclose(p.loc[ok,'op4']/p.loc[ok,'avg4'],p.loc[ok,'lag4'])
    for j in ['0','4']:
        s='sales'+j
        p[s]=p[s].where(p[s].gt(0))
        p['margin'+j]=ratio(p['op'+j],p[s])
        p['turn'+j]=ratio(p[s],p['avg'+j])
        p['nwc'+j]=p['ca'+j]-p['cash'+j]-p['cl'+j]
    p=p.copy()
    p['sales_loss']=np.log(p.sales4/p.sales0)
    p['margin_loss']=p.margin4-p.margin0
    p['turn_loss']=np.log(p.turn4/p.turn0)
    p['tieup']=(p.nwc0-p.nwc4)/p.avg0
    p['drain']=-p.wflow0/p.avg0
    p['drain_change']=p.drain+p.wflow4/p.avg4
    p['opex_wc']=(p.inv0-p.inv4+p.ar0-p.ar4-p.ap0+p.ap4)/p.avg0
    p['trade_wc']=(p.inv0-p.inv4+p.trade_ar0-p.trade_ar4-p.trade_ap0+p.trade_ap4)/p.avg0
    p['plant']=(p.ppe0-p.ppe4)/p.avg0
    p['expansion']=p.plant.clip(lower=0).where(p.turn_loss.gt(0),0.).where(p.plant.notna()&p.turn_loss.notna())
    # Only consistently nonnegative acquisition outlays enter the sensitivity test.
    good=hist[0].capex.ge(0)&(p.q.mod(4).eq(0)|(hist[4].capex.ge(0)&
         pd.concat([hist[i].capex.ge(0)&p.q.mod(4).eq(i) for i in [1,2,3]],axis=1).any(axis=1)))
    p['capex_rate']=p.capex0.where(good&p.capex0.ge(0))/p.avg0
    prior_ok=hist[4].capex.ge(0)&(p.q.mod(4).eq(0)|(hist[8].capex.ge(0)&
        pd.concat([hist[4+i].capex.ge(0)&p.q.mod(4).eq(i) for i in [1,2,3]],axis=1).any(axis=1)))
    p['prior_rate']=p.capex4.where(prior_ok&p.capex4.ge(0))/p.avg4
    p['capex_slow']=p.capex_rate.where(p.turn_loss.gt(0),0.).where(p.capex_rate.notna()&p.turn_loss.notna())
    p['margin_component']=p.margin_loss*(p.turn4+p.turn0)/2
    p['turn_component']=(p.turn4-p.turn0)*(p.margin4+p.margin0)/2
    mask=p['drop'].notna()&p.margin_component.notna()
    assert np.allclose(p.loc[mask,'drop'],(p.margin_component+p.turn_component)[mask])
    p['event']=p.trap.where(p.A.notna()&p.B.notna())
    assert p.F.eq(0).all() and np.allclose(p.event,p.A*p.B,equal_nan=True)
    p['declining']=p['drop'].ge(.01)&p.lag4.notna()
    return p
base=['deep','logBM','size','profit','drop','leverage','liquid','wc']
signals=['sales_loss','margin_loss','tieup','expansion']
names=['sales','margin','working','investment']
specs={'main':signals,'operating':['sales_loss','margin_loss','drain','expansion'],
       'balances':['sales_loss','margin_loss','opex_wc','expansion'],
       'purchases':['sales_loss','margin_loss','tieup','capex_slow']}
def eligible(p,cols):
    return np.isfinite(p[base+cols]).all(axis=1)
def buckets(v):
    return [('all',v),('declining',v[v.declining])]
def profile(p):
    d=p[p.deep.eq(1)]
    ratios=[];coverage=[];rawpairs=[];legs=[]
    for label,cols in specs.items():
        for scope,q in buckets(d[eligible(d,cols)]):
            for year,x in [('all',q),*q.groupby(q.month.str[:4])]:
                coverage.append([label,scope,year,len(x),x.id.nunique(),x.A.count(),x.B.count(),x.event.count(),x.event.sum(),x.trap.count(),x.trap.sum(),x.trap.sum()/len(x),1-x.trap.eq(0).mean()])
            for k,c in zip(names,cols):
                for flag,g in q.groupby(q[c].gt(0)):
                    b=g.dropna(subset=['event'])
                    ratios.append([label,scope,k,flag,len(g),len(b),b.id.nunique(),b.event.sum(),b.event.mean(),b.A.mean(),b.B.mean(),g.A.count(),g.A.mean(),g.B.count(),g.B.mean(),g.trap.count(),g.trap.mean(),g.trap.sum()/len(g),1-g.trap.eq(0).mean()])
            b=q.dropna(subset=['event'])
            w,keys=rs.rank_pairs(b,'event',True)
            for rule,a in [('sector',w),('near',w[(w.drop_1-w.drop_0).abs()<=.01])]:
                for k,c in zip(names,cols):
                    rawpairs.append([label,scope,rule,k,len(a.drop_duplicates(['id_1','id_0'])),*rs.rank_metrics(a,keys,c)])
            if label=='main':
                if scope=='declining':save(w,'decline_pairs')
                for state,v in b.groupby([b.sales_loss.gt(0),b.margin_loss.gt(0)]):
                    legs.append([scope,*state,len(v),v.id.nunique(),v.event.sum(),v.event.mean(),v.A.mean(),v.B.mean(),v.margin_component.mean(),v.turn_component.mean()])
    save(pd.DataFrame(coverage,columns='spec scope year eligible firms A_known B_known both events resolved resolved_events lower upper'.split()),'coverage')
    save(pd.DataFrame(ratios,columns='spec scope signal on eligible n firms events rate A B known_A all_A known_B all_B known_trap resolved_rate lower upper'.split()),'rates')
    save(pd.DataFrame(rawpairs,columns='spec scope match signal distinct_pairs pairs months rank lo hi draws'.split()),'raw_rank')
    save(pd.DataFrame(legs,columns='scope sales_down margin_down n firms events rate A B margin_contribution turnover_contribution'.split()),'overlap')
def fit_ok(a,y):
    return len(a)>=150 and a.month.nunique()>=18 and min(a[y].sum(),len(a)-a[y].sum())>=15
def forecast(p):
    rows=[];training=[];folds=p.id.map(lambda i:int(hashlib.sha256(i.encode()).hexdigest()[:8],16)%5)
    for label,cols in specs.items():
        models={'control':base,**{k:base+[c] for k,c in zip(names,cols)},'combined':base+cols}
        u=p[eligible(p,cols)].copy()
        for y in (['event','A','B'] if label=='main' else ['event']):
            for m,t in u[u.deep.eq(1)].groupby('month'):
                cut=t.cutoff.iloc[0]
                train=u[u.ready4.lt(cut)&u[y].notna()]
                if not fit_ok(train,y):continue
                assert train.month.max()<m and t.cutoff.nunique()==1
                def score(a,b,fold):
                    training.append([label,y,m,cut,fold,len(a),a.month.nunique(),a[y].sum(),a.month.max(),a.ready4.max()])
                    r=b[['month','id','name','sector','kind','cutoff','profit','drop','declining','A','B','event','stock12','peer12',*signals,'drain','opex_wc','capex_slow']].copy()
                    r['target']=y;r['actual']=b[y];r['sample']=label;r['fold']=fold;r['frequency']=a[y].mean()
                    for k,ff in models.items():r[k]=rs.fit(a,b,y,ff)
                    rows.append(r)
                score(train,t,-1)
                if label=='main' and y=='event':
                    for h,b in t.groupby(folds.loc[t.index]):
                        a=train[folds.loc[train.index].ne(h)]
                        if fit_ok(a,y):
                            assert not set(a.id)&set(b.id)
                            score(a,b,h)
    z=pd.concat(rows,ignore_index=True)
    save(pd.DataFrame(training,columns='sample target month cutoff fold n months events through latest'.split()),'training')
    save(z,'predictions')
    return z
def evaluate(z):
    rows=[];sensitivity=[];selected=[]
    for (label,y,held),g in z.groupby(['sample','target',z.fold.ge(0)]):
        for scope,u in buckets(g):
            b=u.dropna(subset=['actual'])
            if b.empty:continue
            w,keys=rs.rank_pairs(b,'actual',True)
            fields=['frequency','control',*names,'combined']
            loss=b[fields].sub(b.actual,axis=0).pow(2)
            errors=loss.groupby(b.month).mean()
            for k in fields:
                delta=errors[k]-errors.control
                alt=errors[k]-errors.frequency
                rows.append([label,y,held,scope,k,len(u),len(b),b.id.nunique(),b.month.min(),b.month.max(),b.actual.sum(),b.actual.mean(),b[k].mean(),errors[k].mean(),*rs.block(delta),*rs.block(alt)[1:4],rs.auc(b,'actual',k),*rs.rank_metrics(w,keys,k)])
            if y!='event' or label!='main' or held:continue
            variants=[('all',b),('first',b.sort_values('month').drop_duplicates(['id','kind']))]
            for c in ['year','sector','id']:
                s=b.month.str[:4] if c=='year' else b[c]
                for j in s.unique():variants.append((c+'_'+str(j),b[s.ne(j)]))
            for var,v in variants:
                err=loss.loc[v.index].groupby(v.month).mean()
                sensitivity.append([scope,var,len(v),len(err),*err.mean().tolist(),*err.sub(err.control,axis=0).mean().tolist()])
            for k in ['control',*names,'combined',*signals]:
                a=u.sort_values([k,'id'])
                hi=a.drop_duplicates(keys,keep='last');lo=a.drop_duplicates(keys,keep='first')
                r=hi.merge(lo,on=keys,suffixes=('_hi','_lo'),validate='1:1')
                r=r[r[k+'_hi']>r[k+'_lo']]
                v=r.dropna(subset=['event_hi','event_lo'])
                x=v.groupby('month')[['event_hi','event_lo']].mean()
                selected.append([scope,k,len(r),len(v),*x.mean().tolist(),*rs.block(x.event_hi-x.event_lo)])
    save(pd.DataFrame(rows,columns='sample target held_out scope model predicted n firms start end events rate forecast brier months delta lo hi draws vs_freq lo_freq hi_freq auc pairs pair_months rank rank_lo rank_hi rank_draws'.split()),'scores')
    save(pd.DataFrame(sensitivity,columns=['scope','excluded','n','months',*fields,*['delta_'+k for k in fields]]),'sensitivity')
    save(pd.DataFrame(selected,columns='scope model selected observed high low months diff lo hi draws'.split()),'selection')
def capex_audit(p):
    # Standalone exploratory comparisons on the same cash acquisition subsample.
    p=p.copy()
    p['slower']=p.turn_loss.gt(0).astype(int)
    p['sales_down']=p.sales_loss.gt(0).astype(int)
    p['prior_slow']=p.prior_rate*p.slower
    use=p.included&p.capex_rate.notna()
    profiles=[];scores=[];detail=[];checks=[];groups=[]
    for title,q in [('current',p[use]),('prior',p[use&p.prior_rate.notna()])]:
        active='capex_rate' if title=='current' else 'prior_rate'
        slow='capex_slow' if title=='current' else 'prior_slow'
        ref=base+['sales_loss','turn_loss','sales_down','slower']
        features={'base':base,'simple':base+[slow],'control':ref,'level':ref+[active],
                  'interaction':ref+[active,slow],'only_slow':ref+[slow]}
        v=q[q.deep.eq(1)]
        for scope,x in buckets(v):
            b=x[x.event.notna()]
            for (loss,higher),s in b.groupby([b.slower,b[active].gt(.03)]):
                profiles.append([title,scope,loss,higher,len(s),s.id.nunique(),s.event.sum(),s.event.mean(),s.A.mean(),s.B.mean()])
        for month,t in v.groupby('month'):
            train=q[q.event.notna()&q.ready4.lt(t.cutoff.iloc[0])]
            if not fit_ok(train,'event'):continue
            r=t[['month','kind','id','name','sector','event','declining','sales_down','slower','capex_rate','prior_rate','turn_loss','sales_loss']].copy()
            r['basis']=title;r['ntrain']=len(train)
            r['cutoff']=t.cutoff;r['latest']=train.ready4.max()
            for k,c in features.items():r[k]=rs.fit(train,t,'event',c)
            detail.append(r)
    z=pd.concat(detail,ignore_index=True)
    save(z,'capex_predictions')
    for title,x in z.groupby('basis'):
        for scope,q in buckets(x):
            v=q[q.event.notna()]
            if v.empty:continue
            losses=v[list(features)].sub(v.event,axis=0).pow(2)
            e=losses.groupby(v.month).mean()
            for k in features:
                scores.append([title,scope,k,len(q),len(v),v.id.nunique(),v.event.sum(),e[k].mean(),*rs.block(e[k]-e.control),*rs.block(e[k]-e.base)[1:4]])
            choices=[('all',v),('first',v.sort_values('month').drop_duplicates(['id','kind']))]
            for label in ['sector','year','id']:
                a=v.month.str[:4] if label=='year' else v[label]
                for val in a.unique():choices.append((label+'_'+str(val),v[a.ne(val)]))
            for tag,r in choices:
                l=losses.loc[r.index].groupby(r.month).mean().mean()
                checks.append([title,scope,tag,len(r),r.event.sum(),l.simple-l.base,l.level-l.control,l.interaction-l.control,l.only_slow-l.control])
    save(pd.DataFrame(profiles,columns='basis scope slower over3 n firms events rate A B'.split()),'capex_groups')
    save(pd.DataFrame(scores,columns='basis scope model predicted n firms events brier months vs_control lo hi draws vs_base base_lo base_hi'.split()),'capex_scores')
    save(pd.DataFrame(checks,columns='basis scope excluded n events simple level interaction only_slow'.split()),'capex_checks')
    for scope,q in buckets(p[p.included&p.deep.eq(1)&p.event.notna()]):
        choices=[('all',q),('first',q.drop_duplicates(['id','kind'])),('post2021',q[q.month>='2022-01'])]
        for col in ['sector','year','id']:
            a=q.month.str[:4] if col=='year' else q[col]
            for val in a.unique():choices.append((col+'_'+str(val),q[a.ne(val)]))
        for label,b in choices:
            for c in signals:
                high=b[b[c]>0];low=b[b[c]<=0]
                groups.append([scope,label,c,len(high),len(low),high.event.sum(),low.event.sum(),high.event.mean()-low.event.mean()])
    save(pd.DataFrame(groups,columns='scope excluded signal n_high n_low events_high events_low gap'.split()),'rate_checks')
def execute():
    p=panel()
    p['included']=eligible(p,signals)
    save(p,'panel')
    profile(p)
    z=forecast(p)
    evaluate(z)
    capex_audit(p)
    (dest/'inputs.json').write_text(json.dumps(inputs,indent=2),encoding='utf8')
    paths=[root/'src'/k for k in ['drivers.py','rebound_study.py','core_study.py','trap_identification.py']]+[dest/'inputs.json',dest/'DESIGN.md']+sorted(dest.glob('*.csv'))
    (dest/'versions.json').write_text(json.dumps({f.relative_to(root).as_posix():hashlib.sha256(f.read_bytes()).hexdigest() for f in paths},indent=2),encoding='utf8')
if __name__=='__main__':execute()
