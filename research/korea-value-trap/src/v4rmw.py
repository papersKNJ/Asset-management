"""H009 partial identification. Replace RMW on a strictly matched reporting subsample."""
from v4factor import *
def accounts():
    base="data/raw/dartlab/dart/"
    cols="rcept_no,fs_div,reprt_code,sj_div,account_id,currency,thstrm_amount,thstrm_add_amount"
    q=db.sql(f"""with raw as (
      select {cols} from read_parquet('{base}finance/*.parquet',union_by_name=true) where bsns_year<'2021'
      union all select {cols} from '{base}scan/finance.parquet' where bsns_year>='2021'),
    r as (select rcept_no,fs_div,replace(account_id,'ifrs-full_','ifrs_') acct,sj_div,
      try_cast(case when reprt_code='11011' or sj_div='CF' then thstrm_amount
      when reprt_code='11013' then coalesce(thstrm_add_amount,thstrm_amount) else thstrm_add_amount end as bigint) amount
      from raw where currency='KRW' and sj_div in ('IS','CIS','CF')),
    t as (select *,case when sj_div='CF' and acct='dart_AdjustmentsForInterestExpenses' then 'cfint'
      when sj_div='CF' then null
      when acct='ifrs_Revenue' then 'sales' when acct='ifrs_CostOfSales' then 'cost'
      when acct in ('ifrs_SellingGeneralAndAdministrativeExpense','dart_TotalSellingGeneralAdministrativeExpenses') then 'sga'
      when acct in ('ifrs_InterestExpense','dart_InterestExpenseFinanceExpense') then 'interest' end k from r)
    select rcept_no,fs_div,k,max(amount) v from t where k is not null and amount is not null
    group by all having count(distinct amount)=1""").df()
    z=q.pivot(index=['rcept_no','fs_div'],columns='k',values='v').reset_index()
    a=tab('versions_linked').merge(z,on=['rcept_no','fs_div'],how='left',validate='m:1')
    ok=a.sales.gt(0)&a.cost.ge(0)&a.sga.ge(0)
    a['pre']=(a.sales-a.cost-a.sga).where(ok)
    a['reported']=a.pre-a.interest.where(a.interest.ge(0))
    a['cf_supplement']=a.pre-a.interest.fillna(a.cfint).where(a.interest.fillna(a.cfint).ge(0))
    a['woo_convention']=a.pre-a.interest.fillna(0).where(a.interest.fillna(0).ge(0))
    put(a,'rmw_accounts')
    return a
def construct():
    a=accounts()
    # Use all otherwise eligible nonfinancial filings before the ADV or industry count screen.
    p=tab('legs').query("month<'2026-12' and valid and (direct or bridge)").copy()
    p=p.merge(a[['kind','corp_code','fs_div','book']],on='kind',validate='m:1')
    p=p.merge(tab('panel')[['month','cutoff']].drop_duplicates(),on='month',validate='m:1')
    p=p.merge(tab('sector_history')[['d','id','cap']].rename(columns={'d':'cutoff'}),on=['cutoff','id'],validate='m:1')
    p['formation']=p.month.str[:4].astype(int)-p.month.str[-2:].le('06').astype(int)
    p['fy']=(p.formation-1)*100+12
    history=tab('sector_history')
    history=history[history.d.str[4:6].eq('06')].copy()
    history['formation']=history.d.str[:4].astype(int)
    p=p.merge(history[['formation','id','d','cap']].rename(columns={'d':'june','cap':'size_june'}),on=['formation','id'],how='left',validate='m:1')
    # Find the actual last submission visible in June, even when no usable values exist.
    k=tab('kind',V3).dropna(subset=['ym']).copy()
    k['formation']=k.ym//100+1
    k=k.merge(history[['formation','id','d']],on=['formation','id'])
    k=k[(k.date<k.d)&k.ym.mod(100).eq(12)].sort_values(['date','tm','kind']).drop_duplicates(['id','ym'],keep='last')
    p=p.merge(k[['id','ym','kind']].rename(columns={'ym':'fy','kind':'junekind'}),on=['id','fy'],how='left',validate='m:1')
    modes=['reported','cf_supplement','woo_convention']
    for field in ['kind','kind_prior','kind_annual','junekind']:
        t=a[['kind','corp_code','fs_div','ym','book','total','common','date']+modes].copy()
        t=t.rename(columns={c:(field if c=='kind' else field+'_'+c) for c in t if c not in ('corp_code','fs_div')})
        p=p.merge(t,on=[field,'corp_code','fs_div'],how='left',validate='m:1')
    p=p[p.junekind_book.gt(0)&p.junekind_common.gt(0)&p.junekind_common.eq(p.junekind_total)&(p.junekind_date<p.june)].copy()
    ret=tab('security')[['id','month','tr']]
    p=p.merge(ret,on=['id','month'],validate='1:1')
    checks=[];ports=[]
    for mode in modes:
        p['ann']=p['junekind_'+mode]/p.junekind_book
        p['qtr']=np.where(p.kind_ym.mod(100).eq(12),p['kind_'+mode],p['kind_'+mode]+p['kind_annual_'+mode]-p['kind_prior_'+mode])/p.book
        for mon,g in p.groupby('month'):
            t=g.dropna(subset=['ann','qtr']).copy()
            z=[mode,mon,len(t),t.tr.isna().sum()]
            row=[]
            for key in ['ann','qtr']:
                if len(t)<6:row.extend([0,np.nan]);continue
                lo,hi=t[key].quantile([.3,.7])
                size=t.size_june>t.size_june.median()
                group=size.astype(int)*3+np.where(t[key]<=lo,0,np.where(t[key]>=hi,2,1))
                wt=t.cap/t.groupby(group).cap.transform('sum')
                v=(t.tr*wt).groupby(group).sum().reindex(range(6))
                count=t.groupby(group).size().reindex(range(6),fill_value=0)
                missing=t.tr.isna()&group.isin([0,2,3,5])
                rmw=(v[2]+v[5]-v[0]-v[3])/2 if count.min()>0 and not missing.any() else np.nan
                row.extend([count.min(),rmw])
                ports.append(t[['month','id','junekind','kind','kind_prior','kind_annual','ann','qtr','tr']].assign(mode=mode,metric=key,group=group,weight=wt))
            checks.append(z+row)
    df=pd.DataFrame(checks,columns='mode month n missing min_ann ann min_qtr qtr'.split())
    put(df,'rmw_matched')
    put(pd.concat(ports,ignore_index=True),'rmw_portfolios')
    out=[];deltas=[]
    for mode,v in df.groupby('mode'):
        g=target('strict').merge(v,on='month',how='left',validate='1:1')
        common=g.ann.notna()&g.qtr.notna()
        for dep in ['QD','DDD','P32net','sim32']:
            y=g[dep].where(common).to_numpy()
            print(mode,dep,np.isfinite(y).sum())
            if np.isfinite(y).sum()<24:continue
            parts={}
            for rmw in ['RMW','ann','qtr']:
                X=np.column_stack([np.ones(len(g)),g[['MKT_RF','SMB','HML',rmw,'CMA','WML']].to_numpy()])
                for lag in [3,6,12,24]:
                    r=fit(y,X,lag)
                    if r is None:continue
                    b,s,adj,ok,cond=r
                    if lag==12 and rmw!='RMW':
                        w=X[ok]
                        influence=np.zeros(len(g))
                        influence[ok]=(y[ok]-w@b)*(w@np.linalg.inv(w.T@w)[:,0])
                        parts[rmw]=(b[0],influence)
                    for j,term in enumerate(['const']+F):
                        out.append([mode,dep,rmw,lag,term,ok.sum(),b[j],s[j],b[j]-1.96*s[j],b[j]+1.96*s[j],b[j]/s[j],adj])
            if len(parts)==2:
                dbeta=parts['qtr'][0]-parts['ann'][0]
                z=parts['qtr'][1]-parts['ann'][1]
                n=np.isfinite(y).sum()
                err=np.sqrt(n/(n-7)*(z@z+sum(2*(1-j/13)*(z[j:]@z[:-j]) for j in range(1,13))))
                deltas.append([mode,dep,n,dbeta,dbeta-1.96*err,dbeta+1.96*err])
    put(pd.DataFrame(deltas,columns='mode target n delta lo hi'.split()),'rmw_delta')
    put(pd.DataFrame(out,columns='mode target rmw lag term n coef se lo hi t adj_R2'.split()),'rmw_fit')
if __name__=='__main__':construct()
