from v2data import *
from portfolio import point_in_time,weights,P,B
from study import vintage
def accounts():
    f=read(PRO/'filings.csv')
    s=read(OUT/'shares.csv').rename(columns={'end':'confirmed_end'})
    reg=read(OUT/'registry.csv',converters={'ym':str})
    reg=reg[reg.source.str.contains('_A00')].rename(columns={'date':'public'})
    key=['corp_code','rcept_no']
    x=f.merge(s,on=key,how='left',validate='m:1').merge(reg[key+['ym','public','revised']],on=key,how='left',validate='m:1')
    expected=(x.year*100+x.q*3).astype(str)
    assert not ((x.end.notna())&(x.confirmed_end.notna())&(x.end!=x.confirmed_end)).any()
    x['end']=pd.to_datetime(x.confirmed_end.fillna(x.end))
    # The filing's own period, never its receipt date, establishes accounting time.
    x['registry_ok']=x.ym.eq(expected)
    x['date']=x.public.fillna(x.date)
    x['valid']=x.end.dt.strftime('%Y%m').eq(expected)&x.end.dt.is_month_end&(x.date>x.end.dt.strftime('%Y%m%d'))&(x.ym.isna()|x.registry_ok)
    x['direct_new']=x.confirmed_end.notna()&x.stlm_dt.isna()
    conflict=pd.Series(False,index=x.index)
    for k in ['common','total']:
        conflict|=x[k].notna()&x[k+'_n'].notna()&x[k].ne(x[k+'_n'])
        x[k+'_n']=x[k].where(x.confirmed_end.notna(),x[k+'_n'])
    x['conflict']=conflict
    x['declared']=x.common_n.gt(0)&x.total_n.eq(x.common_n)&~conflict
    x['blank']=x.total_n.isna()&x.common_n.isna()&~conflict
    x['date_adjusted']=x.rcept_no.str[:8]!=x.date
    x['period']=4*x.year+x.q
    r=x.drop_duplicates(key)
    put(r[r.registry_ok].groupby(['year','q']).agg(reports=('rcept_no','size'),fixed=('direct_new','sum'),date_shift=('date_adjusted','sum'),declared=('declared','sum'),blank=('blank','sum'),conflicts=('conflict','sum')).reset_index(),'quarters')
    print('conflicts',conflict.sum(),'period mismatch',len(x[x.ym.notna()&~x.registry_ok]))
    x=x[x.valid&(x.n_op<=1)].copy()
    kk=['id','corp_code','period']
    x=x.drop_duplicates(kk+['fs_div'],keep=False)
    # Connections and separate ledgers are never spliced.
    has_cfs=x.fs_div.eq('CFS').groupby([x[k] for k in kk]).transform('max')
    x=x[x.fs_div.eq('CFS')|~has_cfs].copy()
    assert not x.duplicated(kk).any()
    p=x[kk+['fs_div','assets','op','date','rcept_no','registry_ok','direct_new','revised']].copy()
    p.period+=4
    a=x.merge(p,on=kk+['fs_div'],suffixes=('','_prev'),validate='1:1')
    annual=p[p.period%4==0].copy()
    annual['year']=annual.period//4-1
    annual=annual.drop(columns=['period','assets'])
    a=a.merge(annual,on=['id','corp_code','fs_div','year'],suffixes=('','_annual'),validate='m:1')
    a['ttm']=np.where(a.q==4,a.op,a.op+a.op_annual-a.op_prev)
    a['avg_assets']=(a.assets+a.assets_prev)/2
    a['profit']=a.ttm/a.avg_assets
    a['available_after']=a[['date','date_prev','date_annual']].max(axis=1)
    a['all_registry']=a.registry_ok&a.registry_ok_prev&a.registry_ok_annual
    a['any_revision']=a[['revised','revised_prev','revised_annual']].max(axis=1)
    a['fixed_input']=a.direct_new|a.direct_new_prev|a.direct_new_annual
    # Only adjacent quarters. No extension past 1 quarter or across security types.
    prior=x[kk+['declared','common_n','end','date','rcept_no','registry_ok']].copy()
    prior.period+=1
    a=a.merge(prior,on=kk,how='left',suffixes=('','_shares'),validate='1:1')
    a=a.dropna(subset=['ttm','book','assets','assets_prev','profit'])
    a=a[(a.assets>0)&(a.assets_prev>0)].copy()
    a['can_bridge']=a.q.isin([1,3])&a.blank&a.declared_shares.eq(True)&a.date_shares.lt(a.date)
    put(a,'accounts_fixed')
    return a,reg
def selection(a,reg,m):
    from study import vintage
    prices=m.pivot(index='d',columns='id',values='shares')
    adv=m.pivot(index='d',columns='id',values='value').rolling(60).mean()
    ds=prices.index.tolist()
    ends=[d for i,d in enumerate(ds) if i==len(ds)-1 or ds[i+1][:6]!=d[:6]]
    sig=read(PRO/'signal.csv').set_index('month')
    old=read(PRO/'coverage.csv').set_index(['spec','month'])
    prev=read(PRO/'panel_price.csv')
    out=[];panels=[];waterfall=[]
    for i,t in enumerate(ends):
        if t<'20170501':continue
        cut=ds[ds.index(t)-1]
        month=str(pd.Period(t[:6],freq='M')+1)
        h=int(sig.loc[month,'H'])
        stocks=m.loc[m.d.eq(cut),['id','name','cap','price','shares','volume']].copy()
        stocks['adv']=stocks.id.map(adv.loc[cut])
        x=stocks.merge(point_in_time(a,cut),on='id',validate='1:1',how='left')
        x['bridge']=False
        for obs,g in x[x.can_bridge.eq(True)].groupby('end_shares'):
            # From previous share statement period end through information cutoff, inclusive.
            start=prices.index.searchsorted(obs.strftime('%Y%m%d'),side='right')-1
            if start<0:continue
            n=prices.loc[ds[start]:cut,g.id].T.to_numpy()
            x.loc[g.index,'bridge']=(n==g.common_n_shares.to_numpy()[:,None]).all(1)
        latest=reg[(reg.date.astype(str)<cut) if 'date' in reg else (reg.public<cut)]
        latest=latest[latest.ym.str.endswith(('03','06','09','12'),na=False)]
        latest=latest.sort_values(['ym','public','rcept_no']).drop_duplicates('corp_code',keep='last')
        x['latest_ym']=x.corp_code.map(latest.set_index('corp_code').ym)
        x['stale']=x.latest_ym.gt(x.end.dt.strftime('%Y%m'))
        if cut>='20260701':
            versions=reg[(reg.public<cut)&~reg.title.str.startswith('[첨부')].sort_values(['public','rcept_no']).drop_duplicates(['corp_code','ym'],keep='last')
            ok=set(versions.rcept_no)
            x['versions_ok']=x.rcept_no.isin(ok)&x.rcept_no_prev.isin(ok)&x.rcept_no_annual.isin(ok)&(~x.bridge|x.rcept_no_shares.isin(ok))
        else:x['versions_ok']=False
        x['basic']=(x.book>0)&(x.cap>0)&(x.volume>0)&(x.adv>0)&(x.price>0)&~x.name.str.contains('스팩|리츠|투자회사|인프라펀드|금융|증권|손해보험|생명보험|은행|캐피탈|화재보험')
        x['month']=month
        x['cutoff']=cut
        x['T']=t
        x['H']=h
        x['next']=ends[i+1] if i+1<len(ends) else ''
        x['reason']=np.select([x.rcept_no.isna(),~x.basic,x.declared.eq(True),x.bridge,x.blank.eq(True)],['no_ttm','other_filter','direct','bridge','unverified_count'],default='other_class')
        if t>='20250101':waterfall.append(x[['month','cutoff','id','corp_code','name','cap','end','date','rcept_no','rcept_no_shares','declared','bridge','basic','reason','stale','fixed_input','all_registry']])
        v=vintage(cut)
        for spec in ['pool','sector']:
            if spec=='sector' and v is None:continue
            baseline=old.loc[(spec,month)]
            baseids=set(prev.loc[(prev.month==month)&(prev.spec==spec),'id'])
            for variant in ['B','C','D','E','F']:
                if variant in ['D','E','F'] and spec=='pool':continue
                mask=x.basic&(x.declared.eq(True)|(x.bridge&(variant not in ['B','F'])))
                if variant in ['D','E','F']:
                    mask &= x.all_registry.eq(True)&~x.stale&(~x.bridge|x.registry_ok_shares.eq(True))&x.versions_ok
                    if variant=='E':mask &= x.any_revision.eq(0)&(~x.bridge|~x.rcept_no_shares.isin(reg.loc[reg.revised.eq(1),'rcept_no']))
                z=x[mask].copy()
                if spec=='pool':z['sector']='pool'
                else:
                    z=z.merge(v,on='id',validate='1:1')
                    z.loc[z.업종.str.contains('운송장비 제조',na=False),'sector']='제조'
                    z.loc[z.업종.str.contains('운송장비 임대',na=False),'sector']='임대'
                    z=z[~z.sector.isin(['금융',''])&(z.결산월=='12월')]
                n=len(z)
                z=z.sort_values(['adv','id']).iloc[n//5:]
                if len(z)<20:continue
                w=weights(z,h)
                w['spec']=spec
                w['variant']=variant
                assert (w.available_after<cut).all()
                out.append(dict(month=month,spec=spec,variant=variant,H=h,cutoff=cut,krx=len(stocks),prior_ttm=baseline.accounts,ttm=x.rcept_no.count(),before=baseline.eligible,after=len(w),added=len(set(w.id)-baseids),lost=len(baseids-set(w.id)),bridge=int(w.bridge.sum()),annual_or_other_fix=int(w.fixed_input.sum()),verified=int(w.all_registry.sum()),stale=int(w.stale.sum()),sectors=w.sector.nunique(),holdings=(w.w>0).sum(),old_cover=baseline.eligible_cap_share,new_cover=w.cap.sum()/stocks.cap.sum(),largest=w.eligible_w.max(),maxP3=w.P3.max(),pre_adv=n))
                panels.append(w)
    put(pd.concat(waterfall,ignore_index=True),'exclusions')
    q=pd.DataFrame(out)
    put(q,'coverage')
    print(q.query("month in ['2026-06','2026-08','2026-12']").to_string(index=False))
    full=pd.concat(panels,ignore_index=True)
    put(full[['spec','variant','month','id','name','corp_code','rcept_no','T','cutoff','next','end','available_after','date','date_prev','date_annual','rcept_no_prev','rcept_no_annual','fs_div','bridge','stale','all_registry','any_revision','versions_ok','rcept_no_shares','vintage','업종','sector','H','cap','adv','book','ttm','avg_assets','profit','bm','value_group','basket','eligible_w','w']+P],'panel')
    return full
if __name__=='__main__':
    a,r=accounts()
    selection(a,r,market())
