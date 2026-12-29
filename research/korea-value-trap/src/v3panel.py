from v3source import *
from portfolio import weights,P
from v3html import originals
def sectors(m):
    k=pd.concat([pd.DataFrame(json.loads(f.read_bytes())['block1']).assign(d=f.stem) for f in sorted((INPUT/'sector').glob('*.json'))],ignore_index=True)
    k=k.rename(columns=dict(ISU_SRT_CD='id',IDX_IND_NM='industry',ISU_ABBRV='label'))
    for col in ['TDD_CLSPRC','MKTCAP']:k[col]=pd.to_numeric(k[col].str.replace(',',''),errors='coerce')
    x=k[['d','id','industry','label','TDD_CLSPRC','MKTCAP']].merge(m[m.d.isin(k.d.unique())],on=['d','id'],how='outer',validate='1:1',indicator=True)
    x['match']=x.price.eq(x.TDD_CLSPRC)&x.cap.eq(x.MKTCAP)
    x=x.sort_values(['id','d'])
    before=x.groupby('id').industry.shift()
    x['change']=before.notna()&x.industry.ne(before)
    print('industry',len(x),x['match'].sum(),x.change.sum(),x[x.change].id.nunique())
    put(x[['id','d','label','name','industry','price','cap','match','change','_merge']],'sector_history')
    put(x[x.change][['id','d','name','industry']],'sector_changes')
    assert x.d.nunique()==115
    return x[x.match&x.industry.notna()].copy()
def numbers(reg):
    key=['corp_code','rcept_no']
    f=read(PRO/'filings.csv')
    s=read(OLD/'shares.csv').rename(columns={'end':'verified'})
    r=read(OLD/'registry.csv').rename(columns={'date':'official'})
    f=f.merge(s,on=key,how='left',validate='m:1').merge(r[key+['official']],on=key,how='left',validate='m:1')
    f['date']=f.official.fillna(f.date)
    f['ym']=(f.year*100+f.q*3).astype(str)
    f['end']=pd.to_datetime(f.verified.fillna(f.end))
    for col in ['common','total']:f[col]=f[col].where(f.verified.notna(),f[col+'_n'])
    f=f[(f.n_op<=1)&f.end.dt.is_month_end&f.end.dt.strftime('%Y%m').eq(f.ym)]
    f=f.sort_values('fs_div').drop_duplicates(['id','corp_code','ym','rcept_no'])
    k=['id','ym']
    t=reg.drop_duplicates(k+['date'],keep=False)
    x=f.merge(t[k+['date','kind','revised','cfs']],on=k+['date'],validate='m:1')
    # KIND does not consistently display the consolidated flag for interim reports.
    x=x[~x.cfs|x.fs_div.eq('CFS')].copy()
    x=x.drop_duplicates('kind',keep=False)
    x['raw_html']=False
    original=originals(reg)
    o=original.merge(reg[['kind','cfs','revised']],on='kind',validate='m:1')
    o=o[(~o.cfs|o.fs_div.eq('CFS'))&~o.revised].sort_values('fs_div').drop_duplicates('kind').copy()
    o['end']=pd.to_datetime(o.ym+'01')+pd.offsets.MonthEnd()
    o['raw_html']=True
    # DART ID is separate from the KIND receipt ID. No guessed DART number for a restored copy.
    o['rcept_no']=''
    codes=f[['id','corp_code']].drop_duplicates().drop_duplicates('id',keep=False)
    o=o.merge(codes,on='id',validate='m:1')
    o=o[~o.kind.isin(x.kind)]
    cols='id corp_code ym date kind rcept_no end fs_div assets op book total common revised raw_html'.split()
    x=pd.concat([x[cols],o[cols]],ignore_index=True)
    assert not x.kind.duplicated().any()
    x=x[x.end.dt.strftime('%Y%m%d')<x.date].copy()
    put(x,'versions_linked')
    print('financial linkage',len(x),x.groupby(['raw_html','revised']).size().to_dict())
    return x
def assemble(reg,values,m,sec):
    reg=reg[reg.ym.str.endswith(('03','06','09','12'))].copy()
    reg['period']=reg.ym.str[:4].astype(int)*4+reg.ym.str[-2:].astype(int)//3
    reg=reg.sort_values(['date','tm','kind'])
    sheets=reg[['id','ym','kind','date','tm','period','revised']].merge(values.drop(columns=['id','ym','date','revised']),how='left',on='kind',validate='1:1')
    sheets['has']=sheets.corp_code.notna()
    sheets['original']=~sheets.revised
    put(sheets.groupby(sheets.date.str[:4]).agg(n=('kind','size'),linked=('has','sum'),first=('original','sum'),revised=('revised','sum'),restored=('raw_html','sum')).reset_index(),'links_year')
    ds=m.d.unique()
    size=m.pivot(index='d',columns='id',values='shares')
    adv=m.pivot(index='d',columns='id',values='value').rolling(60).mean()
    turns=read(PRO/'coverage.csv').query("spec=='pool'").merge(read(PRO/'signal.csv')[['month','H']],on='month')
    missing=[];panel=[];counts=[];legs=[];small=[]
    for u in turns.itertuples():
        cut=u.cutoff
        z=sec[sec.d.eq(cut)].copy()
        z['adv']=z.id.map(adv.loc[cut])
        z=z[(z.adv>0)&(z.volume>0)&(z.price>0)&(z.cap>0)&~z.industry.isin(['기타금융','은행','보험','증권'])&~z.name.str.contains('스팩|리츠|투자회사|인프라펀드')]
        n=len(z)
        # Most recent financial period first. Never fill a missing latest report from an older quarter.
        a=sheets[(sheets.date<cut)&sheets.id.isin(z.id)]
        a=a.drop_duplicates(['id','period'],keep='last')
        latest=a.sort_values('period').drop_duplicates('id',keep='last')
        x=z.merge(latest,on='id',validate='1:1')
        x['prior']=x.period-4
        x['annual']=(x.period-1)//4*4
        x['last']=x.period-1
        for key in ['prior','annual','last']:
            cols='id period corp_code kind date revised raw_html fs_div assets op common total end'.split()
            t=a[cols].rename(columns={c:c+'_'+key for c in cols if c!='id'})
            x=x.merge(t,left_on=['id',key],right_on=['id','period_'+key],how='left',validate='1:1')
        x=x.copy()
        x['consistent']=x.corp_code.eq(x.corp_code_prior)&x.corp_code.eq(x.corp_code_annual)&x.fs_div.eq(x.fs_div_prior)&x.fs_div.eq(x.fs_div_annual)
        x['ttm']=np.where(x.period%4==0,x.op,x.op+x.op_annual-x.op_prior)
        x['avg_assets']=(x.assets+x.assets_prior)/2
        x['profit']=x.ttm/x.avg_assets
        x['valid']=x.consistent&x.ttm.notna()&x.book.gt(0)&x.assets.gt(0)&x.assets_prior.gt(0)&x.end.ge(pd.Timestamp(cut)-pd.DateOffset(months=6))
        x['direct']=x.common.gt(0)&x.total.eq(x.common)
        x['bridge']=False
        can=x.valid&x.period.mod(4).isin([1,3])&x.common.isna()&x.total.isna()&x.corp_code.eq(x.corp_code_last)&x.date_last.lt(x.date)&x.common_last.gt(0)&x.total_last.eq(x.common_last)
        for e,g in x[can].groupby('end_last'):
            start=size.index.searchsorted(e.strftime('%Y%m%d'),side='right')-1
            x.loc[g.index,'bridge']=(size.loc[ds[start]:cut,g.id].T.to_numpy()==g.common_last.to_numpy()[:,None]).all(1)
        x['originals']=~(x.revised|x.revised_prior.eq(True)|x.revised_annual.eq(True)|(x.bridge&x.revised_last.eq(True)))
        x['restored']=x.raw_html.eq(True)|x.raw_html_prior.eq(True)|x.raw_html_annual.eq(True)|(x.bridge&x.raw_html_last.eq(True))
        x['available']=x[['date','date_prior','date_annual']].max(axis=1)
        x['month']=u.month
        x['T']=u.T
        x['cutoff']=cut
        x['H']=u.H
        legs.append(x[['month','id','kind','kind_prior','kind_annual','kind_last','valid','direct','bridge','originals','restored']])
        missing.append([u.month,n,len(latest),len(x),x.valid.sum(),(x.valid&x.direct).sum(),(x.valid&x.bridge).sum()])
        x=x[x.valid&(x.direct|x.bridge)].copy()
        assert not x.id.duplicated().any() and (x.available<cut).all()
        for spec,mask in [('strict',x.direct),('expanded',x.direct|x.bridge),('first',x.originals),('broad',x.direct|x.bridge)]:
            y=x[mask].sort_values(['adv','id']).copy()
            y['sector']=y.industry
            if spec=='broad':
                y.loc[y.industry.isin('화학 전기·전자 운송장비·부품 금속 기계·장비 섬유·의류 음식료·담배 제약 종이·목재 기타제조 비금속 의료·정밀기기'.split()),'sector']='제조'
                y.loc[y.industry.isin(['IT 서비스','통신']),'sector']='정보통신'
            n0=len(y)
            y=y.iloc[n0//5:]
            if y.empty or y.sector.value_counts().max()<20:
                counts.append([u.month,spec,u.H,n0,len(y),0,0,0,0,0,0,0,0]);continue
            w=weights(y,u.H)
            w['spec']=spec
            counts.append([u.month,spec,u.H,n0,len(y),len(w),w.sector.nunique(),(w.w>0).sum(),w.bridge.sum(),w.restored.sum(),w.originals.sum(),w.cap.sum()/sec[sec.d.eq(cut)].cap.sum(),w.P3.max()])
            panel.append(w)
    put(pd.DataFrame(missing,columns='month nonfin report legs valid direct bridge'.split()),'funnel')
    put(pd.concat(legs),'legs')
    c=pd.DataFrame(counts,columns='month spec H start post_adv eligible sectors holdings bridge restored first cap_share maxP3'.split())
    put(c,'coverage')
    print(c.groupby('spec').agg(n=('month','size'),min=('eligible','min'),mean=('eligible','mean'),restored=('restored','sum'),sectors=('sectors','mean')))
    p=pd.concat(panel,ignore_index=True)
    keep='month spec T cutoff H id name corp_code kind date kind_prior date_prior kind_annual date_annual kind_last date_last available end fs_div originals restored direct bridge industry sector cap adv price book ttm avg_assets profit bm value_group basket eligible_w w'.split()
    put(p[keep+P],'panel')
if __name__=='__main__':
    reg=read(OUT/'kind.csv',converters={'kind':str,'ym':str})
    m=market()
    assemble(reg,numbers(reg),m,sectors(m))
