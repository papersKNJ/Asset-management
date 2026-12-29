"""Before 2017-06 only the prior annual asset balance is needed for FY2016 TTM."""
from v4base import *
from portfolio import weights,P,B
from v3rights import universe
def build():
    reg=tab('kind',V3)
    a=tab('versions_linked')
    f=read(PRO/'filings.csv').query("year==2015 and q==4 and assets>0").copy()
    old=reg[reg.ym.eq(201512)].drop_duplicates(['id','date'],keep=False)
    f=f.merge(old[['id','kind','date','cfs']],on=['id','date'])
    f=f[~f.cfs|f.fs_div.eq('CFS')].drop_duplicates(['kind','fs_div'],keep=False)
    put(f[['id','corp_code','kind','rcept_no','date','assets','fs_div']],'prior_2015')
    m=market()
    adv=m.pivot(index='d',columns='id',values='value').rolling(60).mean()
    calendar=universe()
    out=[];early=[];hist=[]
    for mon,cut,T,end in [('2017-04','20170330','20170331','20170428'),('2017-05','20170427','20170428','20170531')]:
        k=pd.DataFrame(json.loads((INPUT/f'sector/{cut}.json').read_bytes())['block1'])
        k=k.rename(columns={'ISU_SRT_CD':'id','IDX_IND_NM':'industry'})
        z=m[m.d.eq(cut)].merge(k,on='id',validate='1:1')
        assert len(z)==len(k) and (z.price==z.TDD_CLSPRC.str.replace(',','').astype(float)).all() and (z.cap==z.MKTCAP.str.replace(',','').astype(float)).all()
        hist.append(z[['id','d','industry','name','cap','price']])
        z['adv']=z.id.map(adv.loc[cut])
        z=z[(z.adv>0)&(z.volume>0)&(z.price>0)&(z.cap>0)&~z.industry.isin(['기타금융','은행','보험','증권'])&~z.name.str.contains('스팩|리츠|투자회사|인프라펀드')]
        pub=reg[(reg.date<cut)&reg.ym.notna()].sort_values(['ym','date','tm','kind'])
        latest=pub.drop_duplicates('id',keep='last')
        x=z.merge(latest.loc[latest.ym.eq(201612),['id','kind']],on='id',validate='1:1').merge(a,on=['id','kind'],validate='1:1')
        p=pub[pub.ym.eq(201512)].drop_duplicates('id',keep='last')[['kind','revised']]
        p=p.merge(f,on='kind')[['id','corp_code','fs_div','assets','date','kind','revised']].rename(columns={'assets':'assets_prior','date':'date_prior','kind':'kind_prior','revised':'prior_revised'})
        x=x.merge(p,on=['id','corp_code','fs_div'],validate='1:1')
        x=x[x.op.notna()&x.book.gt(0)&x.assets.gt(0)&x.common.gt(0)&x.common.eq(x.total)].copy()
        x['profit']=x.op/((x.assets+x.assets_prior)/2)
        x['month']=mon;x['T']=T;x['cutoff']=cut;x['sector']=x.industry
        x['H']=int(read(PRO/'signal.csv').set_index('month').at[mon,'H'])
        x['available']=x[['date','date_prior']].max(axis=1)
        x['originals']=~x.revised&~x.prior_revised
        for spec in ['strict','first']:
            y=x[x.originals] if spec=='first' else x
            y=y.sort_values(['adv','id']).iloc[len(y)//5:]
            n=y.sector.value_counts().max()
            out.append([mon,spec,len(x),len(y),n])
            if len(y) and n>=20:
                y=weights(y,x.H.iloc[0])
                y['spec']=spec
                early.append(y)
    put(pd.DataFrame(out,columns='month spec direct liquid max_industry'.split()),'early_counts')
    put(pd.concat(hist),'early_sector')
    p=pd.concat(early)
    put(p[['spec','month','cutoff','T','id','name','industry','H','date','date_prior','kind','kind_prior','corp_code','fs_div','book','assets','assets_prior','op','profit','bm','adv','cap','w','basket']+P],'early_panel')
    v=tab('security_month',OLD)
    h=p[p.w.gt(0)].merge(v[['month','id','reconciled','start','end','zero']],on=['id','month'],validate='m:1',suffixes=('','_close'))
    e=tab('event_ledger',OLD)
    ev=e[e.d.between('20170501','20170531')&e.id.isin(h.id)]
    put(ev,'early_events')
    put(calendar[calendar.id.isin(h.id)&calendar.d.between('20170501','20170531')],'early_ksd')
    put(h[['month','spec','H','T','id','name','basket','w','reconciled','start','end_close','zero']+P],'early_held')
    print(out,h.groupby('spec').reconciled.agg(['size','count']))
    print(h[h.reconciled.isna()][['id','name','spec']])
if __name__=='__main__':build()
