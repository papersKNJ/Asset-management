"""Use fixed v3 definitions, keeping prior files immutable."""
from v4base import *
import v3source
v3source.OUT=OUT
v3source.put=put
import v3html,v3panel,v3tr,v3stress,v3analysis,v3diagnostics
def capital(m):
    cols='ISU_CD successor delisted effective delivery listing liquid evidence type'.split()
    x=tab('delisting',V3,converters={c:str for c in cols})
    x['old_basis']=x.basis
    # Verify merger share increases against the first successor quote.
    for co,new,effect,ratio,issue,key in [
        ('003940','145990','20160101',2.1791119,4153184,'20150908000251'),
        ('004200','001880','20200701',.4516274,6873518,'20210909000057'),
        ('152330','344820','20201201',.4756743,7620302,'20201014000824'),
        ('101060','363280','20211228',.0768974,10757653,'20211005001012')]:
        body=flat(INPUT/f'kind/{co}.htm')
        assert f'{ratio:.7f}' in body and f'{issue:,}' in body
        i=x.index[x.id.eq(co)][0];day=x.at[i,'delisted']
        z=m[(m.id==new)&(m.d<=day)].tail(2)
        assert z.d.iloc[-1]==day and z.shares.diff().iloc[-1]==issue and z.volume.iloc[-1]>0
        q=z.iloc[-1]
        x.loc[i,['successor','effective','delivery','listing','liquid','ratio','new_price','new_volume','stock_value','evidence','basis']]=[new,effect,day,day,day,ratio,q.price,q.volume,q.price*ratio,key,'stock_mark']
    for co,new,effect,ratio,inc,key in [
        ('003945','145995','20160101',1.4158270,205390,'20151029000114'),
        ('068875','051915','20170101',.2534945,59879,'20161101000990'),
        ('45014K','002025','20251217',.1808249,84047,'20251217001888'),
        ('007197','213500','20170301',.3753903,3664067,'20170103001125'),
        ('004135','00806K','20181201',1.6072719,3307876,'20181001000971')]:
        s=flat(INPUT/f'kind/{co}.htm')
        assert f'{ratio:.7f}' in s
        i=x.index[x.id.eq(co)][0];day=x.at[i,'delisted']
        z=m[(m.id==new)&(m.d<=day)].tail(2)
        q=z.iloc[-1]
        assert q.d==day and q.volume>0
        if co=='004135':
            assert len(z)==1 and q.shares==inc
            final=flat(INPUT/'kind/004135_final.htm')
            assert '3,307,876' in final and '2018년12월19일' in final
        else:
            assert z.shares.diff().iloc[-1]==inc
            if co!='007197':assert f'{inc:,}' in s
            else:assert '전환우선주(2우B)' in s and '한솔제지주식회사보통주식' in s
        x.loc[i,['successor','effective','delivery','listing','liquid','ratio','new_price','new_volume','stock_value','evidence','basis']]=[new,effect,day,day,day,ratio,q.price,q.volume,q.price*ratio,key,'stock_mark']
    for co in ['002300','138250']:
        i=x.index[x.id.eq(co)][0]
        t=x.loc[i]
        assert t.delivery==t.listing==t.delisted==t.liquid
        q,=[r for r in json.loads((INPUT/f'kosdaq/{t.liquid}.json').read_bytes())['OutBlock_1'] if r['ISU_SRT_CD']==t.successor]
        px,vol=[int(q[k].replace(',','')) for k in ['TDD_CLSPRC','ACC_TRDVOL']]
        assert q['MKT_NM']=='KOSDAQ' and min(px,vol,t.ratio)>0
        x.loc[i,['new_price','new_volume','stock_value','evidence','basis']]=[px,vol,px*t.ratio,'KRX KSQ '+t.liquid,'stock_mark']
    put(x,'delisting')
    changes=x[x.basis.ne(x.old_basis)]
    put(changes,'new_exits')
    print(changes[['id','name','successor','liquid','ratio','new_price','stock_value']].to_string(index=False))
def originals(reg):
    v3html.INPUT=INPUT
    z=v3html.originals(reg)
    a=tab('first_values',V3,converters={k:str for k in ['kind','key','ym']})
    return pd.concat([a,z[~z.kind.isin(a.kind)]],ignore_index=True)
def panels(m):
    reg=tab('kind',V3,converters={'kind':str,'ym':str})
    v3panel.originals=originals
    values=v3panel.numbers(reg)
    prior=tab('versions_linked',V3,converters={'kind':str})
    inc=values[~values.kind.isin(prior.kind)]
    assert inc.raw_html.all() and not inc.revised.any()
    put(inc,'increment')
    v3panel.assemble(reg,values,m,v3panel.sectors(m))
    p=tab('panel')
    keys=set(inc.kind.astype('int64'))
    p['new_document']=p[['kind','kind_prior','kind_annual']].isin(keys).any(axis=1)|(p.bridge&p.kind_last.isin(keys))
    put(p[p.new_document],'affected')
    old=tab('panel',V3)
    k=['spec','month','id']
    c=p[k+['P2','P3','new_document']].merge(old[k+['P2','P3']],how='outer',on=k,suffixes=('','_old'),indicator=True,validate='1:1')
    c['add']=c._merge.eq('left_only')
    c['removed']=c._merge.eq('right_only')
    c['change']=.5*(c.P3.fillna(0)-c.P3_old.fillna(0)).abs()
    put(c.groupby(['spec','month']).agg(direct_effect=('new_document','sum'),added=('add','sum'),removed=('removed','sum'),changed_weight=('change','sum')).reset_index(),'revision_effect')
def income(m):
    import shutil
    shutil.copyfile(V3/'certificates.csv',OUT/'certificates.csv')
    x,e=v3tr.resolve(m)
    b=[]
    for co,day,a,c,phrase in [
        ('071970','20171227','20180402008256','20190401009027','2013년사업연도부터현금배당을실시할수없었습니다'),
        ('012170','20191227','20200330024256','20210319003785','6.배당에관한사항등-해당사항없음')]:
        first,follow=[flat(INPUT/f'viewer/{key}.htm') for key in [a,c]]
        assert phrase in follow
        if co=='012170':assert phrase in first
        assert all('현금배당금총액(백만원)---주식배당금총액(백만원)---' in s for s in (first,follow))
        idx=(e.id==co)&(e.d==day)
        t=e.loc[idx].iloc[0]
        assert idx.sum()==1 and t.unresolved and t.prev==t.base and t.factor==1
        e.loc[idx,['unresolved','issue']]=[False,'annual_nil']
        k=(x.id==co)&(x.month==t.month)
        assert x.loc[k,'bad'].iloc[0]==1 and np.isfinite(x.loc[k,'ret_px'].iloc[0])
        x.loc[k,['bad','ok']]=[0,True]
        x.loc[k,'tr']=(1+x.loc[k,'ret_px'])*x.loc[k,'adj']-1
        b.append([co,t.month,day,a,c,x.loc[k,'tr'].iloc[0]])
    put(pd.DataFrame(b,columns='id month d first follow tr'.split()),'nil')
    moved=[]
    for co,day,ex,rec,amount,factor,key,term in [
        ('007690','20241227','20250307','20250310',600,1.03,'20250306003077','결산배당기준일은2025년3월10일'),
        ('214320','20231227','20240329','20240401',950,1.,'20240320006902','보통주1주당950원')]:
        assert term in flat(INPUT/f'viewer/{key}.htm')
        obs=tab('ksd_events',OLD)
        assert len(obs[(obs.id==co)&obs.record.eq(rec)&obs.cash.eq(amount)&obs.ex.eq(ex)])==1
        assert len(e[e.id.eq(co)&e.d.eq(ex)&e.credit.eq(amount)&e.factor.eq(factor)&~e.unresolved])==1
        idx=(e.id==co)&(e.d==day)
        t=e.loc[idx].iloc[0]
        assert idx.sum()==1 and t.unresolved and t.prev==t.base and t.factor==1
        k=(x.id==co)&(x.month==t.month)
        assert x.loc[k,'bad'].iloc[0]==1
        e.loc[idx,['unresolved','issue']]=[False,'confirmed_later_record']
        x.loc[k,['bad','ok']]=[0,True]
        x.loc[k,'tr']=(1+x.loc[k,'ret_px'])*x.loc[k,'adj']-1
        moved.append([co,day,ex,rec,amount,factor,key])
    put(pd.DataFrame(moved,columns='id deferred ex record cash factor key'.split()),'moved')
    put(e[['id','d','month','name','price','prev','base','credit','factor','delivery','adjustment','issue','unresolved','RGT_RACD','kind']],'event_check')
    put(x[['id','month','ret_px','tr','ok','cash_n','bad','zero','start','end']],'security')
    v3tr.portfolios(x,e,m)
if __name__=='__main__':
    m=market()
    capital(m)
    panels(m)
    income(m)
    v3stress.simulate()
    v3analysis.inference()
    v3analysis.outcomes()
    v3diagnostics.timing()
    v3diagnostics.bounds()
    v3diagnostics.inventory()
    v3diagnostics.paired_gross()
