from v5base import *
from v3analysis import hac
def doc(no):return flat(INPUT/f'reports/{no}.htm')
def exits(m):
    a=tab('delisting',PRE,converters={'delisted':str,'successor':str,'liquid':str})
    a['v4']=a.basis
    changes=['20151123000073','20170925000272','20170425000682','20170511000767','20180508000471','20190507000135','20200403000465','20240423000108','20250814000214','20261105000166']
    cash={'008000':('20180226000698','20180313001387',20000),'002250':('20190424000387','20190517000319',29000),'027390':('20200303000646','20200410000312',23256)}
    docs={p.stem:doc(p.stem) for p in (INPUT/'reports').glob('*.htm')}
    mask=a.basis.eq('unknown')&a.DELIST_RSN_DSC.str.contains('존속기간')&~a.id.str.endswith('0')
    for i,t in a[mask|a.id.isin(cash)].iterrows():
        if t.id in cash:
            u,v,amt=cash[t.id]
            assert f'주당{amt:,}원' in docs[u] and '주식교환' in docs[v] and '상장폐지' in docs[v]
            a.loc[i,['basis','stated_cash','evidence']]=['cash_terms',amt,u+' '+v]
            continue
        n=int(t.LIST_SHRS.replace(',',''))
        (no,)= [k for k in changes if f'보통주{n:,}주' in docs[k]]
        (other,)=[k for k,s in docs.items() if 'A'+t.id in s and '상장폐지' in s and '보통주로' in s and '전환' in s]
        co=t.id[:5]+'0'
        p=m[m.id.eq(co)].sort_values('d')
        v=p[p.d.eq(t.delisted)].iloc[0]
        delta=v.shares-p[p.d.lt(v.d)].iloc[-1].shares
        block=a[mask&a.delisted.eq(v.d)&a.id.str.startswith(co[:5])].LIST_SHRS.str.replace(',','').astype(int).sum()
        if co=='003410':
            assert '보통주5,175,174주' in docs[no]
            block+=5175174
        assert delta==block and v.volume>0 and v.price>0
        a.loc[i,['basis','successor','ratio','liquid','new_price','new_volume','stock_value','evidence']]=['stock_mark',co,1.,v.d,v.price,v.volume,v.price,other+' '+no]
        a.loc[i,'common_change']=delta
    put(a,'delisting')
    put(a[a.basis.ne(a.v4)],'new_exits')
    print(a.basis.value_counts())
def rights(m):
    terms=[
    ('012170','20210927',1450,.2676782005,20210924000078,20210924000079),
    ('004710','20190524',5000,.3735260254,20190522000674,20190523000033),
    ('000040','20200213',610,.9355106079,20200212000247,20200224000927),
    ('005950','20200624',7130,.53694029,20200622000569,20200622000570),
    ('025620','20210621',1370,.4940037022,20210618000089,20210618000200),
    ('005010','20221020',3965,.3795797573,20221019000004,20221019000023),
    ('011170','20221214',143000,.2000562099,20221213000078,20221213000059),
    ('034220','20240125',10070,.3178939325,20240124000001,20240124000002),
    ('003060','20240513',927,1.0001924539,20240510000226,20240510000227)]
    ev=tab('event_check',LONG)
    sales=tab('right_sales',LONG)
    rows=[]
    for co,d,k,r,p,u in terms:
        t=ev[(ev.d==d)&(ev.id==co)].iloc[0]
        if co=='012170':
            assert '상장일:2021-10-19' in doc(20211014000109)
            x=next(i for i in json.loads((INPUT/'cert/20211019.json').read_text('utf8'))['block1'] if i['ISU_SRT_CD']=='0121701B')
            quoted='20211019';price=int(x['TDD_CLSPRC'].replace(',',''));volume=int(x['ACC_TRDVOL'].replace(',',''))
        elif co=='004710':
            x=next(i for i in json.loads((R4/'cert/20190613.json').read_text('utf8'))['block1'] if i['ISU_SRT_CD']=='00471019')
            quoted='20190613';price=int(x['TDD_CLSPRC'].replace(',',''));volume=int(x['ACC_TRDVOL'].replace(',',''))
        else:
            x=sales[(sales.id==co)&(sales.d==d)].iloc[0]
            assert abs(x.ratio-r)<.000051
            quoted=str(x.quoted);price=x.TDD_CLSPRC;volume=x.ACC_TRDVOL
        assert f'{k:,}' in doc(p) and str(r) in doc(u) and t.unresolved
        grant=r*(.25 if co=='000040' else 1)
        path=m[(m.id==co)&(m.d>=d)&(m.d<quoted)]
        for month,g in path.groupby(path.d.str[:6]):
            if month==quoted[:6]:continue
            last=g.sort_values('d').iloc[-1]
            assert max(str(p),str(u))[:8]<last.d<quoted and last.d==m[m.d.str.startswith(month)].d.max()
            rows.append([co,t['name'],d,last.d,k,r,grant,p,u,last.price,max(last.price-k,0),(t.prev-t.base)/grant if co!='000040' else np.nan,quoted,price,volume])
    z=pd.DataFrame(rows,columns='id name ex d prelim ratio grant price_doc ratio_doc close intrinsic ex_reference quoted sale volume'.split())
    put(z,'rights')
    b=tab('claims',PRE).drop(columns=['grant','quoted']).merge(z.drop_duplicates('id'),on=['id','ex','close'],validate='1:1')
    assert len(b)==6
    h=tab('held',LONG).query("spec=='strict'").merge(b[['id','month','core','grant','entry','close','intrinsic','ex_reference']],how='left',on=['id','month'],validate='1:1')
    rows=[];stats=[]
    for label,mark in [('low',np.where(h.P3.ge(h.P2),0,h.close)),('high',np.where(h.P3.ge(h.P2),h.close,0)),('intrinsic',h.intrinsic),('ex_reference',h.ex_reference.fillna(h.intrinsic))]:
        h['filled']=h.tr.fillna(h.core+mark*h.grant/h.entry)
        assert h.filled.notna().all()
        prev=None
        for mon,g in h.groupby('month'):
            g=g.set_index('id')
            w=g[['P2','P3']]
            ret=w.T@g.filled
            turn=(w if prev is None else w.subtract(prev,fill_value=0)).abs().sum()
            prev=w.mul(1+g.filled,axis=0).div(1+ret,axis=1)
            rows.append([label,mon,int(g.missing.sum()),ret.P2,ret.P3,turn.P2,turn.P3,ret.P3-ret.P2,ret.P3-ret.P2-.001*(turn.P3-turn.P2)])
    q=pd.DataFrame(rows,columns='mark month missing P2 P3 turn2 turn3 gross net10'.split())
    for label,t in q.groupby('mark'):
        for a in ['gross','net10']:stats.append([label,a,*hac(t[a])])
    put(q,'targets_sensitivity')
    put(pd.DataFrame(stats,columns='mark metric n scaled12 lo hi'.split()),'targets_hac')
    print(tab('targets_hac'))
if __name__=='__main__':
    m=market()
    exits(m);rights(m)
