from v3source import *
def exits(m):
    files=sorted((INPUT/'delist').glob('*.json'))
    assert len(files)==12
    q=pd.concat([pd.DataFrame(json.loads(f.read_bytes())['output']) for f in files])
    q['delisted']=q.DELIST_DD.str.replace('/','')
    q['id']=q.ISU_CD
    put(q[q.SECUGRP_NM.eq('신주인수권증서')&q.MKT_NM.eq('KOSPI')],'certificates')
    x=q[q.MKT_NM.eq('KOSPI')&q.id.str.len().eq(6)&q.delisted.between('20151002','20261130')].copy()
    s=read(OLD/'exits.csv')
    assert set(s.id)==set(x.id)
    x=x.merge(s[['id','d','price','name','volume']],on='id',validate='1:1')
    assert (x.d<x.delisted).all()
    x['final_sale_possible']=x.d.eq(x.ARRANTRD_END_DD.str.replace('/',''))&x.volume.gt(0)
    x['sale_scenario']=x.price.where(x.final_sale_possible)
    rows=[]
    for f in sorted((INPUT/'events').glob('*.xml')):
        co,rec,ty=f.stem.split('_')
        for r in et.parse(str(f)).findall('.//result'):
            a={c.tag:c.get('value') for c in r}
            if a.get('SHOTN_ISIN')==co or a.get('STK_KACD')!='보통주':continue
            rows.append([co,rec,ty,a.get('SHOTN_ISIN'),a.get('ISSU_DT'),a.get('DELI_DT'),a.get('LIST_DT'),float(a.get('STK_FIX_RATIO') or 0)/100])
    report=db.read_parquet(str(INPUT/'hf/dart/allFilings/20260402.parquet')).filter("rcept_no='20260402000894'").project('content_raw').fetchall()[0][0]
    clean=re.sub(r'\s+','',re.sub('<[^>]*>','',report))
    assert all(s in clean for s in ('보통주1주당0.1919531주','합병기일2026년04월01일','신주의상장예정일2026년04월16일'))
    confirmed=m[(m.id=='120110')&m.d.between('20260415','20260416')]
    assert confirmed.shares.tolist()==[27519091,29946032] and confirmed.volume.min()>0
    rows.append(['138490','20260331','206','120110','20260401','20260416','20260416',.1919531])
    def body_text(name):
        return re.sub(r'\s+','',fromstring((INPUT/f'cash/{name}.htm').read_bytes()).text_content())
    hd=body_text('010620_final')
    assert all(s in hd for s in ['16,188,109주','1주당0.4059146주','2025년12월15일'])
    assert m[(m.id=='329180')&m.d.between('20251212','20251215')].shares.diff().iloc[-1]==16188109
    rows.append(['010620','20251128','206','329180','20251201','20251215','20251215',.4059146])
    dn=body_text('282690')
    assert all(s in dn for s in ['0.1558169','2,118,988주','60,564,965주','보통주식5주로분할','2024년9월7일'])
    before,after=m[(m.id=='007340')&m.d.between('20241007','20241008')].shares
    assert (before+2118988)*5==after==60564965
    rows.append(['282690','20240906','206','007340','20240907','20241008','20241008',.1558169*5])
    d=pd.DataFrame(rows,columns='id record type successor effective delivery listing ratio'.split())
    assert not d.id.duplicated().any()
    d['liquid']=d[['delivery','listing']].max(axis=1)
    d=d.merge(m[['id','d','price','volume']].rename(columns=dict(id='successor',d='liquid',price='new_price',volume='new_volume')),on=['successor','liquid'],how='left',validate='m:1')
    d['stock_value']=(d.new_price*d.ratio).where((d.ratio>0)&d.new_volume.gt(0)&d.delivery.gt(''))
    d['stated_cash']=np.nan
    d['evidence']=''
    d.loc[d.id=='138490','evidence']='20260402000894'
    d.loc[d.id=='010620','evidence']='20251201001014'
    d.loc[d.id=='282690','evidence']='20250313005534'
    for co,no,amt in [('115390','20241122001024',8750),('003410','20240516005244',7000),('015350','20211111000506',85000)]:
        assert f'주당현금{amt:,}원' in body_text(co)
        assert len(d[d.id.eq(co)&d.ratio.eq(0)])==1
        d.loc[d.id.eq(co),['stated_cash','evidence']]=[amt,no]
    for id,no,amt in [('010420','20250908000206',1900),('012510','20260630000093',120000),('034300','20250814003714',18300)]:
        if id=='034300':body=fromstring((INPUT/'cash/034300.htm').read_bytes()).text_content()
        else:
            file=INPUT/f'hf/dart/allFilings/{no[:8]}.parquet'
            body=db.read_parquet(str(file)).filter(f"rcept_no='{no}'").project('content_raw').fetchall()[0][0]
        flat=re.sub(r'\s+','',re.sub('<[^>]*>','',body))
        assert f'주당현금{amt:,}원' in flat
        d.loc[d.id==id,['stated_cash','evidence']]=[amt,no]
    for id,no in [('019440','20260126000290'),('057050','20260630000880'),('031440','20260723000353')]:
        a=db.read_parquet(str(INPUT/f'hf/dart/allFilings/{no[:8]}.parquet')).filter(f"rcept_no='{no}'").project('content_raw').fetchall()[0][0]
        ratio=d.loc[d.id==id,'ratio'].iloc[0]
        assert f'{ratio:.7f}' in a
        d.loc[d.id==id,'evidence']=no
    x=x.merge(d,on='id',how='left',validate='1:1')
    x['basis']=np.select([x.stock_value.notna(),x.stated_cash.notna(),x.final_sale_possible],['stock_mark','cash_terms','auction_scenario_only'],default='unknown')
    put(x,'delisting')
    print(x.basis.value_counts().to_dict())
    print(x[x.evidence.notna()&x.evidence.ne('')][['id','name','new_price','ratio','stock_value','stated_cash','liquid']].to_string(index=False))
    return x
if __name__=='__main__':exits(market())
