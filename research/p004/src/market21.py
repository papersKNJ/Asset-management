"""R021. Require consecutive exchange sessions and two identical levels wherever series overlap."""
from settle20 import ROOT,S,pd,np,duckdb,hashlib,json,re,RAW
R=ROOT/'runs/R021'
D=S/'R021'
START='2011-01-03'
END='2026-01-02'
def same(a,b,tol=1e-9):
    np.testing.assert_allclose(a,b,atol=tol,rtol=0,equal_nan=False)
def tiger(name):
    s=(RAW/'R021'/name).read_text(encoding='utf8')
    assert '기초지수' in s
    tr=re.findall(r'<tr[^>]*>(.*?)</tr>',s.split('<tbody>')[1],re.S)
    data={}
    for row in tr:
        x=re.findall(r'<td[^>]*>(.*?)</td>',row,re.S)
        assert len(x)==8
        day=x[0].strip().replace('.','-')
        assert day not in data
        data[day]=float(x[6].replace(',',''))
    return pd.Series(data).sort_index()

def series():
    for path,base in [(RAW/'R021/sources.jsonl',RAW/'R021'),(ROOT/'runs/R006/sources.jsonl',RAW/'R006')]:
        for line in path.read_text().splitlines():
            row=json.loads(line)
            if base.name=='R021' or row['file'].startswith('kodex'):
                assert hashlib.sha256((base/row['file']).read_bytes()).hexdigest()==row['sha']
    old=pd.read_csv(S/'R006/market.csv').set_index('date')
    price=pd.read_csv(S/'R001/ks200_price.csv').set_index('date').close
    m=pd.DataFrame({'price':price.loc[START:END]})
    m['old']=old.tr_close
    k={}
    for file in sorted((RAW/'R006').glob('kodex*.json')):
        for x in json.loads(file.read_bytes()):
            day=pd.Timestamp(x['evalD']).date().isoformat()
            assert day not in k and day in m.index
            k[day]=float(x['bmIdx'])
    m['samsung']=pd.Series(k)
    t=tiger('price.html')
    early=tiger('earlier.html')
    same(t.reindex(early.index[1:]),early.iloc[1:])
    t=t.combine_first(early)
    holidays=t[~t.index.isin(m.index)]
    assert list(holidays.index)==['2018-12-31','2019-12-31']
    for day,val in holidays.items():assert t.loc[:day].iloc[-2]==val
    holidays.to_csv(R/'excluded.csv',index_label='date',header=['tr_close'])
    m['tiger']=t
    pairs=[]
    for x,y in [('old','samsung'),('samsung','tiger'),('old','tiger')]:
        g=m[[x,y]].dropna()
        assert len(g)>0
        same(g[x],g[y],0)
        pairs.append([x,y,len(g),g.index[0],g.index[-1],(g[x]-g[y]).abs().max()])
    last=[x for x in json.loads((ROOT/'runs/R007/20260102.json').read_bytes())['response']['body']['items']['item']
          if x['idxNm']=='코스피 200 TR']
    assert len(last)==1 and last[0]['basDt']=='20260102'
    m['last']=np.nan
    m.at[END,'last']=float(last[0]['clpr'])
    same(m.old.iloc[-2],m['last'].iloc[-1]-float(last[0]['vs']))
    v1=m[['old','samsung','tiger','last']].bfill(axis=1).iloc[:,0]
    assert v1.notna().sum()==1992
    rows=[]
    for f in sorted((RAW/'R021/krx').glob('*.json')):
        j=json.loads(f.read_bytes())
        if not j['target']:continue
        r=j['target'][0]
        assert r['BAS_DD']==f.stem and r['IDX_NM']=='코스피 200 TR'
        day=pd.Timestamp(f.stem).date().isoformat()
        assert day in m.index
        rows.append([day,float(r['CLSPRC_IDX']),float(r['CMPPREVDD_IDX']) if r['CMPPREVDD_IDX'] else np.nan,j['sha256'],j['utc']])
    direct=pd.DataFrame(rows,columns='date krx change response_hash utc'.split()).set_index('date')
    assert direct.index.is_unique and direct.krx.loc[START]==273.81
    direct.to_csv(D/'official.csv')
    m['krx']=direct.krx
    m['from_next']=(m.krx-direct.change.reindex(m.index)).shift(-1).round(2)
    for field in ['krx','from_next']:
        valid=m[field].notna()&v1.notna()
        diff=(m.loc[valid,field]-v1[valid]).abs()
        assert list(diff[diff>0].index)==['2019-09-27'],diff[diff>0].to_dict()
        assert m.at['2019-09-27',field]==310.84 and v1.loc['2019-09-27']==310.09
        pairs.append([field,'v1',valid.sum(),m.index[valid][0],m.index[valid][-1],diff.max()])
    m['v1']=v1
    m.loc[(m.krx-v1).abs().gt(0),['krx','from_next','old','samsung','tiger','v1']].to_csv(R/'conflicts.csv')
    both=m.krx.notna()&m.from_next.notna()
    same(m.krx[both],m.from_next[both],0)
    pairs.append(['krx','from_next',both.sum(),m.index[both][0],m.index[both][-1],0])
    pd.DataFrame(pairs,columns='first second overlap start end max_gap'.split()).to_csv(R/'overlap.csv',index=False)
    m['vintage']=np.where(m.index<'2016-01-11','backcalculated','published')
    levels=m[['krx','from_next','old','samsung','tiger','last']]
    m['source']=levels.notna().idxmax(axis=1)
    m['tr_close']=levels.bfill(axis=1).iloc[:,0]
    m['market']=m.tr_close.pct_change(fill_method=None)
    m['price_return']=m.price.pct_change(fill_method=None)
    m['tr_minus_price_bp']=1e4*(m.market-m.price_return)
    m['previous_return']=old.market_return
    m.at[END,'previous_return']=pd.read_csv(ROOT/'runs/R007/last_market.csv').observed.item()
    m['supplemental']=pd.read_csv(S/'R006/market_supplement.csv').set_index('date').supplemental
    m.at[END,'supplemental']=m.market.iloc[-1]
    m['previous_error_bp']=(m.supplemental-m.market)*1e4
    assert m.index.is_unique and m.index.is_monotonic_increasing and (m.tr_close>0).all()
    assert m.market.isna().sum()==1 and m.market.notna().sum()==3688
    assert m.source.eq('krx').all() and both.sum()==len(m)-1
    valid=m.previous_return.notna()
    same(m.loc[valid,'market'],m.loc[valid,'previous_return'])
    assert valid.sum()==1604
    m['new_return']=~valid&m.market.notna()
    m.to_csv(D/'market.csv')
    m[m.new_return].sort_values('previous_error_bp',key=lambda x:x.abs(),ascending=False).to_csv(R/'new_returns.csv')
    print(m.source.value_counts().to_dict(),'new returns',m.new_return.sum())
    return m

def inputs():
    d=duckdb.sql(f"""select ticker,d::varchar as day,beta_return,can_trade,gross_return,state,successor
       from '{S.as_posix()}/R005/daily.parquet' where d between '{START}' and '{END}' order by d,ticker""").df()
    return d
def fit(m,prices):
    members=pd.read_csv(S/'R003/month_end.csv',dtype={'ticker':str}).rename(columns={'date':'signal'})
    assert not members.duplicated(['signal','ticker']).any()
    eligible_days=m.index[m.market.rolling(252).count().eq(252)]
    signals=sorted(set(members.signal)&set(eligible_days))
    assert signals[0]=='2012-01-31' and len(signals)==168
    published=m.index[m.index>='2016-01-11']
    assert min(set(signals)&set(published[252:]))=='2017-01-31'
    y=prices.pivot(index='day',columns='ticker',values='beta_return').reindex(m.index)
    all_codes=duckdb.sql(f"select distinct ticker from '{S.as_posix()}/R005/daily.parquet' order by ticker").df().ticker
    y=y.reindex(columns=all_codes)
    assert len(all_codes)==384
    trade=prices.pivot(index='day',columns='ticker',values='can_trade').reindex(columns=all_codes)
    rows=[]
    for signal in signals:
        dates=m.loc[:signal].tail(252).index
        x=m.market.loc[dates].values
        assert np.isfinite(x).all()
        yy=y.loc[dates].values
        mask=np.isfinite(yy)
        def slope(test):
            valid=mask & test[:,None]
            counts=valid.sum(0)
            center=(valid*x[:,None]).sum(0)/np.maximum(counts,1)
            residual=(x[:,None]-center)*valid
            denominator=np.square(residual).sum(0)
            return counts,np.divide((residual*np.nan_to_num(yy)).sum(0),denominator,
                                    out=np.full(len(counts),np.nan),where=denominator>1e-18)
        n,b=slope(np.ones(len(dates),bool))
        low,dl=slope(x<x.mean());high,up=slope(x>=x.mean())
        ok=(n>=200)&(low>=80)&(high>=80)&np.isfinite(b+dl+up)
        data=pd.DataFrame(dict(signal=signal,ticker=all_codes,start=dates[0],market_mean=x.mean(),n=n,
            n_down=low,n_up=high,beta=np.where(ok,b,np.nan),downside=np.where(ok,dl,np.nan),
            upside=np.where(ok,up,np.nan),member=all_codes.isin(members.loc[members.signal==signal,'ticker']),
            trade=trade.loc[signal].eq(True).to_numpy(),valid=ok))
        rows.append(data)
    beta=pd.concat(rows,ignore_index=True)
    beta['delta']=beta.downside-beta.beta
    beta.to_csv(D/'betas.csv',index=False)
    panel=beta[beta.valid&beta.member&beta.trade&(beta.signal<signals[-1])].copy()
    panel=panel.sort_values(['signal','downside','ticker'])
    panel['group_id']=1+5*panel.groupby('signal').cumcount()//panel.groupby('signal').ticker.transform('size')
    panel['weight']=1/panel.groupby(['signal','group_id']).ticker.transform('size')
    old=pd.read_csv(S/'R008/panel.csv',dtype={'ticker':str,'final_code':str})
    old=old[old.signal>=signals[0]]
    keys=['signal','ticker']
    keep=['entry','exit','bought','final_code','ret','locked','flagged','size','mom','rev','liq','vol','eligible',
          'beta','downside','upside','group_id']
    p=panel.merge(old[keys+keep],on=keys,suffixes=('','_old'),validate='1:1',how='outer',indicator=True)
    assert p._merge.eq('both').all() and p.groupby('signal').size().min()>=100
    p=p.drop(columns='_merge')
    p['changed']=p.group_id.ne(p.group_id_old)
    for col in ['beta','downside','upside','group_id']:
        g=p[p.entry>='2021-02']
        same(g[col],g[col+'_old'])
    assert (p.eligible==np.isfinite(p[['delta','beta','mom','rev','liq','size','vol']]).all(axis=1)).all()
    p.to_csv(D/'panel.csv',index=False)
    print('panel',len(p),p.signal.nunique(),p.changed.sum())
    return p
if __name__=='__main__':
    fit(series(),inputs())

