"""Align calendar months, holding cohorts and market data separately."""
from hedge22 import ROOT,S,pd,np,read,duckdb,same
import hashlib,json
A=ROOT/'data/raw/R023'
D=S/'R023'
R=ROOT/'runs/R023'
base=['credit','foreign','institution','margin','rotation','dhhi']
deps=['raw','controlled']
def get(n):
    rows=pd.DataFrame(json.loads((A/(n+'.json')).read_bytes())['StatisticSearch']['row'])
    assert rows.TIME.is_unique and rows.TIME.is_monotonic_increasing
    return pd.to_numeric(rows.set_index('TIME').DATA_VALUE,errors='raise')
def extract():
    for line in (A/'sources.jsonl').read_text(encoding='utf8').splitlines():
        j=json.loads(line)
        assert hashlib.sha256((A/j['file']).read_bytes()).hexdigest()==j['sha']
    q=pd.DataFrame({s:get(s) for s in 'turn foreign institution individual othercorp otherforeign margin deposit'.split()})
    assert len(q)==180 and not q.isna().any().any()
    q['balance']=q[['foreign','institution','individual','othercorp','otherforeign']].sum(axis=1)
    assert q.balance.abs().max()<=2
    days=pd.DataFrame({s:get(s) for s in 'daily_foreign daily_turn aa gov bbb'.split()})
    dates=read(S/'R021/market.csv').date.str.replace('-','')
    days=days.loc[dates].copy()
    days['credit_level']=(days.aa-days.gov)*100
    days['lower_level']=(days.bbb-days.gov)*100
    days['credit']=days.credit_level.diff()
    days['foreign']=100*days.daily_foreign/days.daily_turn
    days.to_csv(D/'ecos_daily.csv',index_label='yyyymmdd')
    g=days.groupby(days.index.str[:6])
    q['foreign_sum']=g.daily_foreign.sum()*100
    q['turn_sum']=g.daily_turn.sum()*100
    q['foreign_diff']=q.foreign-q.foreign_sum
    q['turn_diff']=q.turn-q.turn_sum
    q['missing_days']=g.daily_turn.agg(lambda x:x.isna().sum())
    q['credit_level']=g.credit_level.last()
    q['lower_level']=g.lower_level.last()
    q.to_csv(D/'ecos_monthly.csv',index_label='yyyymm')
    x=pd.DataFrame(index=q.index)
    for k in ['foreign','institution','individual']:x[k]=100*q[k]/q.turn
    x['daily_sum']=100*q.foreign_sum/q.turn_sum
    x['margin']=100*np.log(q.margin).diff()
    x['leverage']=100*np.log(q.margin/q.deposit).diff()
    x['credit']=q.credit_level.diff()
    x['lower']=q.lower_level.diff()
    return x,days
def sectors():
    data=[]
    for f in sorted(A.glob('sector*.json')):
        for row in json.loads(f.read_bytes())['OutBlock_1']:
            assert f.stem[6:]==row['BAS_DD']
            if row['IDX_NM'].startswith('코스피 200'):
                data.append([row['BAS_DD'],row['IDX_NM'],row['CLSPRC_IDX']])
    table=pd.DataFrame(data,columns=['day','name','close']).pivot(index='day',columns='name',values='close')
    names=['코스피 200 '+s for s in '건설 중공업 철강/소재 에너지/화학 정보기술 금융 생활소비재 경기소비재 산업재 헬스케어 커뮤니케이션서비스'.split()]
    p=table[names+['코스피 200','코스피 200 TOP 10']].astype(float)
    assert (p>0).all().all() and len(p)==112
    p.to_csv(D/'sector_levels.csv',encoding='utf-8-sig')
    p.index=p.index.str[:6]
    ret=p.pct_change(fill_method=None)*100
    r=ret[names]
    x=pd.DataFrame(index=p.index)
    x['rotation']=r.rank(axis=1).diff().abs().mean(axis=1)
    x['disp']=r.std(axis=1)
    x['it']=r['코스피 200 정보기술']-r.drop(columns='코스피 200 정보기술').mean(axis=1)
    x['topperf']=ret['코스피 200 TOP 10']-ret['코스피 200']
    return x
def caps():
    z=duckdb.sql(f"""select a.date,a.ticker,case when b.cap_ok then b.cap end as cap
    from read_csv_auto('{S.as_posix()}/R003/month_end.csv',all_varchar=true) a
    left join '{S.as_posix()}/R004/daily.parquet' b on a.ticker=b.ticker and a.date=b.d::varchar
    where a.date>='2016-09-01' order by 1,3 desc nulls last,2""").df()
    assert not z.duplicated(['date','ticker']).any()
    z['observed']=z.cap
    z['asof']=z.date
    missing=z.cap.isna()
    older=duckdb.sql(f"""select ticker,d::varchar as day,cap from '{S.as_posix()}/R004/daily.parquet'
                         where cap_ok and cap>0 order by d""").df()
    bycode=dict(tuple(older.groupby('ticker')))
    for i,row in z[missing].iterrows():
        history=bycode[row.ticker]
        last=history[history.day<row.date].iloc[-1]
        z.loc[i,['asof','cap']]=[last.day,last.cap]
    z['age']=(pd.to_datetime(z.date)-pd.to_datetime(z['asof'])).dt.days
    z=z.sort_values(['date','cap','ticker'],ascending=[True,False,True])
    z['weight']=z.cap/z.groupby('date').cap.transform('sum')
    print('last valid cap',missing.sum(),z.age.max())
    z.to_csv(D/'cap_weights.csv',index=False)
    dat=[]
    for date,g in z.groupby('date'):
        w=g.weight.dropna()
        assert len(w)>=195 and w.min()>0
        dat.append([date.replace('-','')[:6],len(g),g.observed.count(),1e4*w@w,100*w.head(5).sum(),100*w.head(10).sum()])
    c=pd.DataFrame(dat,columns='ym members ncap hhi top5 top10'.split()).set_index('ym')
    for col in ['hhi','top5','top10']:c['d'+col]=c[col].diff()
    c['available']=np.array([1e4*((v.observed/v.observed.sum())**2).sum() for _,v in z.groupby('date')])
    c['davailable']=c.available.diff()
    return c
def build():
    x,days=extract()
    q=caps().join(x).join(sectors()).loc['201612':]
    assert q.notna().all().all()
    q.to_csv(D/'factors.csv',index_label='ym')
    d=read(S/'R022/expanded_daily.csv')
    d['key']=d.date.str.replace('-','')
    d['ym']=d.key.str[:6]
    d=d.join(days[['foreign','credit']],on='key')
    assert d[['foreign','credit']].notna().all().all() and len(d)==2186
    d['index']=d.market*10000
    d.to_csv(D/'daily.csv',index=False)
    m=d.groupby('ym')[deps+['hedged','middle','market_pnl']].sum()
    m['index']=((1+d.market).groupby(d.ym).prod()-1)*10000
    m['days']=d.groupby('ym').size()
    m=m.loc['201703':'202512'].join(q)
    assert len(m)==106 and m.notna().all().all()
    m.to_csv(D/'monthly.csv')
    p=read(S/'R021/market_positions.csv')
    p=p[(p.entry>='2017-02')&p.group_id.isin([1,5])].copy()
    h=read(S/'R022/expanded_hedges.csv').set_index('signal')
    assert h.ols252.min()>.1
    p=p.join(h[['ols252','direct252']],on='signal')
    p['ym']=p.entry.str.replace('-','').str[:6]
    p['high']=(p.group_id==5).astype(int)
    p['raw']=p.revised*10000
    p['controlled']=p.raw-p.beta*p.direct252/p.ols252*p.signal.map(d.groupby('signal').market_pnl.sum())
    for dep in deps:same((p[dep]*p.signed).groupby(p.signal).sum(),(d[dep]-d.late_bp).groupby(d.signal).sum(),1e-7)
    u=pd.read_csv(S/'R017/panel.csv',dtype={'ticker':str,'industry':str})
    p=p.merge(u[['signal','ticker','industry','last']],how='left',on=['signal','ticker'],validate='1:1')
    p['sector']=p.industry.str[:2]
    assert ((p['last']<p.signal)|p.sector.isna()).all()
    p[['signal','ym','entry','ticker','high','signed','raw','controlled','size','mom','liq','beta','sector','last']].to_csv(D/'panel.csv',index=False)
    print('months, days, stocks, panels, industry, controls',len(m),len(d),p.ticker.nunique(),len(p),p.sector.count(),p.dropna(subset=['size','mom','liq']).shape[0])
    print(m[['rotation','dhhi','foreign','margin','credit']].describe().round(2))
if __name__=='__main__':build()
