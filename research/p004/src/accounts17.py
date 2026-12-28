"""Year-end current-period XBRL only. Attach period-specific KIND receipt history."""
from collect17 import A,R,D,ROOT,zipfile,re
import pandas as pd,numpy as np,sys
S=D.parent

def load():
    return pd.read_csv(S/'R008/panel.csv',dtype={'ticker':str,'final_code':str})

def parse():
    codes=set(load().ticker)
    rec=[]
    for path in sorted(A.glob('*_4Q_BS_*.zip')):
        with zipfile.ZipFile(path) as z:
            for idx,member in enumerate(z.namelist()):
                for line in z.read(member).decode('cp949',errors='replace').splitlines():
                    if not any(x in line for x in ['총계','_Assets\t','_Equity\t','_Liabilities\t']):continue
                    c=line.split('\t')
                    if len(c)<13:continue
                    t=c[1].strip('[] ')
                    if t not in codes or '유가증권' not in c[3] or c[8]!='사업보고서':continue
                    if not re.fullmatch(r'ifrs(?:-full)?_(Assets|Equity|Liabilities)',c[10]):
                        account={'자산총계':'Assets','자본총계':'Equity','부채총계':'Liabilities'}.get(''.join(c[11].split()))
                        if not account:continue
                    else:account=c[10].split('_')[-1]
                    value=c[12].replace(',','').strip().replace('(','-').replace(')','')
                    if not re.fullmatch('-?[0-9]+',value):continue
                    rec.append([t,c[2],c[4],c[5],c[7],c[9],'연결' in c[0],path.name,idx,account,int(value)])
    cols='ticker company industry sector period currency consolidated archive member account value'.split()
    z=pd.DataFrame(rec,columns=cols).drop_duplicates()
    x=z.pivot(index=cols[:-2],columns='account',values='value').reset_index()
    x['diff']=x.Assets-x.Equity-x.Liabilities
    x['valid']=(x.Assets>0)&(x['diff'].abs()<=np.maximum(1,x.Assets*1e-8))&(x.Equity<=x.Assets)
    x['financial']=x.industry.str[:2].isin(['64','65','66'])
    x['ratio']=x.Equity/x.Assets
    x.to_csv(D/'accounts.csv',index=False)
    print('accounts',x.groupby(x.period.str[:4]).valid.agg(['size','sum']))
    return x

def filings():
    r=pd.read_csv(D/'reports.csv',dtype=str)
    assert r.id.is_unique
    h=r[r.title.str.contains(r'사업보고서\s*\(')&~r.title.str.contains('반기|분기|자회사|철회')].copy()
    h['ym']=h.title.str.extract(r'\((\d{4}\.\d{2})\)')[0].str.replace('.','-',regex=False)
    h['dt']=h.announced.str[:10]
    h=h[h.ym.notna() & (h.dt.str[:7]>h.ym)].sort_values(['announced','id'])
    h['initial']=~h.title.str.contains('정정')
    a=h.groupby(['ticker','ym']).agg(first=('dt','min'),last=('dt','max'),initial=('initial','sum'),first_id=('id','first'),last_id=('id','last'),filings=('id','size')).reset_index()
    print('receipt rows',len(r),len(h))
    return a[a.initial>0]

def build(x):
    z=load()
    assert len(x.archive.unique())==10
    b=x[x.valid].sort_values(['period','consolidated']).drop_duplicates(['ticker','period'],keep='last').copy()
    b['ym']=b.period.str[:7]
    b=b.merge(filings(),how='left',on=['ticker','ym'],validate='1:1')
    b['six']=(pd.to_datetime(b.period)+pd.DateOffset(months=6)).dt.strftime('%Y-%m-%d')
    b['stale']=(pd.to_datetime(b.period)+pd.DateOffset(months=18)).dt.strftime('%Y-%m-%d')
    b.to_csv(D/'balances.csv',index=False)
    print('selected',len(b),'no receipt',b['last'].isna().sum())
    dates=z[['signal','ticker']].merge(b,on='ticker',how='inner')
    dates=dates[(dates['first']<dates.signal)&(dates.signal<=dates.stale)&(dates.signal>='2016-04-01')]
    for case in ['final','early','lag6']:
        y=dates if case=='early' else dates[dates['last']<dates.signal]
        if case=='lag6':y=y[y.six<=y.signal]
        y=y.sort_values(['ticker','period']).drop_duplicates(['ticker','signal'],keep='last').copy()
        if case=='final':
            y['equity']=y.ratio.where(~y.financial)
            y['consol']=y.equity.where(y.consolidated)
            y['incl_fin']=y.ratio
            cols=['period','first','last','last_id','financial','industry','consolidated','equity','consol','incl_fin']
        else:
            y[case]=y.ratio.where(~y.financial)
            cols=[case]
        z=z.merge(y[['ticker','signal']+cols],how='left',on=['ticker','signal'],validate='1:1')
    z['turnover']=np.expm1(z.liq)/np.exp(z['size'])
    for tag in ['observed','supplemental']:
        d=pd.read_csv(S/f'R009/{tag}.csv')
        q=d.groupby('signal')
        premium=q.market.apply(lambda s:(1+s).prod())-q.cash.apply(lambda s:(1+s).prod())
        z[tag+'_premium']=z.signal.map(premium)
    np.testing.assert_allclose(z.loc[z.observed,'observed_premium'],z.loc[z.observed,'supplemental_premium'],atol=1e-10)
    assert z.supplemental_premium.notna().all()
    z.to_csv(D/'panel.csv',index=False)
    cov=z.groupby('signal')[['ticker','size','liq','mom','equity','consol','incl_fin','lag6','early']].count()
    cov.to_csv(R/'coverage.csv')
    print(cov[cov.index>='2016-04-01'].agg(['sum','min','max']))
    print(cov[cov.index>='2021-01-29'].agg(['sum','min','max']))

if __name__=='__main__':
    x=parse()
    if '--parse' not in sys.argv:build(x)

