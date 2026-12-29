from fetch import RAW,ROOT
import numpy as np,pandas as pd,json
OUT=ROOT/'data/processed'
def save(df,name):
    df.to_csv(OUT/(name+'.csv'),encoding='utf-8-sig',index=False)
def rate(file):
    rows=json.loads((RAW/('ecos/'+file+'.json')).read_bytes())['StatisticSearch']['row']
    assert all(r['UNIT_NAME']=='연%' for r in rows)
    a=pd.Series([float(x['DATA_VALUE'])/100 for x in rows],index=[x['TIME'] for x in rows])
    assert a.index.is_unique and a.index.is_monotonic_increasing
    return a
def pca(m):
    x=pd.DataFrame(dict(credit=m.aa-m.g3,change=(m.aa-m.g3).diff(3),slope=m.cd-m.g10,cd3=m.cd.diff(3))).iloc[3:]
    assert np.isfinite(x).all().all() and x.index.equals(pd.period_range(x.index[0],x.index[-1],freq='M'))
    out=[]
    for i in range(60,len(x)):
        a=x.iloc[:i].to_numpy()
        z=(a-a.mean(0))/a.std(0,ddof=1)
        _,s,v=np.linalg.svd(z,full_matrices=False)
        w=v[0]*np.sign(v[0,0])
        assert w[0]>0
        score=((x.iloc[i].values-a.mean(0))/a.std(0,ddof=1))@w
        threshold=np.quantile(z@w,.75)
        out.append([str(x.index[i]+2),str(x.index[i-1]),str(x.index[i]),i,score,threshold,int(score>threshold),int(x.credit.iloc[i]>np.quantile(a[:,0],.75)),s[0]**2/(s@s),*w,x.credit.iloc[i]])
    return pd.DataFrame(out,columns='month train_end observed n score threshold H credit_H variance w_credit w_change w_slope w_cd3 credit'.split())
def build():
    keys=['aa','g3','g10','cd']
    a=pd.DataFrame({k:rate(k) for k in keys}).sort_index()
    m=a.loc['200010':].copy()
    m.index=pd.PeriodIndex(m.index,freq='M')
    d=pd.DataFrame({k:pd.concat([rate(k+'1'),rate(k+'2')]) for k in keys})
    dm=d.groupby(d.index.str[:6]).mean()
    dm.index=pd.PeriodIndex(dm.index,freq='M')
    diff=(dm-m.loc[dm.index])*10000
    save(diff.rename_axis('month').reset_index(),'rate_diff_bp')
    m['credit']=m.aa-m.g3
    save(m.rename(columns={'cd':'short','g10':'long'}).rename_axis('month').reset_index(),'macro')
    sig=pca(m)
    sig=sig[sig.month<='2026-12']
    save(sig,'signal')
    print('monthly',m.shape,'daily',len(d),'diff bp',diff.abs().max(),diff.abs().gt(.51).sum())
    for start in ['2006-01','2017-06','2022-06','2026-08']:
        q=sig[sig.month.between(start,'2026-11')]
        print(q.month.min(),len(q),q.H.sum(),q.credit_H.sum(),(q.H==q.credit_H).mean(),q.H.diff().abs().sum())
    print(sig.tail(6).to_string(index=False))
if __name__=='__main__':build()
