"""Exploratory checks after seeing main results."""
from pathlib import Path
import sys,hashlib,numpy as np,pandas as pd
from scipy.stats import chi2
out=Path('runs/R020')
f=Path(sys.argv[1])/'data/interim/expiry_table.parquet'
for file in [Path(__file__),f]:print(file.name,hashlib.sha256(file.read_bytes()).hexdigest())
dates=pd.read_parquet(f).query("kind=='monthly'").expiry.dropna().sort_values().unique()
m=pd.read_csv(out/'market.csv',parse_dates=['date'])
m['year']=m.date.dt.year
m['slot']=m.index
d=(dates.to_numpy()[np.searchsorted(dates,m.date)]-m.date).dt.days
m['dte']=d
cal=pd.DataFrame({'w':m.date.dt.day_of_week,'days':pd.cut(d,[-1,0,3,6,9,14,21,28,100]).astype(str)})
cal=pd.get_dummies(cal.astype(str),drop_first=True,dtype=float)
active=((dates.to_numpy()[None,:]-m.date.to_numpy()[:,None])/np.timedelta64(1,'D'))
basket=((active>=7)&(active<=60)).astype(float)
cal['count']=basket.sum(axis=1)
cal['turn']=np.r_[np.nan,np.abs(np.diff(basket,axis=0)).sum(axis=1)]
cal=cal.join(cal.shift().add_prefix('prev_'))
def fit(x,y):
    b=np.linalg.lstsq(x,y,rcond=None)[0]
    return b,y-x@b
def stats(g,cols):
    independent=[]
    for col in cols:
        if np.linalg.matrix_rank(g[independent+[col]].to_numpy())>len(independent):
            independent.append(col)
        else: print("redundant",col)
    assert independent[-2:]==['dry1','dry2']
    X=g[independent].to_numpy()
    y=g.y.to_numpy()
    b,res=fit(X,y)
    assert np.linalg.matrix_rank(X)==X.shape[1]
    score=np.zeros((len(m),2))
    score[g.index]=np.linalg.pinv(X)[-2:].T*res[:,None]
    v=score.T@score
    for j in range(1,21):
        z=(score[j:].T@score[:-j])*(1-j/21)
        v+=z+z.T
    p=chi2.sf(b[-2:]@np.linalg.solve(v,b[-2:]),2)
    return dict(n=len(g),b1=b[-2],se1=np.sqrt(v[0,0]),b2=b[-1],bsum=b[-2:].sum(),seSum=np.sqrt(v.sum()),p=p)
rows=[]
forecast=[]
for iv in ['iv30','vk']:
    for spec in ['original','calendar','dhar','both_diff','no2026','raw_no2026','selection']:
        names=['ret','ab','har',iv]+(['sk30'] if iv=='iv30' else [])
        series=m[names].copy()
        if spec in ['dhar','both_diff']:series['har']=series.har.diff()
        if spec=='both_diff':series[iv]=series[iv].diff()
        z=pd.concat([m[['year','post']],series.shift().add_suffix('_1'),series.shift(2).add_suffix('_2')],axis=1)
        z['const']=1.
        if spec not in ('original','raw_no2026'):z=z.join(cal)
        z['dry1']=m.dry.shift()
        z['dry2']=m.dry.shift(2)
        cols=z.columns.drop('year').tolist()
        z['y']=series[iv] if spec!='selection' else m.iv30.notna().astype(float)
        z=z.dropna()
        if spec.endswith('no2026'):z=z[z.year<2026]
        rows.append(dict(series=iv,spec=spec,**stats(z,cols)))
        if spec!='calendar':continue
        for year in range(2021,2027):
            train=z[z.year<year]
            test=z[z.year==year]
            pred={}
            for key,cs in [('withDry',cols),('without',cols[:-2])]:
                use=[k for k in cs if k=='const' or train[k].nunique()>1]
                b,_=fit(train[use].to_numpy(),train.y.to_numpy())
                pred[key]=test[use].to_numpy()@b
            forecast.append(pd.DataFrame(dict(series=iv,date=m.date.loc[test.index],year=year,
                         trainEnd=m.date.loc[train.index].max(),actual=test.y,**pred)))
pr=pd.concat(forecast)
pr.to_csv(out/'var_forecast.csv',index=False)
metrics=[]
for (iv),g in pr.groupby('series'):
    for label,z in [('all',g),('through2025',g[g.year<2026]),*g.groupby('year')]:
        u=z.withDry-z.actual
        v=z.without-z.actual
        metrics.append(dict(series=iv,period=label,n=len(z),rmse=np.sqrt((u*u).mean()),baseRMSE=np.sqrt((v*v).mean()),mae=u.abs().mean(),baseMAE=v.abs().mean()))
for key,tab in [('stress',rows),('forecast_scores',metrics)]:
    df=pd.DataFrame(tab)
    print(df.round(5).to_string(index=False))
    df.to_csv(out/(key+'.csv'),index=False)
