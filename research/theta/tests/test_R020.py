"""Independent formula and regression checks for P001/R020."""
from pathlib import Path
import sys,hashlib
import numpy as np,pandas as pd,statsmodels.api as sm
from scipy.stats import chi2,norm
from statsmodels.stats.sandwich_covariance import cov_hac
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import adfuller
def r(k):return pd.read_csv('runs/R020/'+k+'.csv')
def same(x,y,tol=1e-7):np.testing.assert_allclose(x,y,atol=tol,rtol=0,equal_nan=True)
root=Path(sys.argv[1])/'data/interim'
print(hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
m=r('market')
assert len(m)==2734 and m.date.is_monotonic_increasing and m.date.is_unique
s=pd.read_parquet(root/'k200_ohlc.parquet').close.sort_index()
x=np.log(s).diff()
vr=x.rolling(252).apply(lambda a:np.square(np.convolve(a-a.mean(),np.ones(5),'valid')).sum()/(5*248*(1-5/252))/np.var(a,ddof=1),raw=True)
same(m.cyc,vr.loc[pd.to_datetime(m.date)].values<=1)
o=pd.read_parquet(root/'k200_options.parquet',columns=['date','expiry','cp','strike','volume'],filters=[('kind','=','monthly'),('date','<=',pd.Timestamp(m.date.iloc[-1]))])
distance=(o.strike/o.date.map(s)-1)*np.where(o.cp=='C',1,-1)
o=o[distance.between(.02,.08)&(o.expiry-o.date).dt.days.between(7,60)]
vol=np.log1p(o.pivot_table(index='date',columns='cp',values='volume',aggfunc='sum').min(axis=1))
same((vol.shift().rolling(20).mean()-vol).loc[pd.to_datetime(m.date)],m.dry)
for i in (0,1172,2031,len(m)-1):
    a=x.loc[:m.date[i]]
    f=pd.DataFrame({k:np.log(((a**2).rolling(k).mean()*252).clip(lower=1e-8)) for k in [1,5,22]})
    z=f.assign(y=f[22].shift(-22)).dropna().tail(1260)
    fit=sm.OLS(z.y,sm.add_constant(z[[1,5,22]])).fit()
    same(m.har[i],100*np.sqrt(np.exp(fit.params@np.r_[1.,f.iloc[-1]])*np.exp(fit.resid).mean()))
print('PASS 2734 C labels and dry windows, 4 truncated HAR refits')
b=r('brackets')
assert not b.duplicated(['date','d','cp']).any()
assert ((b.mL<=0)&(b.mR>=0)&(b.mL>=-.03)&(b.mR<=.03)).all()
assert (b[['volumeL','volumeR']]>0).all().all()
S=b.date.map(m.set_index('date').spot)
h=b.d/365
c=np.where(b.cp=='C',1,-1)
for k in 'LR':
    K=b['strike'+k]
    same(np.log(K/S/(1+c*.05)),b['m'+k])
    w=np.sqrt(b['variance'+k]*h)/100
    D=K*np.exp(-h*b.date.map(m.set_index('date').rate))
    d=np.log(S/D)/w-w/2
    same(c*(S*norm.cdf(c*(d+w))-D*norm.cdf(c*d)),b['close'+k])
b['var']=[np.interp(0,[a.mL,a.mR],[a.varianceL,a.varianceR]) for a in b.itertuples()]
u=b.sort_values('d').groupby(['date','cp'])[['d','var']].apply(lambda z: np.sqrt(np.interp(30,z.d,z.d*z['var'])/30)).unstack()
same((u.C+u.P)/2,m.dropna(subset=['iv30']).iv30)
assert len(u)==2518 and (m.dL.dropna()<=30).all() and (m.dR.dropna()>=30).all()
print('PASS strike bracket prices and 2518 calendar interpolations')
panel=r('panel')
v=panel.query('atRisk').copy()
assert v.event.sum()==82 and len(v)==1128 and v['roll'].nunique()==133
z=pd.read_csv('runs/R007/ledger.csv').query("group=='X' and strategy=='S1'").set_index('roll')
assert (v[v.event==1].set_index('roll').day==z[z.day>0].day).all()
assert not v.groupby('roll').event.sum().gt(1).any()
assert (panel.groupby('roll').obsIV.shift().sub(panel.iv).fillna(0)-panel.lagIV).abs().max()<1e-9
assert v.groupby('roll').day.max().eq(z.day.where(z.day>0,z.sessions-1)).all()
test=r('tests').set_index('hyp')
ctrl=['cyc','iv','skew','rvhat','prevret','prevvol','dte','post']
d=panel[(panel.day==2)&panel.delta.notna()]
for label,y in [('H046',d.delta),('H047',d.gapchg-d.rvchg)]:
    model=sm.OLS(y,sm.add_constant(d[ctrl])).fit()
    same(model.params.cyc,test.at[label,'est'])
    # Insert a zero score at the missing month for Newey-West.
    sc=np.zeros(133)
    sc[d.slot]=model.get_influence().results.model.pinv_wexog[1]*model.resid
    same(np.sqrt(cov_hac(sm.OLS(sc,np.ones(133)).fit(),nlags=3,use_correction=False)[0,0])*133,test.at[label,'se'])
M=pd.get_dummies(pd.cut(v.day,[0,1,2,5,10,100]),drop_first=True,dtype=float)
b0=[]
for more in [[],['lagVol','lagIV','lagMissing']]:
    fit=sm.OLS(v.event,sm.add_constant(v[ctrl+more].join(M))).fit()
    b0.append(fit.params.cyc*100)
same(b0[0]-b0[1],test.at['H049','est'])
print('PASS 133 risk sets, S1 timing, lagged IV, H046/047 slope and HAC, H049 attenuation')
names=['ret','ab','har','iv30','sk30','dry']
X=pd.concat([m[names].shift(j).add_suffix(str(j)) for j in [1,2]],axis=1)
X['post']=m.post
use=m[names].notna().all(axis=1)&X.notna().all(axis=1)
assert use.sum()==2366
for y in ['iv30','ab']:
    fit=sm.OLS(m.loc[use,y],sm.add_constant(X.loc[use])).fit()
    same(fit.params.dry1,test.at['H048_'+y,'est'])
    same(fit.params.dry1,r('stress').query("spec=='original' and series=='iv30'").iloc[0].b1) if y=='iv30' else None
    j=[fit.params.index.get_loc('dry'+str(t)) for t in [1,2]]
    scores=np.zeros((len(m),2))
    scores[use]=fit.model.pinv_wexog[j].T*fit.resid.to_numpy()[:,None]
    # Sum 21-day moving score cross-products, equivalent Bartlett kernel.
    windows=np.array([np.convolve(w,np.ones(21)) for w in scores.T])
    V=windows@windows.T/21
    b=fit.params.iloc[j].to_numpy()
    same(chi2.sf(b@np.linalg.solve(V,b),2),test.at['H048_'+y,'p'])
f=VAR(m[['ret','ab','har','vk','dry']].dropna(),exog=m.loc[m.dry.notna(),['post']]).fit(2)
same(1/min(abs(f.roots)),r('varinfo').query("sample=='all' and lags==2 and series=='vk'").rho.iloc[0])
same(f.irf(10).orth_irfs[:,3,4],r('responses').query("sample=='all' and series=='vk' and order=='last'").iv)
same(adfuller(m.har,maxlag=5,autolag=None,result_object=False)[0],r('adf').query("series=='har'").t.iloc[0])
xx=m[['iv30','ret','har','dry','sk30']].shift()
xx['lag']=m.iv30.diff().shift()
xx['shock']=m.iv30.diff()
xx['current']=m.ret
xx['abs']=m.ab
xx['time']=m.post
xx['y']=m.iv30.shift(-5)-m.iv30.shift()
slopes=[]
for k in [0,1]:
    s=xx[m.cyc.shift()==k].dropna()
    slopes.append(sm.OLS(s.y,sm.add_constant(s.drop(columns='y'))).fit().params.shock)
same(slopes[1]-slopes[0],test.at['H050','est'])
print('PASS H048 two HAC Wald tests, VK VAR roots and IRF, ADF and separate-regime H050')
q=r('predictions')
assert (q.train_end<q.year).all() and q.prob.between(0,1).all()
assert q.groupby(['roll','day']).size().eq(4).all()
v=r('var_forecast')
assert (v.trainEnd<v.date).all()
for name,g in v.groupby('series'):
    s=r('forecast_scores').query("period=='all' and series==@name").iloc[0]
    same(np.sqrt(np.mean((g.actual-g.withDry)**2)),s.rmse)
    same(np.mean(abs(g.actual-g.without)),s.baseMAE)
a=test.sort_values('p')
same(np.minimum(1,np.maximum.accumulate(a.p.values*np.arange(6,0,-1))),a.holm)
print('PASS forecast chronology, errors and Holm')
