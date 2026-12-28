"""Run from P001. No option or price data outside the R002 date range used as outcomes."""
from pathlib import Path
import numpy as np,pandas as pd,scipy,sys,hashlib,statsmodels,pyarrow
from scipy.special import ndtr
out=Path('runs/R020')
root=Path(sys.argv[1])/'data/interim'
def log(f): print(f.name,hashlib.sha256(f.read_bytes()).hexdigest())
def parquet(k,**kw):
    f=root/(k+'.parquet')
    log(f)
    return pd.read_parquet(f,**kw)
def save(df,k):df.to_csv(out/(k+'.csv'),index=False)
print(sys.version,np.__version__,pd.__version__,scipy.__version__,statsmodels.__version__,pyarrow.__version__)
log(Path(__file__))
f=Path('runs/R002/states.csv')
log(f)
states=pd.read_csv(f,parse_dates=['date']).set_index('date')
stop=states.index.max()
s=parquet('k200_ohlc').sort_index().loc[:stop,'close']
vk=parquet('vkospi').sort_index().close
rates=parquet('rates').sort_index()['CD(91일)'].reindex(s.index).shift()/100
r=np.log(s).diff()
assert (s.loc[states.index.min():].index==states.index).all() and s.index.is_unique
o=parquet('k200_options',columns='date cp expiry strike close volume'.split(),filters=[('kind','=','monthly'),('date','<=',stop)])
assert not o.duplicated(['date','cp','expiry','strike']).any()
o['d']=(o.expiry-o.date).dt.days
o['sg']=np.where(o.cp=='C',1.,-1.)
o['S']=o.date.map(s)
dist=(o.strike/o.S-1)*o.sg
vol=o.loc[o.d.between(7,60)&dist.between(.02,.08)].groupby(['date','cp']).volume.sum().unstack()
assert (vol.index==s.loc[o.date.min():].index).all() and vol.notna().all().all()
l=np.log1p(vol.min(axis=1))
dry=l.shift().rolling(20).mean()-l
o=o[(o.date>=states.index.min())&o.d.between(1,90)&(o.volume>0)&(o.close>0)&dist.between(.01,.095)].copy()
o['m']=np.log(o.strike/(o.S*(1+o.sg*.05)))
o=o[o.m.abs()<=.03].copy()
S,K,T,c,y=[v.to_numpy() for v in [o.S,o.strike,o.d/365,o.sg,o.close]]
D=K*np.exp(-o.date.map(rates).to_numpy()*T)
def price(v):
    w=v*np.sqrt(T)
    z=np.log(S/D)/w+.5*w
    return c*(S*ndtr(c*z)-D*ndtr(c*(z-w)))
lo=np.full(len(o),1e-6)
hi=np.full(len(o),8.)
ok=(y>price(lo))&(y<price(hi))
for _ in range(43):
    mid=(lo+hi)/2
    below=price(mid)<y
    lo=np.where(below,mid,lo)
    hi=np.where(below,hi,mid)
o['variance']=((hi+lo)*50)**2
print('option quotes, failed inversion',len(o),(~ok).sum())
o=o[ok].sort_values('m')
keys=['date','d','cp']
def side(mask,keep):
    return o[mask].drop_duplicates(keys,keep=keep).set_index(keys)[['strike','m','variance','volume','close']]
legs=side(o.m<=0,'last').join(side(o.m>=0,'first'),how='inner',suffixes=('L','R'))
w=(-legs.mL/(legs.mR-legs.mL)).fillna(0)
legs['varK']=legs.varianceL*(1-w)+legs.varianceR*w
g=legs.varK.unstack().dropna().reset_index().sort_values('d')
near=g[g.d<=30].drop_duplicates('date',keep='last').set_index('date')
far=g[g.d>=30].drop_duplicates('date',keep='first').set_index('date')
u=near.join(far,how='inner',suffixes=('L','R'))
w=((30-u.dL)/(u.dR-u.dL)).fillna(0)
for cp in 'CP':
    u[cp+'iv']=np.sqrt(((1-w)*u.dL*u[cp+'L']+w*u.dR*u[cp+'R'])/30)
u['iv30']=(u.Civ+u.Piv)/2
u['sk30']=u.Piv-u.Civ
key=pd.concat([u[['dL','dR']].stack().rename('d').reset_index()[['date','d']]]).drop_duplicates()
save(legs.reset_index().merge(key,on=['date','d']),'brackets')
x=pd.DataFrame({str(n):np.log((r*r*252).rolling(n).mean().clip(lower=1e-8)) for n in [1,5,22]})
x['const']=1.
X=x.to_numpy()
def har(i):
    j=np.arange(max(22,i-22-1260+1),i-22+1)
    A=X[j]
    y=X[j+22,2]
    assert len(j)>=500 and j[-1]+22==i
    b=np.linalg.lstsq(A,y,rcond=None)[0]
    return 100*np.sqrt(np.exp(X[i]@b)*np.exp(y-A@b).mean())
market=pd.DataFrame(dict(ret=r*100,ab=r.abs()*100,rv=100*np.exp(x['22']/2),vk=vk,dry=dry,logvol=l,spot=s,rate=rates)).reindex(states.index)
market['har']=[har(i) for i in s.index.get_indexer(states.index)]
market['cyc']=1-states.C
market['post']=(market.index.year>=2021).astype(int)
market=market.join(u)
assert market[['har','ret','vk','cyc']].notna().all().all()
print('missing',market.isna().sum())
save(market.reset_index(),'market')
print('market by year',market.groupby(market.index.year)[['cyc','iv30','vk']].count())
