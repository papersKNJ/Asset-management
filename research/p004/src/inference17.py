from sort17 import *
from functools import lru_cache
@lru_cache(maxsize=16)
def blocks(n,k):
    start=np.random.default_rng(4001).integers(n,size=(10000,(n+k-1)//k))
    index=((start[:,:,None]+np.arange(k))%n).reshape(10000,-1)[:,:n]
    return index.astype(np.int16)
def result(x,k,one=False):
    n=len(x);mean=x.mean()
    b=x[blocks(n,k)].mean(1)
    p=(1+np.sum(b-mean>=mean if one else np.abs(b-mean)>=abs(mean)))/10001
    lo,hi=np.quantile(b,[.025,.975])
    return dict(n=n,mean=mean,low=lo,high=hi,p=p,positive=(x>0).mean(),sd=x.std(ddof=1))
def adjust(x):
    ix=np.argsort(x)
    return np.minimum(1,np.maximum.accumulate(x[ix]*np.arange(len(x),0,-1)))[ix.argsort()]
def run():
    m=pd.read_csv(D/'monthly.csv');f=pd.read_csv(D/'interaction.csv')
    tests=[];inter=[];sens=[];years=[]
    for tag in tags:
        sub=m[m.observed] if tag=='observed' else m
        for (trait,case),g in sub.groupby(['trait','scenario']):
            for target in targets:
                a=g.pivot(index='entry',columns='side',values=target).sort_index()
                assert a.notna().all().all()
                x=(a.high-a.low).values
                meta=dict(tag=tag,trait=trait,target=target,start=a.index.min(),end=a.index.max())
                sens.append(dict(**meta,scenario=case,n=len(x),low_group=a.low.mean(),high_group=a.high.mean(),gap=x.mean()))
                if case!='base':continue
                for block in [3,6,12]:
                    for stat,y in [('gap',x),('low',a.low.values),('high',a.high.values)]:
                        tests.append(dict(**meta,stat=stat,block=block,**result(y,block,stat!='gap')))
                yr=a.index.str[:4]
                for y in sorted(set(yr)):
                    years.append(dict(**meta,year=y,omit_gap=x[yr!=y].mean(),only_gap=x[yr==y].mean()))
        for (trait,spec),g in (f[f.observed] if tag=='observed' else f).groupby(['trait','spec']):
            inter.append(dict(tag=tag,spec=spec,trait=trait,**result(g.coef.values,6)))
    t=pd.DataFrame(tests)
    t['family']=np.where(t.stat=='gap','two_sided','positive')
    t['holm']=t.groupby(['tag','block','family']).p.transform(lambda v:adjust(v.values))
    i=pd.DataFrame(inter)
    i['holm']=i.groupby('tag').p.transform(lambda v:adjust(v.values))
    for df,name in [(t,'tests'),(i,'interactions'),(pd.DataFrame(sens),'sensitivity'),(pd.DataFrame(years),'years')]:
        df.to_csv(R/f'{name}.csv',index=False)
    print(t[t.block==6].groupby(['tag','family']).agg(n=('p','size'),p=('p','min'),holm=('holm','min'),count=('holm',lambda v:(v<=.05).sum())))
if __name__=='__main__':run()
