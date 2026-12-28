from risk15 import *
from score14 import draw_losses,holm,auc

def evaluate(g,model):
    y=g.y.values;v=g.V.values
    get=lambda key:g[model+'_'+key].values
    def diag(a,b):
        return dict(actual_mean=a.mean(),forecast_mean=b.mean(),rmse=np.sqrt(np.mean((a-b)**2)))
    if model!='qr':
        s=get('V')
        ratio=v/s
        yield 'V',ratio-1-np.log(ratio),diag(np.sqrt(v),np.sqrt(s))
        for key,b in zip(fields[1:4],probs(y).T):
            p=get(key)
            yield key,(p-b)**2,dict(**diag(b,p),count=int(b.sum()),auc=auc(b,p) if b.std()>0 else np.nan)
    for k,a in [('05',.05),('10',.10)]:
        q=get('q'+k);hit=y<=q
        tail=np.maximum(q-y,0)
        d=dict(count=hit.sum(),coverage=hit.mean(),hit_mean=y[hit].mean() if hit.any() else np.nan)
        yield 'q'+k,tail+a*(y-q),dict(**d,forecast_mean=q.mean())
        if model=='qr':continue
        e=get('e'+k)
        assert (e<0).all() and (e<=q+1e-10).all()
        pseudo=q-tail/a
        yield 'e'+k,pseudo/e+np.log(-e)-1,dict(**d,forecast_mean=e.mean(),actual_mean=pseudo.mean(),
                                                es_gap=(pseudo-e).mean(),hit_forecast=e[hit].mean() if hit.any() else np.nan)

def run():
    scores=[];tests=[];stability=[]
    for tag in tags:
        f=pd.read_csv(D/f'{tag}.csv')
        for name,g in f.groupby('target'):
            n=len(g);year=g.signal.str[:4].values
            loss={}
            for m in models+['qr']:
                for key,a,info in evaluate(g,m):
                    loss[m,key]=a
                    scores.append(dict(tag=tag,target=name,model=m,metric=key,n=n,loss=a.mean(),**info))
                    for split,labels in [('year',year),('offset',np.arange(n)%5)]:
                        for part in np.unique(labels):
                            take=labels==part
                            stability.append([tag,name,m,key,split,part,take.sum(),a[take].mean()])
            pairs=[(m,ref,key) for m in ['forest','boost'] for ref in ['hist','stat'] for key in fields]
            matrix=np.column_stack([loss[ref,key]-loss[m,key] for m,ref,key in pairs]+[np.ones(n)])
            for block in [21,63]:
                boot=draw_losses(matrix,block)
                for j,(m,ref,key) in enumerate(pairs):
                    delta=matrix[:,j].mean()
                    b=boot[:,j]
                    p=(1+sum(b-delta>=delta))/(len(b)+1)
                    lo,hi=np.quantile(b,[.025,.975])
                    pct=100*delta/loss[ref,key].mean() if not key.startswith('e') else np.nan
                    tests.append([tag,block,name,m,ref,key,n,delta,pct,lo,hi,p])
            print(tag,name,n,flush=True)
    t=pd.DataFrame(tests,columns='tag block target model ref metric n gain pct low high p'.split())
    t['holm']=t.groupby(['tag','block']).p.transform(lambda v:holm(v.to_numpy()))
    t['pass_both']=t.groupby(['tag','block','target','model','metric']).holm.transform('max')<=.05
    t.to_csv(R/'tests.csv',index=False)
    pd.DataFrame(scores).to_csv(R/'scores.csv',index=False)
    pd.DataFrame(stability,columns='tag target model metric split part n loss'.split()).to_csv(R/'stability.csv',index=False)
    print(t.groupby(['tag','block']).agg(p=('p','min'),holm=('holm','min'),passes=('holm',lambda x:(x<=.05).sum()),both=('pass_both','sum')))
if __name__=='__main__':run()
