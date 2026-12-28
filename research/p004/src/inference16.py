from budget16 import *
from score14 import draw_losses,holm

def daily(tag,key):
    df=pd.read_csv(D/f'{tag}_{key}_daily.csv')
    return {k:df.pivot(index='date',columns='model',values=k)[models].values
            for k in ['gross','net','fee','active','stock','index','loan']}

def run():
    results=[]
    for tag in tags:
        for key in targets:
            d=daily(tag,key)
            for case in ['net','gross']:
                x=d[case]
                n=len(x);k=len(models)
                diff=sr(x)-sr(x)[0]
                for block in [21,63]:
                    b=draw_losses(np.column_stack([x,x*x,np.ones(n)]),block)
                    sd=np.sqrt((b[:,k:]-b[:,:k]**2)*n/(n-1))
                    assert (sd>0).all()
                    bs=np.sqrt(252)*b[:,:k]/sd
                    delta=bs-bs[:,0,None]
                    for j,m in enumerate(models[1:],1):
                        lo,hi=np.quantile(delta[:,j],[.025,.975])
                        p=(1+np.sum(delta[:,j]>=2*diff[j]))/10001
                        results.append([tag,key,case,block,m,n,diff[j],lo,hi,p])
    t=pd.DataFrame(results,columns='tag target case block model n delta low high p'.split())
    t['holm']=t.groupby(['tag','case','block']).p.transform(lambda v:holm(v.to_numpy()))
    t['pass_rule']=(t.holm<=.05)&(t.delta>=.1)
    t.to_csv(R/'tests.csv',index=False)
    print(t.groupby(['tag','case','block']).agg(p=('p','min'),holm=('holm','min'),passes=('pass_rule','sum')))
if __name__=='__main__':run()
