from ml14 import *
def comparisons():
    return [(m,ref) for m in trees for ref in ['mean','base','all8','reg',m+'_m']]+[('xgb','blocked')]
def draw_losses(calendar,k):
    n=len(calendar)
    a=np.vstack([calendar,calendar[:k]])
    cum=np.vstack([np.zeros(a.shape[1]),a.cumsum(axis=0)])
    start=np.random.default_rng(4001).integers(n,size=(10000,(n+k-1)//k))
    length=np.minimum(k,n-k*np.arange(start.shape[1]))
    rows=[]
    for s in np.split(start,50):
        total=(cum[s+length]-cum[s]).sum(1)
        assert np.all(total[:,-1]>0)
        rows.append(total[:,:-1]/total[:,-1,None])
    return np.concatenate(rows)
def score(tag):
    panel=pd.read_csv(D/f'{tag}.csv')
    cal=pd.Index(sorted(panel.signal.unique()))
    rows=[];tests=[];stability=[]
    for name in labels:
        g=panel[panel.target==name].sort_values('signal')
        y=g.actual.values
        preds=g[versions].to_numpy()
        loss=(preds-y[:,None])**2
        mse=loss.mean(0)
        indices=cal.get_indexer(g.signal)
        for i,m in enumerate(versions):
            rows.append([tag,name,m,len(g),g.signal.iloc[0],g.signal.iloc[-1],mse[i],np.sqrt(mse[i]),
                *[100*(1-mse[i]/mse[j]) for j in range(4)],auc(y,preds[:,i]) if name in ['reversal','up_entry'] else np.nan])
        yr=g.signal.str[:4]
        for section,groups in [('year',yr),('offset',indices%5)]:
            for part in sorted(set(groups)):
                take=groups==part
                e=loss[take].mean(0)
                for i,m in enumerate(versions):
                    stability.append([tag,name,m,section,part,sum(take),e[i],100*(1-e[i]/e[0]),100*(1-e[i]/e[2])])
        if name not in targets:continue
        data=np.zeros((len(cal),len(versions)+1))
        data[indices,:-1]=loss
        data[indices,-1]=1
        for k in [21,63]:
            b=draw_losses(data,k)
            for m,ref in comparisons():
                i=versions.index(m);j=versions.index(ref)
                d=mse[j]-mse[i]
                delta=b[:,j]-b[:,i]
                effect=100*d/mse[j]
                lo,hi=np.quantile(100*delta/b[:,j],[.025,.975])
                p=(1+np.sum(delta-d>=d))/(len(b)+1)
                tests.append([tag,k,name,m,ref,len(g),effect,lo,hi,p])
    return rows,tests,stability
def run():
    results=[score(tag) for tag in ['observed','supplemental']]
    for i,(name,fields) in enumerate([
            ('scores','tag target model n start end mse rmse vs_mean vs_base vs_all8 vs_reg auc'),
            ('tests','tag block target model ref n gain low high p'),
            ('stability','tag target model split part n mse vs_mean vs_all8')]):
        df=pd.DataFrame([r for v in results for r in v[i]],columns=fields.split())
        if name=='tests':
            assert (df.groupby(['tag','block']).size()==84).all()
            df['holm']=df.groupby(['tag','block']).p.transform(lambda v:holm(v.to_numpy()))
        df.to_csv(R/f'{name}.csv',index=False)
if __name__=='__main__':run()
