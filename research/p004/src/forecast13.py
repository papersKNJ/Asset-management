from breadth13 import *
added=breadth+['all8']
models=['mean','base']+added
binary=['reversal','up_entry']
down_targets=targets[:3]+binary
def fit(X,Y,Z):
    mu=X.mean(0);sd=X.std(0)
    assert sd.min()>0
    xe=np.column_stack([np.ones(len(X)),(X-mu)/sd])
    ze=np.column_stack([np.ones(len(Z)),(Z-mu)/sd])
    b,_,rank,_=np.linalg.lstsq(xe,Y,rcond=None)
    assert rank==xe.shape[1]
    return ze@b
def walk(panel):
    frames=[]
    inputs=panel[base+breadth].to_numpy()
    for month,g in panel.groupby(panel.signal.str[:7]):
        first=g.signal.iloc[0]
        train=(panel.exit<first).to_numpy()
        if train.sum()<252:continue
        for down in (False,True):
            ds='down' if down else 'daily'
            eligible=panel.down.values if down else np.ones(len(panel),bool)
            train_ix=np.flatnonzero(train&eligible)
            test_ix=g.index[eligible[g.index]].to_numpy()
            if not len(test_ix):continue
            fields=down_targets if down else targets[:3]
            y=panel[fields].to_numpy()[train_ix]
            assert np.isfinite(y).all()
            block=panel.iloc[test_ix][['signal','entry','exit']+fields]
            frame=block.melt(id_vars=['signal','entry','exit'],var_name='target',value_name='actual')
            frame['scope']=ds
            frame['train_n']=len(train_ix)
            frame['last_exit']=panel.exit.iloc[train_ix[-1]]
            frame['mean']=np.repeat(y.mean(0),len(test_ix))
            for model in models[1:]:
                ids=list(range(len(base)))
                if model=='all8':ids=list(range(inputs.shape[1]))
                elif model!='base':ids+=[len(base)+breadth.index(model)]
                pred=fit(inputs[train_ix][:,ids],y,inputs[test_ix][:,ids])
                if down:pred[:,3:]=np.clip(pred[:,3:],0,1)
                frame[model]=pred.T.ravel()
            frames.append(frame)
    return pd.concat(frames,ignore_index=True)
def auc(y,x):
    n=y.sum()
    return (pd.Series(x).rank().values[y==1].sum()-n*(n+1)/2)/(n*(len(y)-n))
def resample(data,k):
    # Prefix sums over the signal calendar preserve days with no binary observation.
    n=len(data)
    cum=np.vstack([np.zeros(data.shape[1]),np.cumsum(np.vstack([data,data[:k]]),axis=0)])
    starts=np.random.default_rng(4001).integers(n,size=(10000,(n+k-1)//k))
    length=np.minimum(k,n-np.arange(starts.shape[1])*k)
    draws=[]
    for a in np.split(starts,50):
        v=(cum[a+length]-cum[a]).sum(1)
        assert v[:,-1].min()>0 and v[:,0].min()>0
        draws.append(np.column_stack([v[:,1:-1]/v[:,-1,None],100*v[:,1:-1]/v[:,0,None]]))
    return np.concatenate(draws)
def evaluate(tag,panel,fc):
    res=[];stats=[];slices=[];annual=[]
    days=fc.signal.drop_duplicates().sort_values().to_list()
    for (scope,t),g in fc.groupby(['scope','target']):
        g=g.sort_values('signal')
        y=g.actual.values
        losses=(g[models].values-y[:,None])**2
        mse=losses.mean(0)
        for i,model in enumerate(models):
            stats.append([tag,scope,t,model,len(g),g.signal.iloc[0],g.signal.iloc[-1],mse[i],np.sqrt(mse[i]),
                         100*(1-mse[i]/mse[1]),100*(1-mse[i]/mse[0]),auc(y,g[model].values) if t in binary else np.nan])
        ids=pd.Index(days).get_indexer(g.signal)
        for off in range(5):
            e=losses[ids%5==off].mean(0)
            slices.append([tag,scope,t,off,sum(ids%5==off),*[100*(1-z/e[1]) for z in e[2:]]])
        for yr in sorted(set(g.signal.str[:4])):
            take=(g.signal.str[:4]==yr).values
            e=losses[take].mean(0)
            annual.append([tag,scope,t,yr,take.sum(),*[100*(1-z/e[1]) for z in e[2:]]])
        if (scope=='daily' and t in targets[:3]) or t=='reversal':
            a=np.zeros((len(days),len(added)+2))
            dif=losses[:,1,None]-losses[:,2:]
            a[ids]=np.column_stack([losses[:,1],dif,np.ones(len(dif))])
            for k in [21,63]:
                b=resample(a,k)
                obs=dif.mean(0)
                p=(1+(b[:,:len(added)]-obs>=obs).sum(0))/(1+len(b))
                lo,hi=np.quantile(b[:,len(added):],[.025,.975],axis=0)
                for j,m in enumerate(added):
                    res.append([tag,k,t,m,len(g),100*obs[j]/mse[1],lo[j],hi[j],p[j]])
    df=pd.DataFrame(res,columns='tag block target model n gain_pct low high p'.split())
    df['holm']=df.groupby('block').p.transform(lambda x:holm(x.to_numpy()))
    assert len(df)==72
    return [df,pd.DataFrame(stats,columns='tag scope target model n start last mse rmse gain_pct gain_vs_mean auc'.split()),
        pd.DataFrame(slices,columns=['tag','scope','target','offset','n']+added),
        pd.DataFrame(annual,columns=['tag','scope','target','year','n']+added)]
def bins(tag,g):
    rows=[]
    for scope,d in [('daily',g),('down',g[g.down])]:
        for i,h in d.groupby(np.searchsorted([.4,.6,.8],d.decline,side='right')):
            rows.append([tag,scope,i,len(h),h.down.sum(),h.decline.mean(),h.reversal.mean(),h.up_entry.mean(),h.market5.mean(),h.raw.mean(),h.hedged.mean(),(h.raw>0).mean(),(h.hedged>0).mean()])
    return pd.DataFrame(rows,columns='tag scope bin n down_n avg_decline reversal up_entry market5 raw hedged raw_win hedged_win'.split())
def run():
    allresults=[]
    for tag in ['observed','supplemental']:
        g=pd.read_csv(D/f'{tag}.csv')
        fc=walk(g)
        assert (fc.last_exit<fc.signal).all()
        fc.to_csv(D/f'{tag}_forecasts.csv',index=False)
        allresults.append([*evaluate(tag,g,fc),bins(tag,g)])
        print(tag,len(fc),flush=True)
    for name,frames in zip(['tests','scores','offsets','annual','bins'],zip(*allresults)):
        pd.concat(frames).to_csv(R/(name+'.csv'),index=False)
if __name__=='__main__':run()
