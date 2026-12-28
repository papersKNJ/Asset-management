from momentum19 import *
from inference17 import blocks,adjust
def sr(x,axis=0):return x.mean(axis)/x.std(axis,ddof=1)*np.sqrt(12)
def perf(x):
    c=np.cumsum(x)
    return dict(mean=x.mean(),ann_pct=x.mean()*.12,vol_pct=x.std(ddof=1)*np.sqrt(12)/100,
                sharpe=sr(x),positive=(x>0).mean(),dd_pp=(c-np.maximum.accumulate(np.maximum(c,0))).min()/100,
                tail_bp=np.sort(x)[:max(1,int(.05*len(x)))].mean())
def compare(z,hedge):
    a=[series(z[k],hedge) for k in strategies]
    return np.array([q[0] for q in a]),np.array([q[1] for q in a]),np.array([q[2] for q in a])
def score():
    a=pd.read_csv(D/'monthly.csv')
    v=pd.read_csv(D/'complete.csv')
    scores=[];tests=[];sensitivity=[];realized=[];months=[]
    for (tag,h,style),g in a.groupby(['tag','h','style']):
        dates=g[g.strategy=='mom'].entry.values
        z={name:{col:y[col].values for col in y.columns[6:]} for name,y in g.groupby('strategy')}
        n=len(dates)
        for j,target in enumerate(targets):
            meta=dict(tag=tag,h=h,style=style,target=target,n=n)
            gross,fee,net=compare(z,j)
            base,hi,lo=net
            for k,name in enumerate(strategies):
                scores.append(dict(**meta,strategy=name,gross=gross[k].mean(),fee=fee[k].mean(),turn=z[name]['turnover'].mean(),
                    exposure=z[name]['gross_exposure'].mean(),**perf(net[k])))
            gap=hi-base;inter=gross[1]-gross[2]
            months.append(pd.DataFrame(dict(**meta,entry=dates,net_mom=base,net_high=hi,net_low=lo,gross_add=gross[1]-gross[0],
                                         cost_change=fee[1]-fee[0],net_add=gap,gross_interaction=inter,net_interaction=hi-lo)))
            rec=np.stack([z[k]['rec'] for k in strategies])
            for label,sub in [('base',net),('gross',gross),('double',gross-2*fee),('last_mark',net+rec),
                              ('no2025',net[:,dates<'2025']),('full',net[:,h-1:]),('common48',net[:,11:])]:
                x,y,low=sub
                slope=np.cov(x,y)[0,1]/np.var(x,ddof=1)
                sensitivity.append(dict(**meta,case=label,used=len(x),mom=x.mean(),high=y.mean(),add=(y-x).mean(),
                    interaction=(y-low).mean(),delta_sr=sr(y)-sr(x),slope=slope,alpha=y.mean()-slope*x.mean()))
            if style not in ['ew','vw']:continue
            for block in [6,12,18]:
                ix=blocks(n,block)
                db=sr(hi[ix],1)-sr(base[ix],1)
                for name,val,both,sim in [('net_add',gap.mean(),False,gap[ix].mean(1)),
                                          ('delta_sr',sr(hi)-sr(base),False,db),
                                          ('interaction',inter.mean(),True,inter[ix].mean(1))]:
                    assert np.isfinite(sim).all()
                    p=(1+np.sum(abs(sim-val)>=abs(val) if both else sim-val>=val))/10001
                    l,r=np.quantile(sim,[.025,.975])
                    tests.append(dict(**meta,metric=name,block=block,estimate=val,low=l,high=r,p=p))
    for (tag,h,style),g in v.groupby(['tag','h','style']):
        for key in targets:
            u=g.pivot(index='entry',columns='strategy',values=key)
            assert u.notna().all().all()
            realized.append(dict(tag=tag,h=h,style=style,target=key,n=len(u),mom=u.mom.mean(),high=u.high.mean(),
                        low=u.low.mean(),add=(u.high-u.mom).mean(),interaction=(u.high-u.low).mean()))
    t=pd.DataFrame(tests)
    t['holm']=t.groupby(['tag','metric','block']).p.transform(lambda x:adjust(x.values))
    t['passed']=(t.holm<=.05)&(t.estimate>=t.metric.map({'net_add':20,'delta_sr':.1,'interaction':-np.inf}))
    t['both']=t.groupby(['tag','h','target','style','block']).passed.transform('sum')
    for name,f in [('scores',pd.DataFrame(scores)),('tests',t.drop(columns='both')),('sensitivity',pd.DataFrame(sensitivity)),
                   ('completed',pd.DataFrame(realized)),('comparisons',pd.concat(months))]:
        f.to_csv((D if name=='comparisons' else R)/f'{name}.csv',index=False)
    print(t.query('block==12').groupby(['tag','metric']).agg(n=('p','size'),minp=('p','min'),minholm=('holm','min'),pass_n=('passed','sum')))
if __name__=='__main__':score()
