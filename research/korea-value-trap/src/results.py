from signals import OUT,save
from portfolio import *
import statsmodels.api as sm
def estimate(x,lag):
    x=np.asarray(x)
    model=sm.OLS(x,np.ones((len(x),1))).fit(cov_type='HAC',cov_kwds={'maxlags':lag,'use_correction':True})
    lo,hi=model.conf_int()[0]*12
    return dict(n=len(x),annual=x.mean()*12,t=model.tvalues[0],lo=lo,hi=hi,lag=lag)
def perf(x):
    r=x.to_numpy()
    nav=np.r_[1,(1+r).cumprod()]
    dd=nav/np.maximum.accumulate(nav)-1
    low=dd.argmin()
    peak=nav[:low+1].argmax()
    recovered=np.where(nav[low:]>=nav[peak])[0]
    return dict(cagr=nav[-1]**(12/len(x))-1 if len(x)>=12 else None,cum=nav[-1]-1,
                vol=x.std()*np.sqrt(12),mdd=dd.min(),peak_to_recovery=(low-peak+recovered[0] if len(recovered) else None),
                worst12=(1+x).rolling(12).apply(np.prod).min()-1)
def report():
    z=pd.read_csv(OUT/'price_returns.csv')
    out=[];stats=[];components=[]
    for spec,x in z.groupby('spec'):
        x=x.copy()
        x['seg']=x.P3.isna().cumsum()
        good=x.dropna(subset=['P3'])
        print(spec,'period',len(x),len(good),x.month.min(),x.month.max())
        for _,g in good.groupby('seg'):
            for bp in [0,10,30]:
                col='' if bp==0 else '_'+str(bp)
                for p in P+['M']:
                    r=g[p+col]
                    diff=r-g['P0'+col]
                    te=diff.std()*np.sqrt(12)
                    out.append(dict(spec=spec,first=g.month.iloc[0],last=g.month.iloc[-1],n=len(g),bp=bp,policy=p,mean12=r.mean()*12,te0=te,ir0=diff.mean()*12/te if te>0 else None,max_w=g[p+'_max'].max(),turn=g[p+'_turn'].mean(),**perf(r)))
        g=good
        for bp in [0,10,30]:
            col='' if bp==0 else '_'+str(bp)
            for pair in ['P3-P2','P3-P0','P3-M','P2-P0','P1-P0','P5-P0','P3-P4']:
                a,b=pair.split('-')
                r=g[a+col]-g[b+col]
                for lag in ([3,6,12,24] if len(g)>=24 and len(g)==len(x) and r.std()>1e-14 else [None]):
                    results=estimate(r,lag) if lag else dict(n=len(r),annual=r.mean()*12)
                    stats.append(dict(spec=spec,bp=bp,pair=pair,monthly=r.mean(),**results))
        d=g.P3-g.P2
        for label,idx in {'all':g.H>=0,'off':g.H==0,'on':g.H==1,'no_2020_21':~g.month.str[:4].isin(['2020','2021']),
             'last60':g.month>='2021-12','exclude_top3':~g.index.isin(d.abs().nlargest(3).index),'no_reset':g.event_count==0}.items():
            y=g[idx]
            if len(y)==0:continue
            components.append(dict(spec=spec,part=label,n=len(y),QD=y.QD.mean(),QS=y.QS.mean(),gross12=(y.P3-y.P2).mean()*12,
             turn12=(y.P3_turn-y.P2_turn).mean()*12,net10_12=(y.P3_10-y.P2_10).mean()*12))
        print(g.assign(delta=d).sort_values('delta')[['month','H','P3','P2','delta']].iloc[[0,-1]])
    for n,o in [('performance',out),('contrasts',stats),('attribution',components)]:
        f=pd.DataFrame(o)
        save(f,n)
        if n=='contrasts':print(f[(f.pair=='P3-P2')&(f.lag.isna()|f.lag.eq(12))].to_string(index=False))
        if n=='attribution':print(f.to_string(index=False))
if __name__=='__main__':report()
