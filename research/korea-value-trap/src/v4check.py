from v4base import *
from v3analysis import hac
def check():
    cal=pd.Index(pd.period_range('2017-05','2026-11',freq='M').astype(str))
    q=tab('qd_predictions')
    assert (q.train_end<=q.observed).all() and (q.train_end<q.month).all()
    h=tab('held').merge(q,on='month',validate='m:1').query("spec=='strict'").copy()
    # Same baskets, move DW to DR only on a positive QD forecast.
    rows=[];prev=None
    for mon,x in h.groupby('month'):
        x=x.set_index('id')
        if x.tr.isna().any():prev=None;continue
        w=x[['P0','P2','P3']].copy()
        for model in ['mean','credit','pca','ridge']:
            w[model]=x.P2 if x[model].iloc[0]>0 else x.P0
        gross=w.T@x.tr
        if prev is not None:
            turn=w.subtract(prev,fill_value=0).abs().sum()
            for bp in [0,10,30]:
                net=gross-turn*bp/10000
                rows.append([mon,bp,*net.tolist(),net.ridge-net['mean'],net.ridge-net.P2,net.ridge-net.P3])
        prev=w.mul(1+x.tr,axis=0).div(1+gross,axis=1)
    r=pd.DataFrame(rows,columns='month bp P0 P2 P3 mean credit pca ridge ridge_mean ridge_P2 ridge_P3'.split())
    put(r,'qd_returns')
    stats=[]
    for y,names in [(r,['ridge_mean','ridge_P2','ridge_P3']),(tab('ml_returns'),['boost_logit','boost_P2','logit_P2'])]:
        for bp,x in y.groupby('bp'):
            for name in names:
                a=x.set_index('month')[name].reindex(cal)
                stats.append([name,bp,a.idxmin(),a.min(),a.idxmax(),a.max(),*hac(a)])
    z=pd.DataFrame(stats,columns='test bp worst minimum best maximum n scaled12 lo hi'.split())
    put(z,'oos_contrasts')
    print(z[z.bp==10].round(5).to_string(index=False))
    q['gain']=(q.actual-q['mean'])**2-(q.actual-q.ridge)**2
    q['error']=q.actual-q.ridge
    put(q.sort_values('gain'),'qd_errors')
    obs=tab('predictions').query('full').copy()
    obs['error']=(obs.boost-obs.trap).abs()
    put(obs.sort_values('error',ascending=False).head(20),'event_errors')
    s=[]
    for test,v in [('ridge',q.set_index('month').gain),('boost_vs_logit',((obs.trap-obs.logit)**2-(obs.trap-obs.boost)**2).groupby(obs.month).mean()),('boost_vs_base',((obs.trap-obs.base)**2-(obs.trap-obs.boost)**2).groupby(obs.month).mean())]:
        n,mu,l,h=hac(v.reindex(cal))
        s.append([test,n,mu/12,l/12,h/12])
    put(pd.DataFrame(s,columns='test months reduction lo hi'.split()),'forecast_error_test')
if __name__=='__main__':check()
