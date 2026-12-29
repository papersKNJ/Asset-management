"""Purged expanding-window event risk and QD diagnostics."""
from v4base import *
from v4factor import target,fit
from robust import forecast
from v3analysis import hac
from scipy.special import expit
from scipy.optimize import minimize
def scores(train,y,test):
    # Fixed hyperparameters, no selection on test results.
    u=train.mean(0);s=train.std(0);s[s<1e-10]=1
    x=(train-u)/s;z=(test-u)/s
    X=np.column_stack([np.ones(len(x)),x]);Z=np.column_stack([np.ones(len(z)),z])
    def loss(b):
        p=X@b
        return np.sum(np.logaddexp(0,p)-y*p)+2.5*(b[1:]@b[1:]),X.T@(expit(p)-y)+5*np.r_[0,b[1:]]
    m=minimize(loss,np.zeros(X.shape[1]),jac=True,method='L-BFGS-B')
    assert m.success
    # Logistic gradient boosting, depth one, L2 leaf regularization.
    a=np.full(len(x),np.log(y.mean()/(1-y.mean())))
    b=np.full(len(z),a[0])
    f,c=np.nonzero(np.ones((x.shape[1],9)))
    threshold=np.quantile(x,np.arange(1,10)/10,axis=0)[c,f]
    L=(x[:,f]<=threshold).astype(float).T.copy()
    ok=(L.sum(1)>=12)&(L.sum(1)<=len(x)-12)
    for _ in range(30):
        p=expit(a);w=p*(1-p);r=y-p
        left=L@r;right=r.sum()-left
        wl=L@w;wr=w.sum()-wl
        gain=left**2/(wl+3)+right**2/(wr+3)
        j=np.argmax(np.where(ok,gain,-np.inf))
        lft=.1*left[j]/(wl[j]+3);rgt=.1*right[j]/(wr[j]+3)
        a+=np.where(L[j],lft,rgt)
        b+=np.where(z[:,f[j]]<=threshold[j],lft,rgt)
    return expit(Z@m.x),expit(b)
def ap(y,s):
    # Integral of precision against recall at distinct score thresholds.
    q=pd.DataFrame({'y':y,'s':s}).groupby('s').y.agg(['sum','size']).sort_index(ascending=False)
    if y.sum()==0:return np.nan
    return (q['sum']*q['sum'].cumsum()/q['size'].cumsum()).sum()/y.sum()
def events():
    panel=tab('panel').query("spec=='strict' and month<'2026-12' and value_group in ['D','S']").copy()
    results=tab('outcomes').query("spec=='strict'").copy()
    fields=['month','id','A','B','F','trap','mature','date_target']
    p=panel.merge(results[fields],on=['month','id'],validate='1:1')
    p['D']=p.value_group.eq('D').astype(float)
    p['BM']=np.log(p.bm)
    p['size']=np.log(p.cap)
    p['turn']=np.log(p.adv/p.cap)
    p['age']=(pd.to_datetime(p.cutoff)-pd.to_datetime(p.end)).dt.days
    p['profit_rank']=p.groupby(['sector','month']).profit.rank(pct=True)
    p['risk']=1-p.profit_rank
    p['interaction']=p.D*p.risk
    p['stress']=p.H*p.interaction
    p['full']=p.mature&p.A.notna()&p.B.notna()&p.F.notna()
    # All labels require both outcomes, including true negatives. Keep a six-month confirmation buffer.
    p['maturity']=(pd.to_datetime(p.month+'-01')+pd.offsets.MonthEnd(18)).dt.strftime('%Y%m%d')
    p['maturity']=np.maximum(p.maturity.to_numpy(dtype=object),p.date_target.fillna(0).astype('int64').astype(str).to_numpy(dtype=object))
    cols=['D','BM','size','turn','age','profit_rank','interaction','H','stress']
    frames=[]
    for mon,t in p.groupby('month'):
        cut=t.cutoff.iloc[0]
        a=p[p.full&p.maturity.lt(cut)]
        if len(a)<150 or a.month.nunique()<18 or a.trap.sum()<15:continue
        assert a.month.max()<mon and a.maturity.max()<cut
        assert (a.available.astype(str)<a.cutoff).all()
        test=t[['month','id','name','cutoff','maturity','H','basket','sector','P2','full','trap','A','B','F']].copy()
        test['logit'],test['boost']=scores(a[cols].to_numpy(),a.trap.to_numpy(),t[cols].to_numpy())
        test['base']=a.trap.mean()
        test['n_train']=len(a)
        test['trained_through']=a.month.max()
        test['last_label']=a.maturity.max()
        frames.append(test)
    y=pd.concat(frames,ignore_index=True)
    put(y,'predictions')
    obs=y[y.full].copy()
    stats=[];cal=[]
    for model in ['base','logit','boost']:
        for year,v in [('all',obs),*obs.groupby(obs.month.str[:4])]:
            se=(v[model]-v.trap)**2
            stats.append([model,year,v.month.min(),v.month.max(),v.month.nunique(),len(v),v.trap.sum(),se.mean(),se.groupby(v.month).mean().mean(),ap(v.trap,v[model])])
        bins=pd.cut(obs[model],np.linspace(0,1,6),include_lowest=True)
        cal.append(obs.groupby(bins,observed=True).agg(n=('id','size'),predicted=(model,'mean'),actual=('trap','mean')).rename_axis('interval').reset_index().assign(model=model))
    sc=pd.DataFrame(stats,columns='model year first last months n events brier balanced_brier AP'.split())
    put(sc,'event_scores')
    put(pd.concat(cal,ignore_index=True),'calibration')
    print(sc[sc.year=='all'].round(4))
    panel_checks(p)
    policies(y)
def panel_checks(p):
    rows=[];by_month=[]
    from statsmodels.stats.sandwich_covariance import cov_cluster_2groups
    from statsmodels.regression.linear_model import OLS
    for dep,k in [('A',p.A.notna()),('B',p.B.notna()),('trap',p.full)]:
        a=p[k].copy()
        cols=['D','risk','interaction','size','turn']
        if a.H.nunique()>1:cols+=['stress','risk_H','D_H']
        a['risk_H']=a.H*a.risk;a['D_H']=a.H*a.D
        dummies=pd.get_dummies(a[['month','sector']],drop_first=True,dtype=float)
        x=pd.concat([pd.Series(1.,index=a.index,name='const'),a[cols],dummies],axis=1)
        # Drop linearly dependent nuisance indicators without altering focal coefficients.
        from scipy.linalg import qr
        _,r,piv=qr(x.to_numpy(),mode='economic',pivoting=True)
        selected=sorted(piv[:np.sum(np.abs(np.diag(r))>1e-8)])
        assert set(range(1,len(cols)+1)).issubset(selected)
        x=x.iloc[:,selected]
        model=OLS(a[dep],x).fit()
        cov=cov_cluster_2groups(model,pd.factorize(a.id)[0],pd.factorize(a.month)[0])[0]
        for c in cols:
            i=x.columns.get_loc(c)
            s=np.sqrt(cov[i,i]) if cov[i,i]>0 else np.nan
            v=model.params[c]
            rows.append([dep,c,len(a),a.id.nunique(),a.month.nunique(),a[a.H==1].month.nunique(),v,s,v-1.96*s,v+1.96*s])
        for m,q in a.groupby('month'):
            d=q[q.D==1][dep];s=q[q.D==0][dep]
            if len(d)*len(s)>0:by_month.append([dep,m,len(d),len(s),d.mean(),s.mean(),d.mean()-s.mean()])
    put(pd.DataFrame(rows,columns='label term n firms months H1 estimate se lo hi'.split()),'clustered')
    put(pd.DataFrame(by_month,columns='label month n_D n_S D S difference'.split()),'monthly_checks')
def policies(y):
    t=y[y.P2>0].merge(tab('security')[['id','month','tr']],on=['id','month'],validate='1:1')
    groups=['month','sector','basket']
    for model in ['logit','boost']:
        t[model+'_w']=t.P2*(1-t[model])
        t[model+'_w']*=t.groupby(groups).P2.transform('sum')/t.groupby(groups)[model+'_w'].transform('sum')
        assert np.allclose(t.groupby(groups).P2.sum(),t.groupby(groups)[model+'_w'].sum())
    put(t[['month','id','sector','basket','P2','logit_w','boost_w']],'ml_targets')
    out=[];prev=None
    for mon,a in t.groupby('month'):
        if a.tr.isna().any():prev=None;continue
        b=a.set_index('id')
        w=b[['P2','logit_w','boost_w']]
        gross=w.T@b.tr
        if prev is not None:
            turn=w.subtract(prev,fill_value=0).abs().sum()
            for cost in [0,10,30]:
                net=gross-cost/10000*turn
                out.append([mon,cost,*net.tolist(),net.boost_w-net.logit_w,net.boost_w-net.P2,net.logit_w-net.P2])
        prev=w.mul(1+b.tr,axis=0).div(1+gross,axis=1)
    put(pd.DataFrame(out,columns='month bp P2 logit boost boost_logit boost_P2 logit_P2'.split()),'ml_returns')
def qd():
    g=target('strict')
    m=read(PRO/'macro.csv')
    m['delta']=m.credit.diff(3)
    m['slope']=m.short-m.long
    m['cd3']=m.short.diff(3)
    r=g.merge(read(PRO/'signal.csv'),on=['month','H']).merge(m[['month','delta','slope','cd3']],left_on='observed',right_on='month',suffixes=['','_macro']).sort_values('month').reset_index(drop=True)
    rows=[]
    for i in range(61,len(r)):
        a=r.iloc[:i-1].dropna(subset=['QD'])
        if len(a)<60:continue
        b=a.QD.to_numpy()
        item=[r.month[i],r.observed[i],a.month.iloc[-1],len(b),r.QD[i],b.mean()]
        for model,cols in [('credit',['credit']),('pc',['score']),('ridge',['credit','delta','slope','cd3'])]:
            z=a[cols].to_numpy()
            lam=0
            if model=='ridge':
                lam=min([.1,1,10,100,1000],key=lambda l:np.mean([(forecast(z[:j-1],b[:j-1],z[j],l)-b[j])**2 for j in range(len(b)-18,len(b))]))
            item.append(forecast(z,b,r[cols].iloc[i].to_numpy(dtype=float),lam))
        rows.append(item+[lam])
    q=pd.DataFrame(rows,columns='month observed train_end n actual mean credit pca ridge penalty'.split())
    put(q,'qd_predictions')
    scores=q[['mean','credit','pca','ridge']].sub(q.actual,axis=0).pow(2)
    s=pd.DataFrame({'n':scores.count(),'rmse':np.sqrt(scores.mean()),'R2_vs_mean':1-scores.mean()/scores['mean'].mean()})
    put(s.rename_axis('model').reset_index(),'qd_scores')
    print(s.round(4))
if __name__=='__main__':
    events()
    qd()
