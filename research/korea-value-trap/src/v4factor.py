"""R013-015. No RF deduction on a self-financing spread. Calendar lags."""
from v4base import *
F=['MKT_RF','SMB','HML','RMW','CMA','WML']
def fit(y,x,lag):
    mask=np.isfinite(y)&np.isfinite(x).all(axis=1)
    design=x[mask];r=y[mask]
    n,k=design.shape
    if n<=k+1 or np.linalg.matrix_rank(design)<k: return None
    inv=np.linalg.inv(design.T@design)
    beta=np.linalg.lstsq(design,r,rcond=None)[0]
    resid=r-design@beta
    scores=np.zeros_like(x)
    scores[mask]=resid[:,None]*design
    meat=scores.T@scores
    for j in range(1,lag+1):
        w=scores[:-j].T@scores[j:]
        meat+=(1-j/(lag+1))*(w+w.T)
    cov=n/(n-k)*inv@meat@inv
    se=np.sqrt(np.maximum(np.diag(cov),0))
    adj=1-(resid@resid)/(n-k)/np.var(r,ddof=1)
    return beta,se,adj,mask,np.linalg.cond(design)
def source():
    f=pd.read_csv(INPUT/'woo/factors_monthly_kr_ff5.csv')
    assert not f.month.duplicated().any()
    assert (f.MKT-f.RF-f.MKT_RF).abs().max()<.00011
    f[f.columns[1:]]=f[f.columns[1:]]/100
    return f
def target(spec):
    g=tab('returns',WORK/'long').query("spec==@spec and basis=='tr'").reset_index(drop=True)
    g=g.merge(source(),on='month',how='left',validate='1:1')
    assert len(g)==(114 if spec=='broad' else 115) and g[F].notna().all().all()
    g['QD']=g.DR-g.DW
    g['QS']=g.SR-g.SW
    g['DDD']=g.QD-g.QS
    g['deep_shallow']=(g.DR+g.DW-g.SR-g.SW)/2
    for p in ['P0','P2','P3']:
        g[p+'ex']=g[p]-g.RF
    g['P32']=g.P3-g.P2
    g['P32net']=(g.P3_10-g.P2_10).where(~g.restarted|(g.index==0))
    if spec in ['strict','expanded']:
        s=tab('matched',WORK/'long').query("spec==@spec")[['month','sim32']]
        g=g.merge(s,how='left',on='month',validate='1:1')
    return g
def run():
    estimates=[];data=[];drops=[];counts=[]
    for spec in ['strict','expanded','first','broad']:
        g=target(spec)
        data.append(g)
        for k in F:g['Hx'+k]=g.H*g[k]
        sets={'CAPM':F[:1],'FF3':F[:3],'FF5':F[:5],'FF5M':F,'interactions':F+['Hx'+k for k in F],'state':F+['Hx'+k for k in F]+['H']}
        for dep in ['QD','QS','DDD','deep_shallow','P0ex','P2ex','P3ex','P32','P32net','sim32']:
            if dep not in g:continue
            for model,columns in sets.items():
                X=g[columns].copy()
                X.insert(0,'const',1.)
                for lag in [3,6,12,24]:
                    fit0=fit(g[dep].to_numpy(),X.to_numpy(),lag)
                    if fit0 is None:continue
                    b,se,adj,mask,cond=fit0
                    n=mask.sum()
                    v=X[mask].mean().to_numpy()*b
                    assert abs(v.sum()-g.loc[mask,dep].mean())<1e-9
                    for j,name in enumerate(X.columns):
                        estimates.append([spec,dep,model,lag,n,g.H[mask].sum(),name,b[j],se[j],b[j]-1.96*se[j],b[j]+1.96*se[j],b[j]/se[j] if se[j]>1e-12 else np.nan,adj,v[j],cond])
            if dep in ['P32net','sim32','DDD','QD']:
                for period in ['all','2020-21',*sorted(g.month.str[:4].unique())]:
                    omit=g.month.str[:4].isin(['2020','2021']) if period=='2020-21' else g.month.str[:4].eq(period)
                    y=g[dep].where(~omit).to_numpy()
                    for label,xx in [('mean',[]),('FF5M',F)]:
                        b,s,a,ok,c=fit(y,np.column_stack((np.ones(len(g)),g[xx].to_numpy())),12)
                        drops.append([spec,dep,period,label,ok.sum(),g.H[ok].sum(),12*b[0],12*(b[0]-1.96*s[0]),12*(b[0]+1.96*s[0])])
    est=pd.DataFrame(estimates,columns='spec target model lag n H1 term coef se lo hi t adj_R2 contribution condition'.split())
    put(est,'regressions')
    put(est.query("term=='const' and lag==12"),'alpha')
    put(pd.concat(data,ignore_index=True),'regression_input')
    put(pd.DataFrame(drops,columns='spec target omitted model n H1 scaled12 lo hi'.split()),'exclude')
    print(est.query("spec=='strict' and term=='const' and lag==12 and target in ['P32net','sim32'] and model=='FF5M'").round(6).to_string(index=False))
if __name__=='__main__':run()
