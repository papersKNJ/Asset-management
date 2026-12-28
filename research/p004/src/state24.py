"""Two observed regimes. Hold the regime fixed within each IRF; do not infer structural causality."""
from models24 import R,D,read,np,pd,same,deps,sm,design
from hedge22 import holm
def one(x,y,reg,unit):
    a=x[reg];b=y[reg]
    coef,_,rank,_=np.linalg.lstsq(a,b,rcond=None)
    assert rank==5 and len(a)>6
    u=b-a@coef
    mat=coef[1:].T
    root=np.max(abs(np.linalg.eigvals(mat)))
    sd=np.sqrt((u[:,0]@u[:,0])/(len(u)-5))
    impact=(u.T@u[:,0])/(u[:,0]@u[:,0])*unit
    ir=[impact]
    for _ in range(12):ir.append(mat@ir[-1])
    ir=np.array(ir)
    out=np.stack([ir[0]]+[ir[1:h+1].sum(axis=0) for h in [1,3,6,12]])
    return root,sd,out
def state(m,port,dep,shock,tab,diag):
    z=m[[shock,'turn','index',port+'_'+dep]].values
    sd=z[:,0].std(ddof=1)
    x=np.column_stack([np.ones(len(z)-1),z[:-1]])
    y=z[1:]
    flag=x[:,1]>0
    full=np.column_stack([x,x*flag[:,None]])
    fit=sm.OLS(y[:,-1],full).fit(cov_type='HAC',cov_kwds={'use_correction':True,'maxlags':4})
    wald=fit.wald_test(np.eye(10)[6:],scalar=True,use_f=False)
    obs=[one(x,y,flag==b,sd) for b in [0,1]]
    rng=np.random.default_rng(4024)
    sims=[];roots=[]
    for _ in range(2000):
        ix=((rng.integers(len(x),size=((len(x)+5)//6,1))+np.arange(6))%len(x)).ravel()[:len(x)]
        vals=[one(x[ix],y[ix],flag[ix]==b,sd) for b in [0,1]]
        sims.append(np.stack([a[2] for a in vals]))
        roots.append([a[0] for a in vals])
    sims=np.array(sims)
    assert np.isfinite(sims).all()
    for i,b in enumerate(['down','up','up_minus_down']):
        if i<2:
            diag.append([shock,port,dep,b,(flag==i).sum(),obs[i][0],obs[i][1],sd,
                         (np.array(roots)[:,i]>=1).sum(),wald.pvalue])
            v=obs[i][2];sim=sims[:,i]
        else:
            v=obs[1][2]-obs[0][2];sim=sims[:,1]-sims[:,0]
        lo,hi=np.quantile(sim,[.025,.975],axis=0)
        for k,h in enumerate([0,1,3,6,12]):
            for j,target in enumerate(['concentration','turn_gap','market','pnl']):
                tab.append([shock,port,dep,b,h,target,v[k,j],lo[k,j],hi[k,j]])
def paired(m):
    sets=[('all','all'),('all','both'),('both','all'),('both','both'),('both','common'),('both','neutral'),('both','no26')]
    results=[]
    for dep in deps:
        paths=[]
        for v,port in sets:
            name=port+'_'+dep
            s=v+'_hhi'
            X=design(m,s,name).iloc[1:-6]
            y=m[name].rolling(6).sum().shift(-6).loc[X.index]
            paths.append((X.values,y.values,X.columns.get_loc(s)))
        rng=np.random.default_rng(4124)
        ids=np.arange(len(X))
        out=[]
        for j in range(2001):
            ix=ids if not j else ((rng.integers(len(X),size=((len(X)+5)//6,1))+np.arange(6))%len(X)).ravel()[:len(X)]
            out.append([np.linalg.lstsq(x[ix],y[ix],rcond=None)[0][k] for x,y,k in paths])
        out=np.array(out)
        for a,b in [(1,0),(2,0),(3,0),(4,3),(5,4),(6,4),(5,0)]:
            diff=out[:,a]-out[:,b]
            results.append([dep,*sets[a],*sets[b],diff[0],*np.quantile(diff[1:],[.025,.975])])
    pd.DataFrame(results,columns='dep signal_a holdings_a signal_b holdings_b diff low high'.split()).to_csv(R/'paired.csv',index=False)
def main():
    m=read(D/'analysis.csv')
    rows=[];diag=[]
    for v,port in [('all','all'),('both','both'),('both','neutral')]:
        for dep in deps:state(m,port,dep,v+'_hhi',rows,diag)
    t=pd.DataFrame(diag,columns='shock portfolio dep state n radius innovation_sd impulse unstable_boot wald_p'.split())
    t['adj']=np.repeat(holm(t.wald_p.values[::2]),2)
    t.to_csv(R/'state_diagnostics.csv',index=False)
    pd.DataFrame(rows,columns='shock portfolio dep state h target effect low high'.split()).to_csv(R/'state.csv',index=False)
    paired(m)
    print(t.round(3).to_string(index=False))
if __name__=='__main__':main()
