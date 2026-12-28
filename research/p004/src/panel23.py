"""FWL panel with two-way clustered inference and issuer/date fixed effects."""
from data23 import R,D,pd,np,base,deps,same
from models23 import std,adjust
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import t
def remove(x,ids):
    from scipy.sparse.linalg import lsmr
    from scipy.sparse import hstack
    mat=hstack([coo_matrix((np.ones(len(g)),(np.arange(len(g)),g))) for g in ids]).tocsr()
    z=x.copy()
    for j,v in enumerate(x.T):
        b=lsmr(mat,v,atol=1e-14,btol=1e-14,maxiter=3000)
        assert b[1]!=7
        z[:,j]-=mat@b[0]
    assert abs(mat.T@z).max()<1e-5
    return z
def drop_singletons(p):
    while True:
        ix=(p.groupby('ticker').ym.transform('size')>1)&(p.groupby('fe').ym.transform('size')>1)
        if ix.all():return p
        p=p[ix].copy()
def fe_design(p,z,case,cols):
    sub=p.dropna(subset=['size','mom','liq']).copy()
    if case in ['common','industry']:sub=sub.dropna(subset=['sector']).copy()
    sub['fe']=sub.ym.astype(str)
    if case=='industry':sub['fe']+='_'+sub.sector
    sub=drop_singletons(sub)
    factors=std(z[cols].shift(int(case=='prior')).loc[sorted(sub.ym.unique())])
    xx=factors.loc[sub.ym].values*sub.high.values[:,None]
    x=np.column_stack([xx,sub.high.values,std(sub[['size','mom','liq']]).values])
    ids=[pd.factorize(sub[k])[0] for k in ['ticker','fe','ym']]
    return sub,x,ids
def regress(p,z,case,cols,focus):
    sub,x,ids=fe_design(p,z,case,cols)
    n=len(x)
    fe1,fe2,month=ids
    n1,n2=fe1.max()+1,fe2.max()+1
    graph=coo_matrix((np.ones(n),(fe1,fe2+n1)),shape=(n1+n2,n1+n2))
    rank=n1+n2-connected_components(graph,directed=False,return_labels=False)
    w=remove(np.column_stack([x,sub[deps].values]),ids[:2])
    X,Y=w[:,:-2],w[:,-2:]
    assert np.linalg.matrix_rank(X)==X.shape[1]
    inv=np.linalg.inv(X.T@X)
    b=inv@X.T@Y
    resid=Y-X@b
    def meat(v,g):
        sums=np.zeros((g.max()+1,v.shape[1]))
        np.add.at(sums,g,v)
        return (sums.T@sums)*len(sums)/(len(sums)-1)
    result=[]
    assert not sub.duplicated(['ticker','ym']).any()
    df=min(n1-1,month.max())
    for j,dep in enumerate(deps):
        v=X*resid[:,j,None]
        cov=inv@(meat(v,fe1)+meat(v,month)-meat(v,np.arange(n)))@inv*(n-1)/(n-X.shape[1]-rank)
        for col in focus:
            i=cols.index(col)
            assert cov[i,i]>0
            se=np.sqrt(cov[i,i]);a=b[i,j];ci=t.ppf(.975,df)*se
            result.append([case,dep,col,len(sub),n1,month.max()+1,rank,df,a,se,a-ci,a+ci,2*t.sf(abs(a/se),df)])
    return result
def main():
    p=pd.read_csv(D/'panel.csv',dtype={'ticker':str,'sector':str})
    z=pd.read_csv(D/'factors.csv').set_index('ym')
    rows=[]
    for name in ['main','common','industry','prior']:
        rows+=regress(p,z,name,base,base)
        rows+=regress(p,z,name,['individual' if v=='foreign' else v for v in base],['individual'])
    q=pd.DataFrame(rows,columns='spec dep variable n tickers months fe_rank df effect se low high p'.split())
    adjust(q,['spec']).to_csv(R/'panel.csv',index=False)
    print(q.groupby('spec')[['n','tickers','months']].first())
if __name__=='__main__':main()
