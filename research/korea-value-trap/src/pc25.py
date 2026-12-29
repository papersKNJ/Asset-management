"""R025. Local frozen inputs. Horizon labels, nested tests and sequential decisions."""
import pc24 as old
from pc24 import a,root,pd,np,json,digest,pcs,chi2,norm
from macro23 import score
dest=root/'runs/pc25'
H=(1,3,6,12)
cross=['X12','X13','X23'];sq=['Q1','Q2','Q3'];av=['A1','A2','A3']
dx=['d1','d2','d3'];da=['U1','U2','U3']
# The second list is the block tested conditionally on the first.
design={'linear':([],pcs),'pair':(pcs,cross),'curve':(pcs,sq),'level':(pcs,av),
        'change':(pcs+dx,da),'triple':(pcs+cross,['X123']),'quadratic':(pcs,cross+sq)}
primary=['pair','curve','level','change','triple']
def save(df,key):df.to_csv(dest/(key+'.csv'),index=False,encoding='utf-8-sig')
def table(rows,header,key):
    v=pd.DataFrame(rows,columns=header.split());save(v,key);return v
def maximum(mask,h):
    last=-h; count=0
    for i in np.flatnonzero(mask):
        if i>=last+h:count+=1;last=i
    return count
def features(g,shift=0):
    # Compute the one extra month needed to construct first differences at the left edge.
    f=old.read23('features').set_index('holding_month')
    f.index=pd.PeriodIndex(f.index,freq='M')
    q,_=score(f,pd.period_range(pd.Period(g.month.iat[0],freq='M')-1-shift,pd.Period(g.month.iat[-1],freq='M')-shift,freq='M'))
    arr=q[['pc1_score','pc2_score','pc3_score']].to_numpy()
    assert np.allclose(arr[1:],g[pcs])
    x=g[pcs].reset_index(drop=True).copy()
    x[cross]=np.c_[x.PC1*x.PC2,x.PC1*x.PC3,x.PC2*x.PC3]
    x[sq]=x[pcs]**2;x[av]=x[pcs].abs()
    x[dx]=np.diff(arr,axis=0);x[da]=x[dx].abs()
    x['X123']=x.PC1*x.PC2*x.PC3
    return x
def forward(g,h):
    cols=['D','S','DR','DW','SR','SW']
    z=(1+g[cols]).rolling(h,min_periods=h).apply(np.prod,raw=True).shift(1-h)-1
    z['DS']=z.D-z.S
    z['log']=np.log1p(z.D)-np.log1p(z.S)
    z['robust']=z.DR-z.SR;z['weak']=z.DW-z.SW
    z['DDD']=z.robust-z.weak
    z['end']=g.month.shift(1-h)
    z['month']=g.month
    z['h']=h
    # Telescoping products allocate D-S exactly to the two within-profitability spreads.
    rp=np.full(len(g),np.nan);wp=rp.copy()
    for i in z.index[z.DS.notna()]:
        u=g.iloc[i:i+h]
        assert u.valid.all()
        prefix=np.r_[1.,np.cumprod(1+u.D.values[:-1])]
        suffix=np.r_[np.cumprod(1+u.S.values[:0:-1])[::-1],1.]
        rp[i]=prefix*suffix@u.robust.to_numpy()/2
        wp[i]=prefix*suffix@u.weak.to_numpy()/2
    z['r_part']=rp;z['w_part']=wp
    assert np.allclose(rp+wp,z.DS,equal_nan=True)
    return z
def wild_draws(n,L=12,B=4999):
    w=np.random.default_rng(25042026+L).normal(size=(n+L-1,B))
    sums=np.vstack([np.zeros(B),w.cumsum(axis=0)])
    return (sums[L:]-sums[:-L])/np.sqrt(L)
def nested(y,x,base,extra,draws=None):
    ok=y.notna().to_numpy()
    r=y.values[ok]
    X=np.column_stack([np.ones(len(r)),x.loc[ok,base+extra].values])
    K=1+len(base)
    assert np.linalg.matrix_rank(X)==X.shape[1]
    Q=np.linalg.qr(X,mode='reduced')[0]
    A,B=Q[:,:K],Q[:,K:]
    e=r-A@(A.T@r)
    frac=np.sum((B.T@e)**2)/(e@e)
    p=np.nan
    if draws is not None:
        sim=draws[ok]*(e/np.sqrt(1-np.sum(A*A,axis=1)))[:,None]
        den=(sim*sim).sum(0)-((A.T@sim)**2).sum(0)
        sim_frac=((B.T@sim)**2).sum(0)/den
        p=(1+(sim_frac>=frac).sum())/(1+len(den))
    return frac,p
def regress(g,x,z,h,method,store,draws):
    main=method=='base'
    samples={'all':z.DS.notna()}
    if main:
        samples.update(before2026=z.end.lt('2026-01'),common12=forward(g,12).DS.notna())
    for sample,mask in samples.items():
        full=main and sample=='all'
        for target in (['DS','log','D','S','robust','weak','DDD','r_part','w_part'] if full else ['DS','DDD']):
            y=z[target].where(mask)
            for name,(base,extra) in design.items():
                cols=base+extra
                frac,p=nested(y,x,base,extra,draws if full and target in ['DS','DDD'] else None)
                for L in a.lags if full and target in ['DS','DDD'] else [12]:
                    b,V,ok,adj,_,con,cond=a.fit(y,x[cols],L)
                    key=[method,sample,h,target,name,L,ok.sum()]
                    se=np.sqrt(np.maximum(V.diagonal(),0));t=b/se
                    for j,term in enumerate(['intercept']+cols):
                        store['coef'].append([*key,term,b[j],se[j],b[j]-1.96*se[j],b[j]+1.96*se[j],t[j],2*norm.sf(abs(t[j])),adj,con[j]])
                    q=len(extra)
                    C=V[-q:,-q:]
                    rank=np.linalg.matrix_rank(C)
                    stat=b[-q:]@np.linalg.pinv(C)@b[-q:]
                    store['test'].append([*key,q,rank,stat,chi2.sf(stat,q) if rank==q else np.nan,frac,p,adj,cond])
                    if L!=12:continue
                    if name in ['level','change','curve','pair'] and sample=='all':
                        for j in range(3):
                            # Conditional derivative of a PC at a positive vs negative state.
                            for other in (range(3) if name=='pair' else [j]):
                                if name=='pair' and j==other:continue
                                r1=pcs[j] if name!='change' else dx[j]
                                r2={'level':av[j],'change':da[j],'curve':sq[j]}.get(name,'X'+''.join(sorted([str(j+1),str(other+1)])))
                                u=np.eye(len(b))[1+cols.index(r1)]
                                v=np.eye(len(b))[1+cols.index(r2)]*(2 if name=='curve' else 1 if name!='pair' else .5)
                                for point,r in [('negative',u-v),('positive',u+v),('gap',2*v)]:
                                    mu=r@b;margin=1.96*np.sqrt(max(0,r@V@r))
                                    store['slopes'].append([method,h,target,name,r1,pcs[other] if name=='pair' else r1,point,mu,mu-margin,mu+margin])
                    if full and target=='DS':
                        for j in range(h):
                            sub=ok&(g.index%h==j)
                            X=np.column_stack([np.ones(sub.sum()),x.loc[sub,cols]])
                            ident=len(X)>X.shape[1] and np.linalg.matrix_rank(X)==X.shape[1]
                            vals=np.linalg.lstsq(X,y[sub],rcond=None)[0] if ident else np.full(X.shape[1],np.nan)
                            for k,c in enumerate(cols):store['phase'].append([h,name,j,sub.sum(),ident,c,vals[k+1]])
                        # Delete all windows touching the selected calendar year.
                        for year in range(2017,2027):
                            keep=(z.end.lt(str(year)+'-01')|z.month.gt(str(year)+'-12'))
                            yy=y.where(keep)
                            X=np.c_[np.ones(yy.count()),x.loc[yy.notna(),cols]]
                            if len(X)<=X.shape[1] or np.linalg.matrix_rank(X)<X.shape[1]:continue
                            bb=np.linalg.lstsq(X,yy.dropna(),rcond=None)[0]
                            for term,coef in zip(cols,bb[1:]):store['jack'].append([h,name,year,yy.count(),term,coef])
def summarize(store):
    prefix='universe sample h target model lag n '
    coef=table(store['coef'],prefix+'term beta se lo hi t p adj_R2 contribution','regressions')
    T=pd.DataFrame(store['test'],columns=(prefix+'df rank stat p_hac partial_R2 p_wild adj_R2 condition').split())
    mask=(T.universe=='base')&(T['sample']=='all')&(T.lag==12)&T.model.isin(primary)
    for y in ['DS','DDD']:
        m=mask&(T.target==y)
        assert m.sum()==20
        for t in ['wild','hac']:T.loc[m,'holm_'+t]=old.holm(T.loc[m,'p_'+t])
    save(T,'joint');save(T[mask&T.target.eq('DS')],'primary')
    table(store['slopes'],'universe h target model term state point slope lo hi','slopes')
    table(store['phase'],'h model offset n identified term beta','nonoverlap')
    table(store['jack'],'h model omit_year n term beta','omit_year')
    a0=coef.query("universe=='base' and sample=='all' and lag==12 and model=='linear' and target=='DS' and h==1 and term!='intercept'")
    b0=a.load(old.dest/'key_slopes.csv',old.dest).query("target=='DS' and model=='pc123'")
    assert np.allclose(a0.beta,b0.beta) and np.allclose(a0.se,b0.se)
def estimates(x,z,h):
    out=[]
    # End of a training return = start+h-1. Require it to be at most t-2.
    y=z.DS.to_numpy()
    for i in range(len(y)):
        idx=np.flatnonzero(np.isfinite(y)&(np.arange(len(y))<=i-h-1))
        if len(idx)<24:continue
        yt=y[idx];mu=yt.mean();s=yt.std(ddof=1)
        row=dict(month=z.month[i],through=z.end[idx[-1]],n=len(idx),history=mu,vol=s,actual=y[i],end=z.end[i],h=h)
        assert row['through']<=str(pd.Period(row['month'],freq='M')-2)
        for key,(base,extra) in design.items():
            X=x[base+extra].to_numpy()
            u=X[idx];sd=u.std(0,ddof=0)
            v=(u-u.mean(0))/sd
            now=(X[i]-u.mean(0))/sd
            coef=np.linalg.solve(v.T@v+len(idx)*.25*np.eye(v.shape[1]),v.T@(yt-mu))
            row[key]=mu+now@coef
            row['ols_'+key]=mu+now@np.linalg.lstsq(v,yt-mu,rcond=None)[0]
        out.append(row)
    return pd.DataFrame(out).set_index('month').reindex(z.month).reset_index()
def evaluate(g,f,h,univ,stats,coverage):
    for train in [36,24]:
        ready=f.n.ge(train);obs=ready&f.actual.notna()
        coverage.append([univ,h,train,ready.sum(),obs.sum(),maximum(obs,h),g.month[ready].min(),g.month[obs].min(),g.month[obs].max()])
        for key in list(design)+['ols_'+k for k in design]:
            for ref in ['history','ols_linear' if key.startswith('ols_') else 'linear']:
                if key==ref:continue
                for sm,v in [('all',obs),('before2026',obs&f.end.lt('2026-01'))]:
                    if not v.any():continue
                    u=f.actual.where(v)
                    e=(f[key]-u)**2; ctrl=(f[ref]-u)**2
                    n,mu,lo,hi=a.mean(e-ctrl)
                    stats.append([univ,h,train,sm,key,ref,n,maximum(v,h),1-e.mean()/ctrl.mean(),e.mean()**.5,ctrl.mean()**.5,
                                  (u[v]*f.loc[v,key]>0).mean(),mu,lo,hi])

def weights(g,fs):
    W={'fixed':np.full(len(g),.5)};pol=[]
    for h,f in fs.items():
        for train in [36,24]:
            ready=f.n.ge(train)
            full=ready.shift(h,fill_value=False)
            for kind in ['cohorts','latest'] if h!=1 else ['cohorts']:
                for key in design:
                    label=f'{h}_{train}_{kind}_{key}'
                    tilt=((f[key]-f.history)/f.vol).clip(-1,1)*.25
                    level=.5+tilt.where(ready,0.)
                    w=(level.rolling(h,min_periods=h).mean().fillna(.5) if kind=='cohorts' else level)
                    use=g.use&ready
                    W[label]=w.values
                    W[label+'_mean']=np.where(ready,w[use].mean(),.5)
                    W[label+'_prior']=w.where(ready).expanding().mean().shift().fillna(.5).to_numpy()
                    pol.append((h,train,kind,key,label,use,full,ready))
    return pd.DataFrame(W),pol
def ledger(g,h,W):
    assert W.min().min()>=.25-1.e-12 and W.max().max()<=.75+1.e-12
    gross=np.full(W.shape,np.nan);turn=gross.copy()
    prev=None
    for i,m in enumerate(g.month):
        if not g.valid[i]:prev=None;continue
        v=h[h.month.eq(m)].set_index('id')
        w=W.iloc[i].values
        u=v.weight.to_numpy()[:,None]*.5*np.where(v.basket.str.startswith('D').to_numpy()[:,None],w,1-w)
        assert np.allclose(u.sum(0),1) and v.tr.notna().all()
        t=v.tr.to_numpy()
        gross[i]=(u*t[:,None]).sum(0)
        assert np.allclose(gross[i],g.S[i]+w*g.DS[i])
        curr=pd.DataFrame(u,index=v.index)
        if prev is not None:turn[i]=curr.subtract(prev,fill_value=0).abs().sum().to_numpy()
        elif i==0:turn[i]=1
        prev=curr.mul(1+t,axis=0).div(1+gross[i],axis=1)
    assert np.array_equal(g.use,np.isfinite(turn[:,0]))
    assert np.isfinite(turn[g.use]).all()
    return [pd.DataFrame(v,columns=W.columns) for v in [gross,turn]]
def backtest(g,h,fs,univ,results,book,common):
    W,pol=weights(g,fs)
    gross,turn=ledger(g,h,W)
    for length,train,kind,key,k,use,full,ready in pol:
        reference=f'{length}_{train}_{kind}_linear'
        d=gross[k]-gross.fixed
        c=-(turn[k]-turn.fixed)*.001
        if univ=='base':
            book.append(pd.DataFrame(dict(month=g.month,model=key,h=length,train=train,kind=kind,
                            use=use,full=full,deep=W[k],mean=W[k+'_mean'],prior=W[k+'_prior'],gross=gross[k],turn=turn[k],
                            fixed_gross=gross.fixed,fixed_turn=turn.fixed,gap=d+c))[ready])
        for ref,col in [('fixed','fixed'),('linear',reference),('mean',k+'_mean'),('prior',k+'_prior')]:
            if col==k:continue
            for bp in [0,10,30] if univ=='base' and ref=='fixed' and kind=='cohorts' else [10]:
                ret=(gross[k]-gross[col]-(turn[k]-turn[col])*(bp/10000)).where(use)
                masks={'all':use}
                if bp==10 and ref=='fixed' and kind=='cohorts':
                    masks.update(full=full&use,before2026=use&(g.month<'2026-01'))
                    if length<=6:masks.update(matched3_6=use&fs[6].n.ge(train))
                for label,ix in masks.items():
                    if not ix.any():continue
                    n,m,l,r=a.mean(ret.where(ix))
                    results.append([univ,length,train,kind,key,ref,bp,label,n,g.month[ix].min(),g.month[ix].max(),
                        W[k][ix].mean(),W[k][ix].min(),W[k][ix].max(),turn[k][ix].mean(),m*12,l*12,r*12])
    if univ=='base':
        for tr in [24,36]:
            for label,hh in [('matched3_6',[1,3,6]),('matched_all',[1,3,6,12])]:
                ix=g.use&fs[max(hh)].n.ge(tr)
                for a1 in hh:
                    for mod in design:
                        s=f'{a1}_{tr}_cohorts_{mod}'
                        for b1 in hh:
                            if a1<=b1:continue
                            b=f'{b1}_{tr}_cohorts_{mod}'
                            y=(gross[s]-gross[b]-.001*(turn[s]-turn[b])).where(ix)
                            n,m,l,r=a.mean(y)
                            common.append([label,tr,mod,a1,b1,n,m*12,l*12,r*12])
def channels(g,x,draws):
    # Auxiliary single-input diagnostics, no trading rule changes.
    raw=old.read23('loadings').pivot(index='month',columns='key',values='z').loc[g.month].reset_index(drop=True)
    result=[];ablations=[];y=forward(g,6)
    for key in raw.columns:
        design0=x.assign(raw=raw[key],nonlin=raw[key].abs())
        for dep in ['DS','r_part','w_part']:
            t=y[dep]
            base=pcs+['raw']
            frac,p=nested(t,design0,base,['nonlin'],draws)
            b,V,*_=a.fit(t,design0[base+['nonlin']])
            margin=1.96*np.sqrt(V[-1,-1])
            result.append([key,dep,frac,p,b[-1],b[-1]-margin,b[-1]+margin])
    v=pd.DataFrame(result,columns='variable target partial_R2 p_wild beta lo hi'.split())
    for _,u in v.groupby('target'):v.loc[u.index,'holm15']=old.holm(u.p_wild)
    save(v,'single_input')
    # Drop each absolute term from the identical standardized ridge forecast.
    use=y.DS.notna()
    for name in ['none',*av]:
        cols=pcs+[i for i in av if i!=name]
        rows=[]
        for i in g.index[use]:
            ix=use&(g.index<=i-7)
            if ix.sum()<36:continue
            tr=x.loc[ix,cols]
            z=(x[cols]-tr.mean())/tr.std(ddof=0)
            X=z[ix].to_numpy();t=y.DS[ix].values
            b=np.linalg.solve(X.T@X+len(t)*.25*np.eye(X.shape[1]),X.T@(t-t.mean()))
            rows.append([t.mean()+z.iloc[i].values@b,t.mean(),y.DS[i]])
        pred,mu,r=np.array(rows).T
        ablations.append([name,len(pred),1-np.mean((pred-r)**2)/np.mean((mu-r)**2)])
    table(ablations,'excluded n oos_R2','drop_axis')
def diagnostics(g,h,x,draws):
    # Ex-post: stress checks of the strongest in-sample nonlinear form.
    out=[];season=[];signs=[];block=[];timing=[];drop=[]
    books=readfile('ledger')
    f=readfile('forecasts')
    for length in H:
        z=forward(g,length)
        m=z.DS.notna()
        for point in range(8):
            flag=np.array([point>>i&1 for i in range(3)])
            ix=m&np.all((x[pcs].values>0)==flag,axis=1)
            signs.append([length,*flag,ix.sum(),maximum(ix,length),z.DS[ix].mean()])
        ev=f[(f.h==length)&(f.universe=='base')&(f.n>=36)].dropna(subset=['actual'])
        rows=ev.merge(g.month.reset_index(),on='month')
        for offset in range(length):
            s=rows[rows['index']%length==offset]
            if not len(s):continue
            e=(s.level-s.actual)**2;b=(s.history-s.actual)**2
            timing.append([length,offset,len(s),1-e.sum()/b.sum(),(s.level*s.actual>0).mean()])
        q=books[(books.h==length)&(books.train==36)&(books.model=='level')&(books.kind=='cohorts')].set_index('month').reindex(g.month)
        y=q.gap.reset_index(drop=True)
        exclusions={'best':y.index!=y.idxmax(),'worst':y.index!=y.idxmin(),'feb26':g.month!='2026-02','all_feb':g.month.str[5:]!='02','all':g.valid}
        for key,keep in exclusions.items():
            n,mu,lo,hi=a.mean(y.where(keep))
            out.append([length,key,n,mu*12,lo*12,hi*12])
        for month,ix in g.groupby(g.month.str[5:]).groups.items():
            season.append([length,month,y[ix].count(),y[ix].sum()*12/y.count()])
        if length!=6:continue
        v=h.merge(q.dropna(subset=['gap'])[['deep']].reset_index(),on='month',validate='m:1')
        v['gross_part']=(v.deep-.5)*.5*np.where(v.basket.str.startswith('D'),1.,-1.)*v.weight*v.tr
        assert np.allclose(v.groupby('month').gross_part.sum(),(q.gross-q.fixed_gross)[q.gap.notna()])
        save(v[['month','id','name','sector','basket','tr','weight','deep','gross_part']],'stock_parts')
        save(v.groupby(['month','sector']).gross_part.sum().reset_index(),'sector_parts')
        for pc,k in zip(pcs,av):
            for b in [pcs,pcs+[t for t in av if t!=k]]:
                part,p=nested(z.DS,x,b,[k],draws)
                beta,cov,*_=a.fit(z.DS,x[b+[k]])
                se=np.sqrt(cov[-1,-1])
                drop.append([pc,len(b),part,p,beta[-1],beta[-1]-1.96*se,beta[-1]+1.96*se])
        for L in [6,12,18,24]:
            sims=wild_draws(len(g),L,B=19999)
            frac,p=nested(z.DS,x,pcs,av,sims)
            block.append([L,sims.shape[1],frac,p,min(1,20*p)])
    table(out,'h omit n annual lo hi','exclusions')
    table(season,'h month n annual_part','season')
    table(signs,'h PC1_pos PC2_pos PC3_pos n disjoint DS','support')
    table(timing,'h offset n oos_R2 hit','phase_predictions')
    table(drop,'pc controls partial_R2 p_wild absolute_coefficient lo hi','level_sources')
    table(block,'length repeats partial_R2 p_wild bonferroni20','simulation_sensitivity')
def readfile(k):return pd.read_csv(dest/(k+'.csv'))
def execute():
    g,h=old.data()
    store={k:[] for k in ['coef','test','slopes','phase','jack']}
    pred=[];stats=[];cover=[];labels=[];book=[];common=[];results=[]
    draws=wild_draws(len(g))
    for method in ['base','lag1','ex_electronics','equal_sector']:
        print(method,flush=True)
        u,securities=old.universe(g,h,method)
        x=features(u,int(method=='lag1'))
        if method=='base':save(pd.concat([u[['month']],x],axis=1),'design_matrix')
        fs={}
        for length in H:
            z=forward(u,length)
            labels.append(z.assign(universe=method))
            regress(u,x,z,length,method,store,draws)
            f=estimates(x,z,length)
            fs[length]=f
            evaluate(u,f,length,method,stats,cover)
            if method=='base' and length==1:
                prev=a.load(old.dest/'forecasts.csv',old.dest).query("universe=='base'")
                assert np.allclose(prev.pc123,f.loc[f.n.ge(36),'ols_linear'])
            pred.append(f[f.n.notna()].assign(universe=method))
        backtest(u,securities,fs,method,results,book,common)
    summarize(store)
    save(pd.concat(pred),'forecasts')
    save(pd.concat(labels),'outcomes')
    save(pd.concat(book),'ledger')
    table(common,'sample train model long_h short_h n annual lo hi','matched')
    table(cover,'universe h train decisions observed nonoverlap start first last','coverage')
    table(stats,'universe h train sample model ref n nonoverlap oos_R2 rmse ref_rmse hit mse_diff lo hi','scores')
    table(results,'universe h train kind model ref bp sample n start end avg_D min_D max_D trades annual lo hi','policies')
    base,held=old.universe(g,h,'base')
    diagnostics(base,held,features(base),draws)
    channels(base,features(base),draws)
    (dest/'inputs.json').write_text(json.dumps(a.inputs,indent=2),encoding='utf8')
    files=[root/'src'/k for k in ['pc25.py','pc24.py','macro23.py','allocation.py','core_study.py','signals.py','fetch.py']]+[dest/'inputs.json',dest/'DESIGN.md']+sorted(dest.glob('*.csv'))
    (dest/'versions.json').write_text(json.dumps({p.relative_to(root).as_posix():digest(p) for p in files},indent=2),encoding='utf8')
if __name__=='__main__':execute()
