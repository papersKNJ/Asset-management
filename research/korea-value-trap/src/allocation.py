"""R022 - PCA allocation and economic attribution, local frozen inputs only."""
from core_study import root,old,inputs,load,np,pd,json,hashlib
from scipy.stats import chi2
from scipy.optimize import linprog
import signals
dest=root/'runs/allocation'
dest.mkdir(parents=True,exist_ok=True)
F=['MKT_RF','SMB','HML','RMW','CMA','WML']
X=['credit','change','slope','cd3']
lags=[3,6,12,24]
def save(x,name):x.to_csv(dest/(name+'.csv'),index=False,encoding='utf-8-sig')
def macro(m):
    m=m.rename(columns={'short':'cd','long':'g10'}).set_index('month')
    m.index=pd.PeriodIndex(m.index,freq='M')
    s=signals.pca(m)
    c=m.aa-m.g3
    z=pd.DataFrame(dict(credit=c,change=c.diff(3),slope=m.cd-m.g10,cd3=m.cd.diff(3))).iloc[3:]
    for j,r in s.iterrows():
        a=z.iloc[:r.n];cur=z.iloc[r.n]
        x=(cur-a.mean())/a.std()
        w=r[['w_'+k for k in X]].to_numpy(float)
        score=((a-a.mean())/a.std()).to_numpy()@w
        s.loc[j,'rank1']=(score<r.score).mean()
        s.loc[j,'credit_rank']=(a.credit<cur.credit).mean()
        for k,v in zip(X,x.to_numpy()*w):
            s.loc[j,'z_'+k]=x[k]
            s.loc[j,'part_'+k]=v
        assert abs(x.to_numpy()@w-r.score)<1e-10 and abs(np.quantile(score,.75)-r.threshold)<1e-10
    s['delay']=s.H.shift()
    return s
def sample():
    s=macro(load(root/'data/processed/macro.csv',root/'runs'))
    frozen=load(root/'data/processed/signal.csv',root/'runs')
    for k in ['H','score','threshold','credit_H','variance']:
        assert np.allclose(frozen[k],s.set_index('month').loc[frozen.month,k])
    assert ((s.train_end<s.observed)&(s.observed<s.month)).all()
    g=load(old/'long/returns.csv').query("spec=='strict' and basis=='tr'").sort_values('month').reset_index(drop=True)
    assert g.month.tolist()==list(pd.period_range('2017-05','2026-11',freq='M').astype(str))
    g=g.merge(s,on=['month','H'],validate='1:1')
    meta=load(old/'data_manifest.csv').set_index('file')
    file='woo/factors_monthly_kr_ff5.csv'
    path=old/'raw'/file
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest==meta.loc[file,'sha256'] and 'github.com/jihwanw/' in meta.loc[file,'url']
    inputs[path.relative_to(root).as_posix()]=digest
    fac=pd.read_csv(path)
    fac[F+['MKT','RF']]=fac[F+['MKT','RF']]/100
    g=g.merge(fac,on='month',how='left',validate='1:1')
    assert g[F].notna().all().all() and (g.MKT-g.RF-g.MKT_RF).abs().max()<1.1e-6
    g['D']=(g.DR+g.DW)/2;g['S']=(g.SR+g.SW)/2
    g['DS']=g.D-g.S;g['QD']=g.DR-g.DW;g['QS']=g.SR-g.SW
    g['DDD']=g.QD-g.QS;g['robust']=g.DR-g.SR;g['weak']=g.DW-g.SW
    g['valid']=g.P0.notna()
    g['use']=g.valid&(~g.restarted|g.index.to_series().eq(0))
    assert len(g)==115 and g.valid.sum()==109 and g.use.sum()==103
    assert np.allclose(g.DS,(g.robust+g.weak)/2,equal_nan=True)
    assert np.allclose(g.P1-g.P0,-.25*g.H*g.DS,equal_nan=True)
    assert np.allclose(g.P3-g.P2,-.125*(1-g.H)*g.QD,equal_nan=True)
    return g
def nw(S,L):
    m=S.T@S
    for h in range(1,L+1):
        b=S[h:].T@S[:-h]
        m+=(1-h/(L+1))*(b+b.T)
    return m
def fit(y,x,lag=12):
    z=np.asarray(x,float)
    z=np.column_stack([np.ones(len(y)),z])
    y=np.asarray(y,float)
    ok=np.isfinite(y)&np.isfinite(z).all(axis=1)
    a=z[ok];r=y[ok];n,k=a.shape
    if n<=k+1 or np.linalg.matrix_rank(a)<k:return None
    inv=np.linalg.inv(a.T@a)
    b=np.linalg.lstsq(a,r,rcond=None)[0]
    e=r-a@b
    infl=np.zeros_like(z);infl[ok]=(a@inv)*e[:,None]*np.sqrt(n/(n-k))
    cov=nw(infl,lag)
    adj=1-(e@e)/(n-k)/np.var(r,ddof=1) if np.std(r)>1e-12 else np.nan
    return b,cov,ok,adj,infl,a.mean(axis=0)*b,np.linalg.cond(a)
def mean(y,lag=12):
    v=fit(y,np.empty((len(y),0)),lag)
    if v is None:return [pd.Series(y).count(),pd.Series(y).mean(),np.nan,np.nan]
    b,V,ok=v[:3];h=1.96*np.sqrt(max(V[0,0],0))
    return [ok.sum(),b[0],b[0]-h,b[0]+h]
def alloc(g):
    h=load(old/'long/held.csv').query("spec=='strict'").copy()
    active=g.H.to_numpy(float);avg=active[g.use].mean()
    prior=g.H.expanding().mean().shift().fillna(0).to_numpy()
    cont=g.rank1.to_numpy()
    credit=g.credit_H.to_numpy()
    starts=np.arange(len(g)-10)
    mask=np.arange(len(g))[:,None]-starts[None,:]
    windows=((mask>=0)&(mask<11)).astype(float)
    labels=['P0','P1','M1','prior','credit','creditM','smooth','smoothM','late']
    zz=np.column_stack([active*0,active,active*0+avg,prior,credit,active*0+credit[g.use].mean(),
                        cont,active*0+cont[g.use].mean(),g.delay,windows])
    zlen=zz.shape[1];tots=zlen+6
    gross=np.full((len(g),tots),np.nan);turn=gross.copy()
    prev=None
    for t,m in enumerate(g.month):
        a=h[h.month==m].set_index('id')
        assert a.index.is_unique and a.tr.isna().sum()==g.missing.iloc[t]
        shift=np.where(a.basket.str.startswith('D'),-.5,.5)*a.P0.to_numpy()
        w=a.P0.to_numpy()[:,None]+shift[:,None]*zz[t]
        extra=np.column_stack([a.P2,a.P3,a.P0+avg*(a.P2-a.P0),a.P0+prior[t]*(a.P2-a.P0),a.P4,a.P5])
        w=pd.DataFrame(np.column_stack([w,extra]),index=a.index)
        assert np.allclose(w.sum(),1) and (w>=0).all().all()
        assert np.allclose(w.loc[a.basket.str.startswith('D')].sum().values[:zlen],.5-.25*zz[t])
        if not g.valid.iloc[t]:prev=None;continue
        gross[t]=a.tr.to_numpy()@w.to_numpy()
        turn[t]=1 if prev is None else w.subtract(prev,fill_value=0).abs().sum().to_numpy()
        assert g.use.iloc[t]==(prev is not None or t==0)
        prev=w.mul(1+a.tr,axis=0).div(1+gross[t],axis=1)
    for idx,k in [(0,'P0'),(1,'P1'),(-6,'P2'),(-5,'P3'),(-2,'P4'),(-1,'P5')]:
        assert np.allclose(gross[:,idx],g[k],equal_nan=True,atol=1e-11)
        assert np.allclose(turn[g.use,idx],g.loc[g.use,k+'_turn'],atol=1e-11)
    names=labels+['P2','P3','M3','prior3','P4','P5']
    ids=list(range(len(labels)))+list(range(-6,0))
    pairs=[('P1','P0'),('P1','M1'),('P1','prior'),('M1','P0'),('credit','P0'),('credit','creditM'),
           ('P1','credit'),('smooth','P0'),('smooth','smoothM'),('late','P0'),('P2','P0'),('P3','P2'),('P3','P0'),('P3','M3'),('P3','prior3')]
    pairs.extend([('P3','P4'),('P5','P0'),('P3','P1')])
    frame={};rows=[];policy=[];timing=[]
    for k,j in zip(names,ids):
        frame[k+'_D']=.5-.25*zz[:,j] if j>=0 else np.full(len(g),.5)
        frame[k+'_gross']=gross[:,j];frame[k+'_turnover']=turn[:,j]
    for bp in [0,10,30]:
        rate=bp/1e4
        net=pd.DataFrame((gross-turn*rate)[:,ids],columns=names).where(g.use,axis=0)
        for k in names:
            if bp==10:frame[k+'_net']=net[k]
            policy.append([k,bp,g.use.sum(),np.mean(frame[k+'_D'][g.use]),net[k].mean()*12,net[k].std()*np.sqrt(12),np.mean(frame[k+'_turnover'][g.use]),net[k].min()])
        for a,b in pairs:
            y=net[a]-net[b]
            if bp==10:frame[a+'_'+b]=y
            for lag in lags:
                n,mu,lo,hi=mean(y,lag)
                rows.append([a,b,bp,lag,n,mu*12,lo*12,hi*12,y.std()*np.sqrt(12),y.min(),y.max()])
        for j in starts:
            r=pd.Series(gross[:,j+len(labels)]-turn[:,j+len(labels)]*rate)-net.P0
            timing.append([bp,g.month[j],g.month[j+10],int(windows[g.use,j].sum()),int(np.array_equal(windows[:,j],active)),r.mean()*12])
    g=pd.concat([g,pd.DataFrame(frame)],axis=1)
    assert np.allclose(g.P1_P0[g.use],(g.P1_10-g.P0_10)[g.use])
    assert np.allclose(g.P1_P0,g.P1_M1+g.M1_P0,equal_nan=True)
    assert np.allclose(g.P1_gross-g.M1_gross,-.25*(g.H-avg)*g.DS,equal_nan=True)
    save(pd.DataFrame(rows,columns='policy reference bp lag n annual lo hi tracking_error worst best'.split()),'comparisons')
    save(pd.DataFrame(policy,columns='policy bp n mean_deep annual volatility turnover worst'.split()),'policies')
    save(pd.DataFrame(timing,columns='bp start end effective actual annual'.split()),'windows')
    return g

targets=['DS','P1_P0','P1_M1','smooth_smoothM','P3_P2','P3_P0','P3_M3','P3_P4','P5_P0','P3_P1']
def regressions(g):
    rows=[];joint=[];deltas=[];partial=[];states=[]
    def record(stage,y,name,cols,frame,dep):
        x=frame[cols]
        out={}
        for L in lags:
            r=fit(dep,x,L)
            if r is None:continue
            b,V,ok,adj,inf,con,cond=r
            assert abs(sum(con)-dep[ok].mean())<1e-9
            se=np.maximum(V.diagonal(),0)**.5
            n=ok.sum();on=g.H[ok].sum()
            for j,term in enumerate(['const',*cols]):
                t=b[j]/se[j] if se[j]>1e-12 else np.nan
                rows.append([stage,y,name,L,n,on,term,b[j],se[j],b[j]-1.96*se[j],b[j]+1.96*se[j],t,adj,con[j],cond])
            if stage=='C':
                for what,idx in [('betas',np.arange(7,13)),('state_and_betas',np.arange(7,14))]:
                    if idx[-1]>=len(b):continue
                    Q=V[np.ix_(idx,idx)];rank=np.linalg.matrix_rank(Q)
                    w=b[idx]@np.linalg.pinv(Q)@b[idx]
                    joint.append([y,name,L,n,on,what,rank,len(idx),w,chi2.sf(w,len(idx)) if rank==len(idx) else np.nan,np.linalg.cond(Q)])
            out[L]=r
        return out
    for y in ['D','S','DS','QD','QS','DDD','robust','weak','DR','DW','SR','SW']:
        for h,u in g.groupby('H'):
            vals=g[y].where(g.H.eq(h))
            states.append([y,h,*mean(vals)])
        for name,cols in [('state',['H']),('PC1',['score']),('rank',['rank1']),('credit',['credit_H']),
                          ('macro',['z_'+k for k in X]),('late',['delay']),('increment',['z_credit','score'])]:
            record('A',y,name,cols,g,g[y])
        for sample,keep in [('all',g.valid),('net_calendar',g.use),('omit_2020_21',~g.month.str[:4].isin(['2020','2021'])),('since2022',g.month.ge('2022-01'))]:
            for c in ['score','rank1','H','credit_H','z_credit','z_cd3']:
                r=fit(g[y].where(keep),g[[c]])
                if r is not None:
                    b,V,ok=r[:3];q=1.96*np.sqrt(V[1,1])
                    partial.append([y,sample,c,ok.sum(),b[1],b[1]-q,b[1]+q])
    rm=root/'runs/execution'
    matched=load(rm/'tables/rmw_matched.csv',rm).query("mode=='reported'")[['month','ann','qtr','n','min_ann','min_qtr']].rename(columns={'n':'paired_firms'})
    z=g.merge(matched,on='month',how='left',validate='1:1').copy()
    for y in targets+['QD','DDD','robust','weak']:
        dep=g[y].where(g.use)
        for name,cols in [('mean',[]),('CAPM',F[:1]),('FF3',F[:3]),('FF5',F[:5]),('FF5M',F)]:
            record('B',y,name,cols,g,dep)
        for name,center in [('common',g.H[dep.notna()].mean()),('state',0)]:
            for f in F:z['HX_'+f]=(z.H-center)*z[f]
            cols=F+['HX_'+f for f in F]+(['H'] if name=='state' else [])
            record('C',y,name,cols,z,dep)
        dy=dep.where(z.ann.notna()&z.qtr.notna())
        runs={}
        for kind in ['ann','qtr']:
            runs[kind]=record('D',y,kind,[kind if k=='RMW' else k for k in F],z,dy)
        for L in lags:
            a=runs['ann'][L];b=runs['qtr'][L];diff=b[0][0]-a[0][0]
            h=1.96*np.sqrt(nw((b[4]-a[4])[:,[0]],L)[0,0])
            deltas.append([y,L,dy.count(),z.paired_firms[dy.notna()].median(),a[0][0],b[0][0],diff,diff-h,diff+h])
    save(pd.DataFrame(rows,columns='stage target model lag n H1 term coef se lo hi t adj_R2 contribution condition'.split()),'regressions')
    save(pd.DataFrame(joint,columns='target model lag n H1 test rank df chi2 p condition'.split()),'joint')
    save(pd.DataFrame(deltas,columns='target lag n median_firms annual_rmw_alpha quarter_rmw_alpha delta lo hi'.split()),'rmw')
    save(pd.DataFrame(partial,columns='target sample signal n beta lo hi'.split()),'stability')
    save(pd.DataFrame(states,columns='target H n mean lo hi'.split()),'states')
    save(z[['month','use','ann','qtr','paired_firms','min_ann','min_qtr']],'rmw_sample')
def robustness(g):
    results=[];paths=[];tails=[];predict=[];tailcoef=[]
    for y in ['P1_P0','P1_M1','P3_P2','smooth_smoothM','smooth_P0','credit_P0','DS']:
        full=g[y].where(g.use)
        options={'all':g.use,'H0':g.H.eq(0),'H1':g.H.eq(1),'omit_2020_21':~g.month.str[:4].isin(['2020','2021']),
                 'since2022':g.month.ge('2022-01'),'last60':g.index>=len(g)-60,'market_up':g.MKT.ge(0),'market_down':g.MKT.lt(0),
                 'without_best':g.index!=full.idxmax(),'without_worst':g.index!=full.idxmin(),'both_tails':~g.index.isin([full.idxmax(),full.idxmin()])}
        for yr in g.month.str[:4].unique():options['omit_'+yr]=~g.month.str[:4].eq(yr)
        for label,mask in options.items():
            s=full.where(mask);n,mu,l,h=mean(s)
            results.append([y,label,n,mu*12,l*12,h*12,s.sum()/full.count()*12])
    for k in ['P0_net','P1_net','M1_net','smooth_net','smoothM_net','P2_net','P3_net','P1_P0','P1_M1','P3_P2','smooth_smoothM','DS']:
        v=g[k].where(g.use);a=g[g.use].copy()
        low=v.quantile(.10)
        neg=fit(v.where(g.MKT.lt(0)),g[['MKT_RF']])
        b=neg[0][1];d=1.96*np.sqrt(neg[1][1,1])
        tails.append([k,v.count(),v.min(),g.month[v.idxmin()],low,v[v<=low].mean(),neg[2].sum(),b,b-d,b+d,v[g.MKT<0].mean(),v[g.MKT>=0].mean()])
        for key in ['score','H','MKT_RF']:
            q=a[key].to_numpy();x=np.column_stack([np.ones(len(a)),q]);eye=np.eye(len(a))
            opt=linprog(np.r_[0,0,np.full(len(a),.10),np.full(len(a),.90)],A_eq=np.c_[x,eye,-eye],b_eq=v.dropna().to_numpy(),bounds=[(None,None)]*2+[(0,None)]*(2*len(a)),method='highs')
            assert opt.success
            tailcoef.append([k,key,.10,len(a),*opt.x[:2]])
        if not k.endswith('_net'):continue
        for _,r in g[g.use].groupby((~g.use).cumsum()):
            ret=r[k].to_numpy();nav=np.r_[1.,(1+ret).cumprod()];peak=np.maximum.accumulate(nav)
            dd=nav/peak-1;low=int(dd.argmin());start=int(nav[:low+1].argmax())
            hit=np.flatnonzero(nav[low:]>=peak[low]-1e-12)
            end=low+hit[0] if len(hit) else None
            def month(i):return 'opening' if i==0 else r.month.iloc[i-1]
            w12=(1+r[k]).rolling(12).apply(np.prod,raw=True)-1
            paths.append([k,r.month.iloc[0],r.month.iloc[-1],len(r),nav[-1]-1,nav[-1]**(12/len(r))-1 if len(r)>=12 else np.nan,
                          dd[low],month(start),month(low),month(end) if end is not None else '',end-low if end is not None else None,w12.min()])
    # Hold month t is set before t-1 closes. At most t-2 return is known.
    for y in ['DS','QD','DDD']:
        for t,row in g.iterrows():
            u=g.iloc[:max(t-1,0)].dropna(subset=[y])
            if len(u)<36 or not row.valid:continue
            assert u.month.max()<=row.observed
            for key in ['mean','H','credit_H','score','rank1']:
                cols=[] if key=='mean' else [key]
                x=np.c_[np.ones(len(u)),u[cols].to_numpy(float)]
                if np.linalg.matrix_rank(x)<x.shape[1]:continue
                b=np.linalg.lstsq(x,u[y].to_numpy(),rcond=None)[0]
                pred=np.r_[1.,row[cols].to_numpy(float)]@b
                predict.append([y,row.month,key,len(u),u.month.max(),row.observed,pred,u[y].mean(),row[y]])
    pred=pd.DataFrame(predict,columns='target month model n through observed prediction historical actual'.split())
    summary=[]
    for (y,k),a in pred.groupby(['target','model']):
        mse=(a.prediction-a.actual)**2;ref=(a.historical-a.actual)**2
        idx=pd.period_range(a.month.min(),a.month.max(),freq='M').astype(str)
        delta=pd.Series((mse-ref).to_numpy(),index=a.month).reindex(idx)
        summary.append([y,k,a.month.min(),a.month.max(),1-mse.mean()/ref.mean(),(a.prediction*a.actual>0).mean(),*mean(delta)])
    save(pred,'forecasts')
    save(pd.DataFrame(summary,columns='target model start end oos_R2 hit n mse_diff lo hi'.split()),'forecast_scores')
    save(pd.DataFrame(results,columns='target sample n annual lo hi contribution'.split()),'robustness')
    save(pd.DataFrame(paths,columns='policy start end n cumulative CAGR MDD peak trough recovery recovery_months worst12'.split()),'paths')
    save(pd.DataFrame(tails,columns='target n min month q10 tailmean down_n beta_down lo hi down_avg up_avg'.split()),'tails')
    save(pd.DataFrame(tailcoef,columns='target signal quantile n intercept slope'.split()),'quantile')
def firm_panel():
    base=root/'runs/durability'
    p=load(base/'panel.csv',base)
    p=p[p.basket.isin(['DR','DW','SR','SW'])].copy()
    r=load(old/'tables/security.csv').pivot(index='month',columns='id',values='tr')
    assert list(r.index)==list(pd.period_range(r.index.min(),r.index.max(),freq='M').astype(str))
    mom=(1+r).rolling(11,min_periods=11).apply(np.prod,raw=True).shift(2)-1
    p['momentum']=mom.stack().reindex(pd.MultiIndex.from_frame(p[['month','id']])).to_numpy()
    p['W']=p.basket.str.endswith('W').astype(float);p['DW']=p.deep*p.W
    p['event']=p.trap.where(p.A.notna()&p.B.notna())
    assert np.allclose(p.event,p.A*p.B,equal_nan=True)
    for c in ['deep','W','DW']:p['H_'+c]=p.H*p[c]
    cols='month id sector basket deep W DW H H_deep H_W H_DW size leverage momentum A B event rel'.split()
    save(p[cols],'firm_input')
    return p[cols]
def fixed(v,y,cols):
    ids=pd.factorize(v.id)[0];months=pd.factorize(v.month)[0]
    groups=[ids,months]
    z=v[[y,*cols]].to_numpy(float)
    for j in range(1000):
        max_ch=0
        for ix in groups:
            vals=np.zeros((ix.max()+1,z.shape[1]))
            np.add.at(vals,ix,z)
            vals/=np.bincount(ix)[:,None]
            max_ch=max(max_ch,np.abs(vals).max())
            z-=vals[ix]
        if max_ch<1e-11:break
    assert max_ch<1e-9
    x=z[:,1:];r=z[:,0];n,k=x.shape
    if np.linalg.matrix_rank(x)<k:return None
    beta=np.linalg.lstsq(x,r,rcond=None)[0];err=r-x@beta
    # Rank of the two sets of absorbed indicators, accounting for disconnected panels.
    fe=np.column_stack([np.eye(ix.max()+1)[ix] for ix in groups])
    dof=n-k-np.linalg.matrix_rank(fe)
    assert dof>0
    S=x*err[:,None];inv=np.linalg.inv(x.T@x)
    def meat(ix):
        a=np.zeros((ix.max()+1,k));np.add.at(a,ix,S)
        return a.T@a*len(a)/(len(a)-1)
    V=inv@(meat(ids)+meat(months)-meat(np.arange(n)))@inv*(n-1)/dof
    se=np.sqrt(np.where(V.diagonal()>=0,V.diagonal(),np.nan))
    adj=1-(err@err)/dof/(r@r)*(n-np.linalg.matrix_rank(fe))
    return beta,se,adj,dof
def firms(g):
    p=firm_panel()
    coef=[];second=[];fixedrows=[];audit=[]
    cols=['deep','W','DW','size','leverage','momentum']
    for y in ['A','B','event','rel']:
        v=p.dropna(subset=cols+[y]).copy()
        estimates=[]
        for m,a in v.groupby('month'):
            sectors=pd.get_dummies(a.sector,dtype=float,drop_first=True)
            x=np.column_stack([np.ones(len(a)),a[cols].to_numpy(),sectors.to_numpy()])
            ok=len(a)>x.shape[1]+1 and np.linalg.matrix_rank(x)==x.shape[1]
            audit.append([y,m,len(a),x.shape[1],int(ok),a.H.iloc[0]])
            if not ok:continue
            b=np.linalg.lstsq(x,a[y].to_numpy(),rcond=None)[0]
            estimates.append([m,*b[1:4]])
            coef.append([y,m,len(a),a.H.iloc[0],*b[1:4]])
        if estimates:
            z=g[['month','H','score']].merge(pd.DataFrame(estimates,columns=['month','deep','W','DW']),on='month',how='left')
            for key in ['deep','W','DW']:
                for signal in ['H','score']:
                    for L in lags:
                        result=fit(z[key],z[[signal]],L)
                        if result is None:continue
                        b,V,ok,adj=result[:4];se=np.sqrt(V[1,1])
                        second.append([y,key,signal,L,ok.sum(),z.H[ok].sum(),b[0],b[1],se,b[1]-1.96*se,b[1]+1.96*se,adj])
        controls=cols+['H_deep','H_W','H_DW']
        fit0=fixed(v,y,controls)
        if fit0 is not None:
            beta,se,adj,dof=fit0
            for c,b,s in zip(controls,beta,se):
                fixedrows.append([y,c,len(v),v.id.nunique(),v.month.nunique(),v[v.H==1].month.nunique(),b,s,b-1.96*s,b+1.96*s,adj,dof])
    save(pd.DataFrame(audit,columns='target month n k identified H'.split()),'cross_checks')
    save(pd.DataFrame(coef,columns='target month n H deep W DW'.split()),'cross_monthly')
    save(pd.DataFrame(second,columns='target term signal lag n H1 intercept beta se lo hi adj_R2'.split()),'cross_macro')
    save(pd.DataFrame(fixedrows,columns='target term n firms months active beta se lo hi within_adj_R2 dof'.split()),'panel_fe')
def components(g):
    rows=[];bins=[];contrib=[];small=[]
    quartiles=pd.cut(g.rank1,[-.01,.25,.5,.75,1],labels=False)
    for label,u in [('all',g[g.use]),('exclude_2020_21',g[g.use&~g.month.str[:4].isin(['2020','2021'])])]:
        for k,q in u.groupby(quartiles):
            bins.append([label,k+1,len(q),*q[['rank1','DS','robust','weak','QD','QS','MKT','P1_P0','smooth_smoothM']].mean().tolist()])
    for a,b in [('P1','P0'),('P1','M1'),('credit','P0'),('smooth','smoothM'),('smooth','P0')]:
        d=g[a+'_D']-g[b+'_D']
        r=d*g.robust/2;w=d*g.weak/2
        cost=-(g[a+'_turnover']-g[b+'_turnover'])*.001
        y=g[a+'_'+b]
        assert np.allclose((r+w+cost)[g.use],y[g.use],atol=1e-11)
        v=pd.DataFrame(dict(month=g.month,policy=a,reference=b,rank1=g.rank1,H=g.H,used=g.use,
                            weight_delta=d,via_robust=r,via_weak=w,cost=cost.where(g.use),net=y))
        contrib.append(v)
        for key,cond in [('all',g.use),('H1',g.H.eq(1)),('H0',g.H.eq(0)),('market_up',g.MKT.ge(0)),
                         ('market_down',g.MKT.lt(0)),*[(f'Q{k+1}',quartiles.eq(k)) for k in range(4)]]:
            x=v[g.use&cond]
            rows.append([a,b,key,len(x),*(x[['via_robust','via_weak','cost','net']].sum()*12/g.use.sum()).tolist()])
    for y in ['DS','robust','weak','P1_P0','P1_M1','smooth_smoothM','P3_P2']:
        for length in [1,3,6]:
            f=F[:length]
            for omit in ['none',*g.month[g.H.eq(1)&g.use]]:
                dep=g[y].where(g.use&g.month.ne(omit))
                x=g[f].copy()
                for key in f:x['H_'+key]=g.H*g[key]
                x['H']=g.H
                b,V,ok,adj,*_=fit(dep,x)
                se=np.sqrt(V[-1,-1])
                small.append([y,length,omit,ok.sum(),g.H[ok].sum(),b[-1],b[-1]-1.96*se,b[-1]+1.96*se,adj])
    save(pd.DataFrame(small,columns='target k omitted n H1 state_intercept lo hi adj_R2'.split()),'conditional_checks')
    save(pd.concat(contrib),'monthly_contribution')
    save(pd.DataFrame(rows,columns='policy reference group n robust weak cost total'.split()),'decomposition')
    save(pd.DataFrame(bins,columns='sample quartile n rank DS robust weak QD QS MKT binary timing'.split()),'quartiles')
def concentration(g):
    h=load(old/'long/held.csv').query("spec=='strict'").copy()
    p=load(old/'tables/panel.csv').query("spec=='strict'")[['month','id','sector']]
    e=load(old/'tables/early_panel.csv').query("spec=='strict'")[['month','id','industry']].rename(columns={'industry':'sector'})
    z=h.merge(pd.concat([p,e]),on=['month','id'],validate='1:1',how='left')
    assert z.sector.notna().all()
    z=z.merge(g[['month','use','rank1','smooth_D','smoothM_D','P1_D','P0_D','P1_P0','smooth_smoothM']],on='month',validate='m:1')
    z=z[z.use].copy()
    z['ds_weight']=np.where(z.basket.str.startswith('D'),.5,-.5)*z.w
    z['ds_contrib']=z.ds_weight*z.tr
    z['binary']=z.ds_contrib*(z.P1_D-z.P0_D)
    z['continuous']=z.ds_contrib*(z.smooth_D-z.smoothM_D)
    for k,target in [('ds_contrib',g.DS),('binary',g.P1_gross-g.P0_gross),('continuous',g.smooth_gross-g.smoothM_gross)]:
        assert np.allclose(z.groupby('month')[k].sum(),target[g.use],atol=1e-10)
    save(z[['month','id','name','sector','basket','w','tr','ds_weight','ds_contrib','binary','continuous']],'stock_contribution')
    by=z.groupby(['month','sector'])[['ds_contrib','binary','continuous']].sum().reset_index()
    save(by,'sector_month')
    summary=[]
    for group in ['sector','id','basket']:
        for key,v in z.groupby(group):
            summary.append([group,key,v.name.iloc[-1] if group=='id' else '',v.month.nunique(),v.w.max(),*list(v[['ds_contrib','binary','continuous']].sum()*12/g.use.sum())])
    save(pd.DataFrame(summary,columns='unit key name n max_weight DS binary continuous'.split()),'concentration')
    # Only subtract contributions as a diagnostic. Do not reallocate missing holdings.
    controls=[]
    for key,v in [('full',g.use),('before2026',g.month.lt('2026-01')),('exclude2020_21',~g.month.str[:4].isin(['2020','2021'])),
                  ('omit_Feb_Sep_26',~g.month.isin(['2026-02','2026-09'])),('last60',g.index>=len(g)-60)]:
        for y in ['DS','robust','weak','DDD','P1_P0','smooth_smoothM']:
            for model,cols in [('joint',['z_'+k for k in X]),('pc1',['score']),('rank',['rank1']),('ff',F),('joint_ff',['z_'+k for k in X]+F)]:
                dep=g[y].where(g.use&v)
                b,V,ok,adj,*_=fit(dep,g[cols])
                for j,term in enumerate(['const',*cols]):
                    se=np.sqrt(V[j,j])
                    controls.append([key,y,model,term,ok.sum(),b[j],se,b[j]-1.96*se,b[j]+1.96*se,adj])
    save(pd.DataFrame(controls,columns='sample target model term n beta se lo hi adj_R2'.split()),'channel_checks')
    # A genuinely lagged average control for the continuous score, including historical signal observations.
    prior=g.rank1.expanding().mean().shift(1)
    prior.iloc[0]=0
    prior=.5-.25*prior
    prev=None;out=[]
    for t,m in enumerate(g.month):
        if not g.valid.iloc[t]:prev=None;continue
        a=h[h.month.eq(m)].set_index('id')
        w=a.w*.5*np.where(a.basket.str.startswith('D'),prior.iloc[t],1-prior.iloc[t])
        assert abs(w.sum()-1)<1e-10
        turn=1. if prev is None else w.subtract(prev,fill_value=0).abs().sum()
        gross=w@a.tr
        prev=w*(1+a.tr)/(1+gross)
        out.append([m,prior.iloc[t],turn,gross,gross-.001*turn if g.use.iloc[t] else np.nan])
    u=g[['month','use','smooth_net']].merge(pd.DataFrame(out,columns='month prior_deep prior_turn prior_gross prior_net'.split()),on='month',how='left')
    u['gap']=u.smooth_net-u.prior_net
    save(u,'continuous_prior')
def alternative(g):
    h=load(old/'long/held.csv').query("spec=='strict'").copy()
    p=load(old/'tables/panel.csv').query("spec=='strict'")[['month','id','sector']]
    e=load(old/'tables/early_panel.csv').query("spec=='strict'")[['month','id','industry']].rename(columns={'industry':'sector'})
    h=h.merge(pd.concat([p,e]),on=['month','id'],validate='1:1')
    labels=['fixed','binary','smooth','credit','smoothM','creditM']
    cr=.5-.25*g.credit_rank
    targets=np.column_stack([g.P0_D,g.P1_D,g.smooth_D,cr,g.smoothM_D,np.full(len(g),cr[g.use].mean())])
    out=[];stats=[]
    for mode in ['original','exclude_electronics','equal_sector']:
        prev=None
        for i,m in enumerate(g.month):
            if not g.valid.iloc[i]:prev=None;continue
            a=h[h.month.eq(m)].set_index('id')
            if mode=='exclude_electronics':a=a[a.sector.ne('전기·전자')]
            if mode=='equal_sector':
                w=a.w/a.groupby(['sector','basket']).w.transform('sum')/a.sector.nunique()
            else:w=a.w/a.groupby('basket').w.transform('sum')
            assert a.basket.nunique()==4 and len(a)>0
            assert w.groupby([a.sector,a.basket]).sum().unstack().std(axis=1).max()<1e-10
            x=w.to_numpy()[:,None]*.5*np.where(a.basket.str.startswith('D').to_numpy()[:,None],targets[i],1-targets[i])
            assert np.allclose(x.sum(0),1) and (x>=0).all()
            weights=pd.DataFrame(x,index=a.index)
            gross=a.tr.to_numpy()@x
            turn=np.ones(len(labels)) if prev is None else weights.subtract(prev,fill_value=0).abs().sum().to_numpy()
            prev=weights.mul(1+a.tr,axis=0).div(1+gross,axis=1)
            if g.use.iloc[i]:out.append([m,mode,*list(gross-.001*turn),*list(turn)])
    v=pd.DataFrame(out,columns=['month','method',*labels,*[k+'_turn' for k in labels]])
    for mode,b in v.groupby('method'):
        s=b.set_index('month').reindex(g.month)
        if mode=='original':
            for k,y in [('binary','P1_net'),('fixed','P0_net'),('smooth','smooth_net'),('smoothM','smoothM_net')]:
                assert np.allclose(s[k],g[y],equal_nan=True)
        for a,c in [('binary','fixed'),('smooth','smoothM'),('credit','creditM'),('smooth','credit')]:
            y=s[a]-s[c]
            for sample,vals in [('all',y),('before2026',y.where(y.index<'2026-01'))]:
                n,mu,l,h0=mean(vals)
                stats.append([mode,sample,a,c,n,12*mu,12*l,12*h0])
    save(v,'alternate_months')
    save(pd.DataFrame(stats,columns='method sample policy reference n annual lo hi'.split()),'alternatives')
def execute():
    g=alloc(sample())
    save(g,'monthly')
    regressions(g);robustness(g);firms(g);components(g);concentration(g);alternative(g)
    (dest/'inputs.json').write_text(json.dumps(inputs,indent=2),encoding='utf8')
    files=[root/'src'/k for k in ['allocation.py','signals.py','core_study.py','fetch.py']]+[dest/'inputs.json',dest/'DESIGN.md']+sorted(dest.glob('*.csv'))
    (dest/'versions.json').write_text(json.dumps({p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files},indent=2),encoding='utf8')
if __name__=='__main__':execute()
