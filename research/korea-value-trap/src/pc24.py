"""R024: marginal and partial macro PC slopes, expanding forecasts, implementable target weights."""
from macro23 import a,root,pd,np,json,digest,score
from macro23 import dest as prev
from scipy.stats import norm,chi2
from itertools import combinations
dest=root/'runs/pc24'
pcs=['PC1','PC2','PC3']
models={''.join(k[-1] for k in comb):list(comb) for count in [1,2,3] for comb in combinations(pcs,count)}
core=['1','2','3','123']
def save(x,key):
    x.to_csv(dest/(key+'.csv'),index=False,encoding='utf-8-sig')
def table(rows,headers,key):
    df=pd.DataFrame(rows,columns=headers.split())
    save(df,key)
    return df
def read23(key):return a.load(prev/(key+'.csv'),prev)
def data():
    g=a.load(a.dest/'monthly.csv',a.dest).copy()
    q=read23('pca')
    assert g.month.equals(q.month) and (q.train_end<q.month).all()
    g[pcs]=q[['pc1_score','pc2_score','pc3_score']]
    g['H23']=q.pc1_H
    assert np.isfinite(g[pcs]).all().all()
    assert (len(g),g.valid.sum(),g.use.sum())==(115,109,103)
    assert np.allclose(g.H23,(q.pc1_score>q.pc1_q).astype(int))
    h=a.load(a.old/'long/held.csv').query("spec=='strict'")
    p=a.load(a.old/'tables/panel.csv').query("spec=='strict'")[['month','id','sector']]
    e=a.load(a.old/'tables/early_panel.csv').query("spec=='strict'")[['month','id','industry']].rename(columns={'industry':'sector'})
    h=h.merge(pd.concat([p,e]),on=['month','id'],validate='1:1',how='left')
    assert h.sector.notna().all()
    return g,h
def universe(g,h,method):
    v=g.copy()
    if method=='lag1':
        x=read23('features').set_index('holding_month')
        x.index=pd.PeriodIndex(x.index,freq='M')
        delayed,_=score(x,pd.PeriodIndex(g.month,freq='M')-1)
        v[pcs]=delayed[['pc1_score','pc2_score','pc3_score']]
        v['H23']=delayed.pc1_H
        assert np.allclose(v[pcs].iloc[1:],g[pcs].iloc[:-1])
    if method=='ex_electronics':h=h[h.sector!='전기·전자'].copy()
    if method=='equal_sector':
        w=h.w/h.groupby(['month','sector','basket']).w.transform('sum')/h.groupby('month').sector.transform('nunique')
    else:w=h.w/h.groupby(['month','basket']).w.transform('sum')
    assert np.allclose(w.groupby([h.month,h.basket]).sum(),1)
    assert w.groupby([h.month,h.sector,h.basket]).sum().unstack().std(axis=1).max()<1e-10
    r=(w*h.tr).groupby([h.month,h.basket]).sum().unstack().loc[g.month].reset_index(drop=True)
    v[r.columns]=r.where(g.valid,axis=0)
    v['D']=(v.DR+v.DW)/2;v['S']=(v.SR+v.SW)/2
    v['DS']=v.D-v.S;v['robust']=v.DR-v.SR;v['weak']=v.DW-v.SW
    v['QD']=v.DR-v.DW;v['QS']=v.SR-v.SW;v['DDD']=v.QD-v.QS
    if method in ['base','lag1']:assert np.allclose(g.DS,v.DS,equal_nan=True)
    assert np.allclose(v.DDD,v.robust-v.weak,equal_nan=True)
    return v,h.assign(weight=w)
def holm(p):
    p=np.array(p);order=np.argsort(p)
    out=np.empty_like(p)
    out[order]=np.minimum(1,np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)))
    return out
def reg(g,method,rows,tests,omit):
    base=method=='base'
    masks={'all':g.valid}
    if base:
        masks.update(common=g.use,before2026=g.month.lt('2026-01'),ex2020_21=~g.month.str[:4].isin(['2020','2021']))
    for sm,mask in masks.items():
        for target in ['D','S','DS','robust','weak','DDD','QD','QS']:
            for label,cols in models.items():
                if label not in core and target!='DS':continue
                for adjust in [False,True] if base and sm=='all' and label in core else [False]:
                    xx=cols+(a.F if adjust else [])
                    for lag in a.lags if base and sm=='all' and not adjust else [12]:
                        beta,V,ok,adj,_,con,cond=a.fit(g[target].where(mask),g[xx],lag)
                        se=np.sqrt(np.maximum(V.diagonal(),0))
                        assert np.isclose(con.sum(),g.loc[ok,target].mean())
                        key=[method,sm,target,'pc'+label,adjust,lag,ok.sum()]
                        for i,name in enumerate(['const']+xx):
                            t=beta[i]/se[i]
                            rows.append([*key,name,beta[i],se[i],beta[i]-1.96*se[i],beta[i]+1.96*se[i],t,2*norm.sf(abs(t)),adj,con[i],cond])
                        if label=='123':
                            cov=V[1:4,1:4];df=np.linalg.matrix_rank(cov)
                            stat=beta[1:4]@np.linalg.pinv(cov)@beta[1:4]
                            tests.append([*key,df,stat,chi2.sf(stat,df) if df==3 else np.nan])
                if base and sm=='all' and label in core and target in ['DS','DDD']:
                    for i in g.index[g.valid]:
                        b=a.fit(g[target].where(g.index!=i),g[cols])[0]
                        for k,v in zip(cols,b[1:]):omit.append([target,'pc'+label,k,g.month[i],v])
def regression_tables(rows,tests,omit):
    header='universe sample target model ff lag n '
    r=pd.DataFrame(rows,columns=(header+'term beta se lo hi t p adj_R2 contribution condition').split())
    flag=(r.universe=='base')&(r['sample']=='all')&(~r.ff)&(r.lag==12)&r.model.isin(['pc'+k for k in core])&r.term.isin(pcs)
    for y,u in r[flag].groupby('target'):
        assert len(u)==6
        r.loc[u.index,'holm6']=holm(u.p)
    table(tests,header+'df wald p','joint')
    table(omit,'target model term omitted beta','leave_month')
    old=read23('regressions').query("stage=='A' and sample=='all' and lag==12 and model in ['pc1','pcs']")
    match=old[old.term!='const'].copy()
    for i,t in match.iterrows():
        pair=r[flag&(r.target==t.target)&(r.model==('pc123' if t.model=='pcs' else 'pc1'))&(r.term==t.term[:3].upper())]
        assert len(pair)==1 and np.isclose(t.coef,pair.beta.item()) and np.isclose(t.se,pair.se.item())
    for y in ['DS']:
        q=r[flag&(r.target==y)&(r.model=='pc123')].set_index('term')
        for k in pcs:
            rest='pc'+''.join(t[-1] for t in pcs if t!=k)
            u=r.query("universe=='base' and sample=='all' and not ff and lag==12 and target==@y and model==@rest")
            assert len(u)==3
            N=q.loc[k,'n']
            partial=1-((1-q.loc[k,'adj_R2'])*(N-4))/((1-u.iloc[0].adj_R2)*(N-3))
            r.loc[flag&(r.target==y)&(r.model=='pc123')&(r.term==k),'partial_R2']=partial
    save(r,'regressions')
    save(r[flag],'key_slopes')
def explain(g):
    L=read23('loadings')
    x=read23('features').set_index('holding_month')
    save(g.loc[g.valid,pcs].corr().rename_axis('pc').reset_index(),'correlation')
    summary=[];monthly=[]
    for j,k in enumerate(pcs,1):
        w=L.pivot(index='month',columns='key',values='w'+str(j)).loc[g.month,x.columns]
        z=L.pivot(index='month',columns='key',values='z').loc[g.month,x.columns]
        sd=np.sqrt(read23('pca')['var'+str(j)].to_numpy()*len(x.columns))
        parts=(w*z).div(sd,axis=0).reset_index(drop=True)
        assert np.allclose(parts.sum(axis=1),g[k],atol=1e-9)
        monthly.append(pd.concat([g[['month']].assign(pc=k),parts],axis=1))
        for y in ['DS','robust','weak','DDD']:
            coef=parts[g.valid].apply(lambda p:p.cov(g[y][g.valid]))/g[k][g.valid].var()
            assert abs(coef.sum()-a.fit(g[y],g[[k]])[0][1])<1e-10
            for key,val in coef.items():
                summary.append([k,y,key,L.loc[L.key==key,'block'].iloc[0],w[key].mean(),val])
    v=table(summary,'pc target key block avg_weight slope_part','variable_parts')
    save(v.groupby(['pc','target','block']).slope_part.sum().reset_index(),'block_parts')
    save(pd.concat(monthly),'monthly_parts')
def forecast(g,method):
    # The timing rule is defined even if the future outcome is missing.
    records=[];coefs=[]
    u=g[pcs].notna().all(axis=1)&g.valid
    for i in g.index:
        keep=u&(g.index<=i-2)
        n=int(keep.sum())
        if n<36:continue
        y=g.loc[keep,'DS'].to_numpy()
        mu=y.mean();sigma=y.std(ddof=1)
        history=g.loc[keep,'month'].max()
        assert history<=str(pd.Period(g.month[i],freq='M')-2)
        r=dict(universe=method,month=g.month[i],n=n,through=history,actual=g.DS[i],history=mu,vol=sigma)
        for label,cols in models.items():
            xx=np.c_[np.ones(n),g.loc[keep,cols].values]
            beta=np.linalg.lstsq(xx,y,rcond=None)[0]
            now=g.loc[i,cols].to_numpy(float)
            r['pc'+label]=np.r_[1,now]@beta
            for key,b,c in zip(cols,beta[1:],now-xx[:,1:].mean(0)):
                coefs.append([method,g.month[i],'pc'+label,key,b,b*c])
        r['avg']=np.mean([r['pc'+k] for k in core[:3]])
        records.append(r)
    v=pd.DataFrame(records).set_index('month').reindex(g.month).reset_index()
    return v,pd.DataFrame(coefs,columns='universe month model term beta tilt_component'.split())
def evaluate(g,v,method,stats):
    columns=['pc'+k for k in models]+['avg']
    for sm,mask in [('all',g.valid),('before2026',g.month<'2026-01'),('ex2020_21',~g.month.str[:4].isin(['2020','2021']))]:
        for label in columns:
            pred=v[label].where(mask)
            ok=pred.notna()&v.actual.notna()
            e=(pred-v.actual)**2
            for ref in ['history']+(['pc12','pc13','pc23','pc1','pc2','pc3'] if label=='pc123' else []):
                bench=(v[ref]-v.actual)**2
                n,delta,lo,hi=a.mean(e-bench)
                stats.append([method,sm,label,ref,n,g.month[ok].min(),g.month[ok].max(),1-e.mean()/bench[ok].mean(),
                              e.mean()**.5,bench[ok].mean()**.5,(pred[ok]*v.actual[ok]>0).mean(),delta,lo,hi])
def portfolios(g,h,v,method):
    active=v.pc123.notna()
    ok=active&g.use
    W=pd.DataFrame({'fixed':.5,'threshold':.5-.25*g.H23},index=g.index)
    names=['pc'+k for k in core]+['avg']
    for name in names:
        f=(v[name]-v.history)/v.vol
        for k,x in [(name,f.clip(-1,1)),(name+'_sign',np.sign(f))]:
            W[k]=.5+.25*x
            W[k+'_mean']=W.loc[ok,k].mean()
            W[k+'_prior']=W[k].expanding().mean().shift().fillna(.5)
    W=W.where(active,axis=0)
    assert W.loc[active].notna().all().all()
    gross=pd.DataFrame(np.nan,index=g.index,columns=W.columns);turn=gross.copy()
    prev=None
    for i,m in enumerate(g.month):
        if not active[i] or not g.valid[i]:prev=None;continue
        u=h[h.month==m].set_index('id')
        deep=W.iloc[i].values
        w=u.weight.values[:,None]*.5*np.where(u.basket.str.startswith('D').values[:,None],deep,1-deep)
        assert np.allclose(w.sum(0),1) and (w>=0).all() and u.tr.notna().all()
        r=u.tr.to_numpy()@w
        assert np.allclose(r,g.S[i]+deep*g.DS[i],atol=1e-10)
        curr=pd.DataFrame(w,index=u.index)
        gross.iloc[i]=r
        if prev is not None:
            turn.iloc[i]=curr.subtract(prev,fill_value=0).abs().sum().values
        prev=curr.mul(1+u.tr,axis=0).div(1+r,axis=1)
    use=turn.fixed.notna()
    assert (ok==use).all()
    if method=='base':
        ref=read23('ledger_base')
        for k,b in [('fixed','fixed'),('threshold','wide__binary')]:
            assert np.allclose(gross.loc[use,k],ref.loc[use,b+'_gross'])
            assert np.allclose(turn.loc[use,k],ref.loc[use,b+'_turn'])
    return W,gross,turn,use

def attribution(g,v,coef,h,ledger):
    """Post-estimation decomposition, never used to select weights."""
    W,gross,turn,use=ledger
    parts=coef[coef.model=='pc123'].pivot(index='month',columns='term',values='tilt_component').reindex(g.month)
    parts.index=g.index
    move=parts.div(v.vol,axis=0)*.25
    # Apply the same proportional scale to all three terms at a binding weight cap.
    move=move.div((move.sum(axis=1).abs()/.25).clip(lower=1),axis=0)
    assert np.allclose(move.sum(axis=1)[use],W.pc123[use]-.5)
    gain=move.mul(g.DS,axis=0)
    cost=-(turn.pc123-turn.fixed)*.001
    gap=gross.pc123-gross.fixed+cost
    assert np.allclose((gain.sum(axis=1)+cost)[use],gap[use])
    detail=pd.concat([g[['month','DS']],v[['history','pc123']],W.pc123.rename('weight_D'),
                      move.add_suffix('_tilt'),gain.add_suffix('_gross'),cost.rename('cost'),gap.rename('net')],axis=1)
    save(detail[use],'pc_attribution')
    d=h.merge(detail[use][['month','weight_D']],on='month',validate='m:1')
    d['ds_part']=np.where(d.basket.str.startswith('D'),.5,-.5)*d.weight*d.tr
    d['gross']=d.ds_part*(d.weight_D-.5)
    assert np.allclose(d.groupby('month').gross.sum(),(gap-cost)[use])
    save(d.groupby(['month','sector'])[['ds_part','gross']].sum().reset_index(),'sector_attribution')
    save(d[['month','id','name','sector','basket','weight','tr','ds_part','gross']],'stock_attribution')
def strategy(g,v,method,ledger,comp,factors,diagnostics):
    W,gross,turn,use=ledger
    table_out=pd.concat([g[['month','D','S','DS','robust','weak','DDD','valid']+pcs],use.rename('use'),
                        W.add_suffix('_deep'),gross.add_suffix('_gross'),turn.add_suffix('_trade')],axis=1)
    save(table_out,'ledger_'+method)
    names=['pc'+k for k in core]+['avg']
    active=names+[k+'_sign' for k in names]+['threshold']
    monthly=[]; contributions=[]
    for bp in [0,10,30] if method=='base' else [10]:
        net=gross-bp/10000*turn
        for k in active:
            w=W.loc[use,k]
            y=net[k]-net.fixed
            if bp==10:
                diagnostics.append([method,k,use.sum(),w.mean(),w.min(),w.max(),w.std(),turn.loc[use,k].mean(),
                                     net[k].mean()*12,net[k].std()*np.sqrt(12),net[k].min(),net.fixed.mean()*12])
                if method=='base':
                    d=W[k]-.5
                    r=d*g.robust*.5; weak=d*g.weak*.5; cost=-(turn[k]-turn.fixed)*.001
                    assert np.allclose((r+weak+cost)[use],y[use],atol=1e-11)
                    m=pd.DataFrame(dict(month=g.month,model=k,weight=W[k],robust=r,weak=weak,cost=cost,net=y))
                    monthly.append(m[use])
                    for name,ix in [('all',use),*[(year,use&g.month.str.startswith(year)) for year in sorted(g.month[use].str[:4].unique())]]:
                        contributions.append([k,name,ix.sum(),*(m.loc[ix,c].sum()*12/use.sum() for c in ['robust','weak','cost','net'])])
            refs={'fixed':'fixed'}
            if k!='threshold':refs.update(mean=k+'_mean',prior=k+'_prior',threshold='threshold')
            for label,key in refs.items():
                ret=net[k]-net[key]
                masks={'all':use}
                if bp==10:masks.update(before2026=g.month.lt('2026-01'),ex2020_21=~g.month.str[:4].isin(['2020','2021']),
                    skip_best=(g.index!=ret.idxmax()),skip_worst=(g.index!=ret.idxmin()),skip_feb_sep26=~g.month.isin(['2026-02','2026-09']))
                for sm,ix in masks.items():
                    for lag in a.lags if bp==10 and method=='base' and sm=='all' else [12]:
                        n,mu,lo,hi=a.mean(ret.where(ix),lag)
                        comp.append([method,k,label,bp,sm,lag,n,12*mu,12*lo,12*hi])
                if method=='base' and bp==10 and label in ['fixed','mean']:
                    for model,j in [('mean',0),('CAPM',1),('FF3',3),('FF5',5),('FF5M',6)]:
                        cols=a.F[:j];beta,V,ok,adj,_,con,cond=a.fit(ret,g[cols])
                        se=np.sqrt(V.diagonal())
                        for i,c in enumerate(['const']+cols):
                            factors.append([k,label,model,c,ok.sum(),beta[i],se[i],beta[i]-1.96*se[i],beta[i]+1.96*se[i],
                                            beta[i]/se[i],adj,con[i]])
    if method=='base':
        save(pd.concat(monthly),'monthly_attribution')
        table(contributions,'model period n robust weak cost annual','annual_attribution')
def execute():
    g,h=data()
    explain(g)
    rows=[];tests=[];omit=[];stats=[];pred=[];coefs=[];comp=[];fac=[];profiles=[]
    for method in ['base','lag1','ex_electronics','equal_sector']:
        z,u=universe(g,h,method)
        reg(z,method,rows,tests,omit)
        v,b=forecast(z,method)
        pred.append(v[v.n.notna()]);coefs.append(b)
        evaluate(z,v,method,stats)
        ledger=portfolios(z,u,v,method)
        if method=='base':attribution(z,v,b,u,ledger)
        strategy(z,v,method,ledger,comp,fac,profiles)
    regression_tables(rows,tests,omit)
    forecasts=pd.concat(pred)
    frozen=read23('forecasts').query("target=='DS' and model in ['pc1','pcs']")
    for name,label in [('pc1','pc1'),('pcs','pc123')]:
        u=forecasts.query("universe=='base'").dropna(subset=['actual'])
        f=frozen[frozen.model==name]
        assert u.month.tolist()==f.month.tolist() and np.allclose(u[label],f.prediction)
    save(forecasts,'forecasts')
    save(pd.concat(coefs),'expanding_slopes')
    table(stats,'universe sample model ref n start end oos_R2 rmse ref_rmse hit mse_diff lo hi','scores')
    table(comp,'universe model ref bp sample lag n annual lo hi','comparisons')
    table(fac,'policy ref model term n beta se lo hi t adj_R2 contribution','factor_regressions')
    table(profiles,'universe model n avg_D min_D max_D std_D trades annual vol worst fixed_annual','profiles')
    (dest/'inputs.json').write_text(json.dumps(a.inputs,indent=2),encoding='utf8')
    files=[root/'src'/k for k in ['pc24.py','macro23.py','allocation.py','core_study.py','signals.py','fetch.py']]+[dest/'inputs.json',dest/'DESIGN.md']+sorted(dest.glob('*.csv'))
    (dest/'versions.json').write_text(json.dumps({p.relative_to(root).as_posix():digest(p) for p in files},indent=2),encoding='utf8')
if __name__=='__main__':execute()
