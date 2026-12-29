"""R028 paired shrinkage tests and R029 concentration controls."""
import pc27 as ff
from pc27 import root,a,old,prior,prev,digest,pd,np,json,norm,pcs,av,forward,F,terms
d28=root/'runs/pc28';d29=root/'runs/pc29'
sigs=['level','level_add','level_add_term']
steps=[.25,.50,.75,1.]
def put(d,k,x):
    x.to_csv(d/(k+'.csv'),index=False,encoding='utf-8-sig')
    return x
def tab(d,k,rows,head):return put(d,k,pd.DataFrame(rows,columns=head.split()))
def limit(w,maxima,total=1.):
    u=np.asarray(w,float);c=np.broadcast_to(maxima,u.shape)
    assert c.sum()>=total-1.e-10 and np.min(u)>0
    ans=np.zeros_like(u);free=u>0
    while free.any():
        ans[free]=(total-ans[~free].sum())*u[free]/u[free].sum()
        bad=free&(ans>c+1e-12)
        if not bad.any():break
        ans[bad]=c[bad];free[bad]=False
    assert np.isclose(ans.sum(),total)
    return ans
def capped(g,orig,cap):
    v=g.copy();h=orig.copy().reset_index(drop=True)
    h['weight']=h.w/h.groupby(['month','basket']).w.transform('sum')
    h['old']=h.weight
    audit=[]
    for m,p in h.groupby('month'):
        totals=p.groupby(['sector','basket']).old.sum().unstack()
        assert totals.std(axis=1).max()<1e-9
        counts=p.groupby(['sector','basket']).size().unstack().min(axis=1)
        feasible=cap==0 or counts.sum()*cap>=.375-1e-10
        if cap and feasible:
            bound=cap/.375
            sector=dict(zip(counts.index,limit(totals.iloc[:,0],counts.values*bound)))
            for (s,b),u in p.groupby(['sector','basket']):
                h.loc[u.index,'weight']=limit(u.old,bound,sector[s])
        z=h.loc[p.index]
        weights=z.groupby(['sector','basket']).weight.sum().unstack()
        assert weights.std(axis=1).max()<1e-9
        assert np.allclose(weights.sum(),1)
        if feasible and cap:assert z.weight.max()*.375<=cap+1e-10
        audit.append([m,cap,feasible,len(z),p.old.max()*.375,z.weight.max()*.375,(z.weight-p.old).abs().sum()/8,
                      (weights-totals).abs().sum().sum()/8,(z.weight**2).sum()/16])
    audit=pd.DataFrame(audit,columns='month cap feasible n prior_max worst_max moved sector_moved hhi50'.split())
    assert audit.month.equals(g.month)
    v['valid']=g.valid&audit.feasible
    v['use']=g.use&audit.feasible&audit.feasible.shift(fill_value=True)
    r=(h.weight*h.tr).groupby([h.month,h.basket]).sum().unstack().loc[g.month].reset_index(drop=True)
    v[r.columns]=r.where(v.valid,axis=0)
    v['D']=(v.DR+v.DW)/2;v['S']=(v.SR+v.SW)/2
    v['DS']=v.D-v.S;v['robust']=v.DR-v.SR;v['weak']=v.DW-v.SW
    v['G']=10*prev.valuation(h).gap.where(audit.feasible)
    if not cap:np.testing.assert_allclose(v.G,g.G)
    return v,h,audit
def weight(f):
    ready=f.n.ge(36)
    W=pd.DataFrame({'fixed':np.full(len(f),.5)})
    for key,k in zip('ABC',sigs):
        W[key]=.5+.25*((f[k]-f.history)/f.vol).clip(-1,1).where(ready,0).rolling(6,min_periods=1).mean()
    for k in 'AB':
        for lam in steps[:-1]:W[k+str(int(lam*100))]=.5+lam*(W[k]-.5)
    return W,ready
def stats(y,L=12):
    b,V,ok=a.fit(y,pd.DataFrame(index=y.index),L)[:3]
    se=np.sqrt(V[0,0]);t=b[0]/se if se>1e-14 else np.nan
    return [ok.sum(),12*b[0],12*(b[0]-1.96*se),12*(b[0]+1.96*se),t,2*norm.sf(abs(t)),norm.sf(t)]
def attribute(v,W,turn,net,use,label,key,ref,parts,monthly):
    x=W[ref]-.5;y=W[key]-.5
    retained=np.sign(x)*np.minimum(x.abs(),y.abs()).where(x*y>0,0)
    smaller=retained-x
    add=(y-retained).where(x*y>=0,0)
    flip=y.where(x*y<0,0)
    assert np.allclose(smaller+add+flip,y-x)
    lag=((1+v.D).rolling(3).apply(np.prod,raw=True)-(1+v.S).rolling(3).apply(np.prod,raw=True)).shift(2)
    tag=np.select([lag.isna(),(lag<0)&(v.D>0)&(v.DS>0),v.DS>0],['unknown','rebound','other_lead'],default='lagging')
    p=pd.DataFrame(dict(month=v.month,state=tag,lag3=lag,D=v.D,S=v.S,DS=v.DS,old=W[ref],new=W[key],
        reduce=smaller*v.DS,expand=add*v.DS,flip=flip*v.DS,cost=-.001*(turn[key]-turn[ref]),
        net=net[key]-net[ref],strong=(y-x)*v.robust/2,weak=(y-x)*v.weak/2))
    p=p[use].copy()
    assert np.allclose(p.net,p.reduce+p.expand+p.flip+p.cost) and np.allclose(p.net,p.strong+p.weak+p.cost)
    if label=='base':monthly.append(p.assign(model=key,ref=ref))
    for name,d in [('all',p),*p.groupby('state')]:
        parts.append([label,key,ref,name,len(d),*list(d[['reduce','expand','flip','cost','strong','weak','net']].sum()*12/len(p))])
def allocation(v,h,f,label,st):
    W,ready=weight(f);use=ready&v.use
    gross,turn=prior.ledger(v,h,W)
    net=gross-.001*turn
    if label=='base':
        check=ff.read26('ledger').query("h==6 and train==36 and use").pivot(index='month',columns='model',values='gap')
        for key,k in zip('ABC',sigs):
            assert np.allclose((net[key]-net.fixed)[use],check[k])
    maxstock=h.groupby(['month',h.basket.str[0]]).weight.max().unstack().loc[v.month].reset_index(drop=True)/2
    if label=='base':
        st['weights'].append(pd.concat([v[['month','use','D','S']],W],axis=1)[ready])
    for k in W:
        d=(net[k]-net.fixed).where(use)
        ma=np.maximum(maxstock.D*W[k],maxstock.S*(1-W[k]))
        pre=(W[k]-.5)[use]
        st['policy'].append([label,k,use.sum(),W[k][use].mean(),pre.abs().mean(),np.sqrt((pre**2).mean()),ma[use].max(),
            turn[k][use].mean(),12*net[k][use].mean(),net[k][use].std()*np.sqrt(12),d.mean()*12,d.std()*np.sqrt(12),net[k][use].min()])
    for k in ['B','C']:
        for ref in ['fixed','A25','A50','A75','A']+(['B25','B50','B75','B'] if k=='C' else []):
            attribute(v,W,turn,net,use,label,k,ref,st['parts'],st['monthly'])
            for bp in ([0,10,30] if label=='base' else [10]):
                d=(gross[k]-gross[ref]-bp/10000*(turn[k]-turn[ref])).where(use)
                masks={'all':use,'pre26':use&(v.month<'2026-01'),'no_feb':use&(v.month!='2026-02'),'no_best':use&(v.index!=d.idxmax())}
                for name,sel in masks.items():
                    if name!='all' and bp!=10:continue
                    r=d.where(sel)
                    b,V=a.fit(r,v[F])[:2];m=1.96*np.sqrt(V[0,0])
                    for L in (a.lags if label=='base' and name=='all' and bp==10 else [12]):
                        st['pairs'].append([label,k,ref,name,bp,L,*stats(r,L),12*b[0],12*(b[0]-m),12*(b[0]+m)])
    # A pure shrink cannot change direction. Report mean exposure matched counterfactual too.
    if label=='base':
        for k in 'BC':
            r=W.A[use]-.5;t=W[k][use]-.5
            lam=np.clip((r@t)/(r@r),0,1)
            scale=t.abs().mean()/r.abs().mean()
            w=W[['fixed',k]].copy()
            w['project']=.5+lam*(W.A-.5)
            w['absolute']=.5+scale*(W.A-.5)
            if (w.absolute-.5).abs().max()>.25:w.absolute=w.absolute.clip(.25,.75)
            gross0,tr=prior.ledger(v,h,w);n0=gross0-.001*tr
            for key,val in [('project',lam),('absolute',scale)]:
                st['matched'].append([k,key,val,*stats((n0[k]-n0[key]).where(use))])
    return use
def macro(v,tag,mask,reg,wild):
    z=forward(v,6)
    y=z.DS.where(mask)
    x=v[pcs+av+['G']+terms]
    for spec,X in [('macro',x),('plus6',pd.concat([x,v[F].rolling(6).sum().shift(-5)],axis=1))]:
        ff.regress(reg,[tag,spec],y,X)
        for k in ['G','term_mid']:
            frac,p=prior.nested(y,X,list(X.drop(columns=k)),[k],prior.wild_draws(len(v),12,9999))
            wild.append([tag,spec,k,y.count(),prior.maximum(y.notna(),6),frac,p])
def stamp(d):
    (d/'inputs.json').write_text(json.dumps(a.inputs,indent=2),encoding='utf8')
    files=[root/'src'/k for k in ['pc28.py','pc27.py','pc26.py','pc25.py','pc24.py','allocation.py','macro23.py','core_study.py']]+[d/'inputs.json',d28/'DESIGN.md']+sorted(d.glob('*.csv'))
    (d/'versions.json').write_text(json.dumps({p.relative_to(root).as_posix():digest(p) for p in files},indent=2),encoding='utf8')
def extra(v,h,f,tag,rows,reference=None):
    W,ready=weight(f);use=ready&v.use
    comp={}
    if reference is None:
        for m in ['B','C']:
            change=W[m]-W.A
            w=change.where(ready).expanding().mean().shift(1).fillna(0)
            W[m+'_shift']=(W.A+change[use].mean()*ready).clip(.25,.75)
            W[m+'_past']=(W.A+w).clip(.25,.75)
            W[m+'_constant']=.5+(W[m][use].mean()-.5)*ready
            comp[m]=['A',m+'_shift',m+'_past',m+'_constant']
    else:
        for k in 'ABC':
            W['original_'+k]=reference[k]
            comp['original_'+k]=['fixed',k]
        comp['original_C'].append('original_A')
        comp['C']=['A']
    gross,turn=prior.ledger(v,h,W)
    net=gross-.001*turn
    for m,refs in comp.items():
        for r in refs:
            delta=W[m]-W[r]
            y=(net[m]-net[r]).where(use)
            for sample,mask in [('all',use),('pre26',use&(v.month<'2026-01')),('2026',use&(v.month>='2026-01'))]:
                mix=delta[mask].mean()*v.DS[mask].mean()*12
                timing=(delta[mask]*v.DS[mask]).mean()*12-mix
                cost=-.012*(turn[m]-turn[r])[mask].mean()
                assert np.isclose(y[mask].mean()*12,mix+timing+cost)
                rows.append([tag,m,r,sample,mix,timing,cost,*stats(y.where(mask))])
    return W
def path_checks(monthly,g):
    rows=[];years=[]
    for (key,ref),d in monthly.groupby(['model','ref']):
        z=d.set_index('month').reindex(g.month)
        for l in [1,3,6]:
            prevD=(1+g.D).rolling(l).apply(np.prod,raw=True).shift(2)
            prevS=(1+g.S).rolling(l).apply(np.prod,raw=True).shift(2)
            state=np.select([g.DS.le(0),(prevD<prevS)&g.D.gt(0),prevD.isna()],
                            ['lagging','rebound','unknown_lead'],default='other_lead')
            for name,u in z.groupby(state):
                v=u.dropna(subset=['net'])
                rows.append([key,ref,l,name,len(v),v.net.sum()*12/len(d),v.net.mean(),v.old.mean(),v.new.mean()])
        for year,u in d.groupby(d.month.str[:4]):
            years.append([key,ref,year,len(u),*list(u[['reduce','expand','flip','cost','net']].sum()*12/len(d))])
    tab(d28,'rebound_checks',rows,'model ref lookback state n contribution mean old new')
    tab(d28,'year_parts',years,'model ref year n reduce expand flip cost net')
def run():
    d29.mkdir(exist_ok=True)
    g,orig=ff.load();h=prev.stock_inputs(orig)
    x0=ff.read26('features').drop(columns='month')
    reg=[];wild=[];fore=[];audit=[];monthly=[];extras=[];reference=None
    st={k:[] for k in ['policy','weights','monthly','parts','pairs','matched']}
    for cap in [0,.2,.15,.1,.05]:
        tag='cap'+str(round(100*cap)) if cap else 'base'
        print(tag,flush=True)
        v,u,t=capped(g,h,cap)
        audit.append(t)
        monthly.append(v[['month','D','S','DS','valid','use','G']].assign(universe=tag))
        macro(v,tag,v.valid,reg,wild)
        if cap==.05:
            macro(g,'base_on5',forward(v,6).DS.notna(),reg,wild)
            continue
        x=x0.copy();x.G=v.G
        z=forward(v,6)
        f=prev.forecast(x,z,6)
        use=allocation(v,u,f,tag,st)
        w=extra(v,u,f,tag,extras,reference)
        if not cap:reference=w
        for k,model in zip('ABC',sigs):
            ok=f.n.ge(36)&f.actual.notna()
            err=(f[model]-f.actual)**2
            ref=(f.history-f.actual)**2
            fore.append([tag,k,ok.sum(),prior.maximum(ok,6),1-err[ok].mean()/ref[ok].mean(),(f.loc[ok,model]*f.actual[ok]>0).mean()])
    for tag in ['equal_sector','ex_electronics']:
        v,u=old.universe(g,h,tag)
        f=ff.read26('forecasts').query('h==6 and universe==@tag').set_index('month').reindex(g.month).reset_index()
        allocation(v,u,f,tag,st)
    put(d29,'concentration',pd.concat(audit))
    put(d29,'monthly',pd.concat(monthly))
    tab(d29,'forecasts',fore,'universe model n disjoint r2 hit')
    fit=tab(d29,'regressions',reg,'universe model'+ff.suffix)
    q=pd.DataFrame(wild,columns='universe model term n disjoint partial_R2 p_wild'.split())
    q=q.merge(fit.query("lag==12 and term in ['G','term_mid']"),on=['universe','model','term','n'])
    idx=q.universe.isin(['cap10','cap15','cap20'])&q.model.eq('plus6')&q.term.eq('G')
    for col in ['p','p_wild']:q.loc[idx,'holm_'+col]=old.holm(q.loc[idx,col])
    put(d29,'main',q)
    put(d28,'weights',pd.concat(st['weights']))
    path_checks(put(d28,'attribution',pd.concat(st['monthly'])),g)
    head='n annual lo hi t p p_one'
    tab(d28,'sensitivity',extras,'universe model ref sample mix timing cost '+head)
    tab(d28,'matched',st['matched'],'model match scale '+head)
    tab(d28,'policy',st['policy'],'universe model n mean_D abs_tilt rms_tilt max_stock trade annual volatility excess tracking worst')
    tab(d28,'paths',st['parts'],'universe model ref state n reduce expand flip cost strong weak net')
    pairs=tab(d28,'pairs',st['pairs'],'universe model ref sample bp lag '+head+' alpha alpha_lo alpha_hi')
    base=pairs.query("universe=='base' and sample=='all' and bp==10 and lag==12 and ref in ['A25','A50','A75','A']").copy()
    base['holm']=old.holm(base.p)
    base['all_one_sided']=base.groupby('model').p_one.transform('max')
    put(d28,'primary',base)
    stamp(d28);stamp(d29)
    print(base.round(5).to_string(index=False))
if __name__=='__main__':run()
