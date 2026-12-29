"""R027. Factor attribution, rolling beta pricing and characteristic regressions."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import pc26 as prev
from pc26 import root,a,old,prior,digest,pd,np,json,norm,chi2,pcs,av,forward
import trap_identification as ti
dest=root/'runs/pc27'
F=a.F
models={'mean':[],'CAPM':F[:1],'FF3':F[:3],'FF3M':F[:3]+['WML'],'FF5':F[:5],'FF5M':F}
sigs=['level','level_add','level_interaction','level_add_term']
beta=['b_'+k for k in F]
groups=['deep','weak','dw']
ctrl=['size','leverage','momentum']
terms=['term_side','term_mid']
def save(df,key):df.to_csv(dest/(key+'.csv'),encoding='utf-8-sig',index=False)
def table(rows,cols,key):
    d=pd.DataFrame(rows,columns=cols.split());save(d,key);return d
def read26(k):return a.load(prev.dest/(k+'.csv'),prev.dest)
def regress(rows,tag,y,x,ls=a.lags):
    for L in ls:
        v=a.fit(y,x,L)
        if v is None:continue
        b,V,m,adj,inf,c,cond=v
        se=np.sqrt(np.maximum(V.diagonal(),0))
        assert abs(c.sum()-np.asarray(y)[m].mean())<1e-9
        for j,key in enumerate(['const',*x.columns]):
            t=b[j]/se[j] if se[j]>1e-12 else np.nan
            rows.append([*tag,L,m.sum(),key,b[j],se[j],t,2*norm.sf(abs(t)),b[j]-1.96*se[j],b[j]+1.96*se[j],adj,c[j],cond])
suffix=' lag n term coef se t p lo hi adj_R2 contribution condition'
def load():
    g,h=old.data()
    check=a.sample()
    assert np.allclose(g[F+['RF']],check[F+['RF']])
    x=read26('features')
    assert x.month.equals(g.month)
    for col in [*pcs,*av,'G',*terms]:g[col]=x[col]
    r=a.load(a.dest/'rmw_sample.csv',a.dest)
    g=g.merge(r[['month','ann','qtr']],on='month',validate='1:1')
    return g,h
def strategy(g,u,f,method):
    f=f.query("universe==@method and h==6").set_index('month').reindex(g.month).reset_index()
    ready=f.n.ge(36)
    w=pd.DataFrame({'fixed':np.full(len(f),.5)})
    for k in sigs:
        w[k]=.5+.25*((f[k]-f.history)/f.vol).clip(-1,1).where(ready,0).rolling(6,min_periods=1).mean()
    gross,trade=prior.ledger(g,u,w)
    net=gross-.001*trade
    for k in sigs:
        g[k]=(net[k]-net.fixed).where(ready&g.use)
        g[k+'_weight']=w[k].where(ready)
    g['increment']=g.level_add_term-g.level_add
    g['Dex']=g.D-g.RF;g['Sex']=g.S-g.RF
    g['dynamic_ex']=(net.level_add_term-g.RF).where(ready&g.use)
    g['fixed_ex']=(net.fixed-g.RF).where(ready&g.use)
    if method=='base':
        z=read26('ledger').query('h==6 and train==36 and use').pivot(index='month',columns='model',values='gap')
        assert np.allclose(g.set_index('month').loc[z.index,sigs],z[sigs])
    return g
def series(g,h):
    regr=[];rm=[];cond=[];joint=[];mac=[];monthly=[];diff=[];omit=[]
    f=read26('forecasts')
    for method in ['base','ex_electronics','equal_sector']:
        v,u=old.universe(g,h,method)
        v=strategy(v,u,f,method)
        val=read26('valuations').query('universe==@method').reset_index(drop=True)
        assert val.month.equals(v.month)
        v['G']=val.gap*10
        ys=['Dex','Sex','DS','robust','weak','QD','QS','DDD',*sigs,'increment','dynamic_ex','fixed_ex']
        if method=='base':ys+=['P3_P2','P3_P0','P1_P0','P3_M3']
        monthly.append(v[['month',*ys,*F,'RF',*terms,'G',*pcs,*av,*[k+'_weight' for k in sigs]]].assign(universe=method))
        for y in ys:
            for sm,mask in [('all',v.valid),('before2026',v.month<'2026-01'),('no_feb26',v.month!='2026-02')]:
                if sm!='all' and (method!='base' or y not in ['DS','level_add','level_add_term','increment']):continue
                r=v[y].where(mask)
                for key,cols in models.items():
                    regress(regr,[method,sm,y,key],r,v[cols])
            if method!='base' or y not in ['DS','robust','weak','level_add','level_add_term','increment','P3_P2']:continue
            y0=v[y].where(v.ann.notna()&v.qtr.notna())
            fit=[]
            for mode in ['ann','qtr']:
                xx=v[F].copy();xx.RMW=v[mode]
                regress(rm,[y,mode],y0,xx)
                fit.append(a.fit(y0,xx))
            delta=fit[1][0][0]-fit[0][0][0]
            s=np.sqrt(a.nw(fit[1][4]-fit[0][4],12)[0,0])
            diff.append([y,y0.count(),delta,delta-1.96*s,delta+1.96*s])
            for i in v.index[v[y].notna()]:
                b=a.fit(v[y].where(v.index!=i),v[F])[0][0]
                omit.append([y,v.month[i],b])
            m=v[y].notna();mid=v.term_mid
            for state in ['beta','alpha_beta']:
                base=v[F].copy()
                if state=='alpha_beta':base['term_mid']=mid
                x=base.copy()
                for k in F:x['Hx'+k]=(mid-(0 if state=='alpha_beta' else mid[m].mean()))*v[k]
                regress(cond,[y,state],v[y],x)
                b,V,ok,adj=a.fit(v[y],x)[:4]
                stat=b[-6:]@np.linalg.pinv(V[-6:,-6:])@b[-6:]
                frac,p=prior.nested(v[y],x,list(base),list(x)[-6:],prior.wild_draws(len(v)))
                joint.append([y,state,m.sum(),mid[m].sum(),stat,chi2.sf(stat,6),frac,p])
        for n in [1,6]:
            z=forward(v,n)
            factors=v[F].rolling(n).sum().shift(1-n)
            for label,mask in [('all',v.valid),('before2026',z.end<'2026-01'),('no_feb26',(z.end<'2026-02')|(v.month>'2026-02'))]:
                for target,r0 in [('compound',z.DS),('sum',v.DS.rolling(n).sum().shift(1-n))]:
                    r=r0.where(mask)
                    for key,xx in [('macro',v[pcs+av+['G']+terms]),('plus6',pd.concat([v[pcs+av+['G']+terms],factors],axis=1))]:
                        regress(mac,[method,label,n,target,key],r,xx)
    wild=[]
    for panel0 in monthly:
        method=panel0.universe.iloc[0]
        r=panel0.DS
        # Match the compound target using the observed style returns.
        d=panel0.Dex+panel0.RF;s=panel0.Sex+panel0.RF
        y=((1+d).rolling(6).apply(np.prod,raw=True)-(1+s).rolling(6).apply(np.prod,raw=True)).shift(-5)
        xx=pd.concat([panel0[pcs+av+['G']+terms],panel0[F].rolling(6).sum().shift(-5)],axis=1)
        for end in [6,12,18]:
            for k in ['term_mid','G']:
                frac,pv=prior.nested(y,xx,list(xx.drop(columns=k)),[k],prior.wild_draws(len(y),end,9999))
                wild.append([method,end,k,y.count(),frac,pv])
    table(wild,'universe block term n partial_R2 p_wild','macro_wild')
    save(pd.concat(monthly),'monthly')
    ts=table(regr,'universe sample target model'+suffix,'timeseries')
    save(ts.query("term=='const' and lag==12"),'alpha')
    table(rm,'target basis'+suffix,'rmw')
    table(diff,'target n delta lo hi','rmw_difference')
    table(omit,'target omitted alpha','omit')
    table(cond,'target state'+suffix,'conditional')
    table(joint,'target state n middle wald p_hac partial_R2 p_wild','joint')
    mc=table(mac,'universe sample h target model'+suffix,'macro')
    return ts,mc
def panel(g,h):
    p=a.load(a.old/'tables/panel.csv').query("spec=='strict' and month<='2026-11'").copy()
    assert (p.available<=p.cutoff).all() and (p.cutoff<p['T']).all()
    fin=a.load(a.old/'tables/versions_linked.csv')
    fin['rcept_no']=fin.rcept_no.astype('Int64').astype('string')
    fin=fin.merge(ti.accounts(),on=['rcept_no','fs_div'],how='left',validate='m:1')
    keys=['id','corp_code','kind','date','fs_div']
    p=p.merge(fin[keys+['debt','assets']],on=keys,how='left',validate='m:1')
    p['leverage']=p.debt.where(p.debt>=0)/p.assets
    p['logBM']=np.log(p.bm);p['size']=np.log(p.cap)
    p['deep']=p.value_group.eq('D')*1.
    p['weak']=p.basket.isin(['DW','SW'])*1.-.5
    p['dw']=p.deep*p.weak
    r=a.load(a.old/'tables/security.csv').pivot(index='month',columns='id',values='tr').reindex(index=g.month)
    held=h.pivot(index='month',columns='id',values='tr').reindex(index=g.month,columns=r.columns)
    assert (r-held).abs().max().max()<1e-9
    r=r.fillna(held)
    im=pd.MultiIndex.from_frame(p[['month','id']])
    def vals(d):return d.stack().reindex(im).to_numpy()
    p['tr']=vals(r)
    p['tr6']=vals((1+r).rolling(6).apply(np.prod,raw=True).shift(-5)-1)
    p['momentum']=vals((1+r).rolling(11).apply(np.prod,raw=True).shift(2)-1)
    o=a.load(a.old/'tables/outcomes.csv').query("spec=='strict' and mature")
    p=p.merge(o[['month','id','A','B','trap','profit4','stock12','peer12']],how='left',on=['month','id'],validate='1:1')
    p['joint']=p.A*p.B
    p['rel']=p.stock12-p.peer12
    p['change']=p.profit4-p.profit
    p=p.merge(g[['month','valid','RF','term_mid','G',*pcs]],on='month',validate='m:1')
    p['ex']=p.tr-p.RF
    p['tr_valid']=p.tr.where(p.valid)
    p['n_beta']=0
    p['through']=''
    p[beta]=np.nan
    for i,m in enumerate(g.month):
        if i<25:continue
        idx=p.index[p.month.eq(m)]
        hist=slice(max(0,i-37),i-1)
        Y=r.reindex(columns=p.loc[idx,'id']).iloc[hist].values-g.RF.iloc[hist].values[:,None]
        X=np.c_[np.ones(len(Y)),g[F].iloc[hist]]
        assert g.month.iloc[i-2]==str(pd.Period(m,freq='M')-2)
        p.loc[idx,'through']=g.month.iloc[i-2]
        for col,j in enumerate(idx):
            ok=np.isfinite(Y[:,col])
            p.loc[j,'n_beta']=ok.sum()
            if ok.sum()>=24:
                b=np.linalg.lstsq(X[ok],Y[ok,col],rcond=None)[0]
                p.loc[j,beta]=b[1:]
    cols=['month','id','name','sector','cutoff','available','value_group','basket','size','profit','logBM','leverage','momentum',*groups,
          'tr','tr_valid','tr6','ex','A','B','joint','trap','rel','change','n_beta','through',*beta,'G','term_mid',*pcs]
    save(p[cols],'firms')
    return p
def panel_fit(v,y,cols):
    # Absorb both effects, then form the issuer + month - intersection sandwich.
    firm=pd.factorize(v.id)[0];month=pd.factorize(v.month)[0]
    D=np.column_stack([np.eye(i.max()+1)[i] for i in [firm,month]])
    z=v[[y,*cols]].to_numpy(dtype=float,copy=True)
    b,_,rank,_=np.linalg.lstsq(D,z,rcond=None)
    z-=D@b
    X=z[:,1:];r=z[:,0]
    n,k=X.shape;dof=n-rank-k
    b,_,rk,_=np.linalg.lstsq(X,r,rcond=None)
    if rk<k or dof<1:return None
    err=r-X@b
    U=(X@np.linalg.inv(X.T@X))*err[:,None]
    def meat(i):
        m=np.zeros((i.max()+1,k))
        np.add.at(m,i,U)
        return m.T@m*len(m)/(len(m)-1)
    V=(meat(firm)+meat(month)-U.T@U*n/(n-1))*(n-1)/dof
    se=np.sqrt(np.where(V.diagonal()>=0,V.diagonal(),np.nan))
    return b,se,1-(err@err)/dof/(r@r)*(n-rank),dof
def cross(p,g):
    slopes=[];audit=[];means=[];effects=[];pan=[];cover=[]
    held=p[p.basket.notna()].copy()
    allchars=ctrl+['logBM','profit']
    for key,u in [('all',p),('held',held)]:
        for m,v in u.groupby('month'):
            cover.append([key,m,len(v),v.id.nunique(),*v[['tr','tr6','leverage','momentum','b_HML','A','B','joint']].count()])
    specs=[]
    for k,x,sec in [('prices',beta,False),('prices_sector',beta,True),('prices_chars',beta+allchars,True),
                    ('chars',allchars,True),('chars_matched',allchars,True)]:
        specs.append((k,p.dropna(subset=beta) if k=='chars_matched' else p,'ex',x,sec))
    specs.append(('chars_ex_extreme',p[p.logBM<4],'ex',allchars,True))
    specs.append(('prices_chars_ex_extreme',p[p.logBM<4],'ex',beta+allchars,True))
    for y in ['tr_valid','tr6','A','B','joint','rel','change','trap']:
        specs.append(('held',held,y,groups+ctrl,True))
        specs.append(('unadjusted',held,y,groups,True))
        if y in ['tr_valid','tr6','A','joint']:
            specs.append(('ex_electronics',held[held.sector!='전기·전자'],y,groups+ctrl,True))
            specs.append(('profit_control',held,y,groups+ctrl+['profit'],True))
        if y in ['tr_valid','tr6']:
            specs.append(('held_betas',held,y,groups+ctrl+beta,True))
            specs.append(('held_matched',held.dropna(subset=beta),y,groups+ctrl,True))
            specs.append(('held_trim',held.assign(**{y:held.groupby('month')[y].transform(lambda z:z.clip(z.quantile(.01),z.quantile(.99)))}),y,groups+ctrl,True))
    for k,u,y,x,sector in specs:
        co=[]
        v=u.dropna(subset=[y,*x]).copy()
        for m,d in v.groupby('month'):
            M=np.column_stack([np.ones(len(d)),d[x]])
            if sector:M=np.column_stack([M,pd.get_dummies(d.sector,drop_first=True,dtype=float)])
            n,j=M.shape
            good=n>j+1 and np.linalg.matrix_rank(M)==j
            audit.append([k,y,m,n,j,int(good)])
            if not good:continue
            b=np.linalg.lstsq(M,d[y].values,rcond=None)[0]
            val=dict(zip(x,b[1:len(x)+1]))
            if 'dw' in x:val.update(strong_DS=val['deep']-.5*val['dw'],weak_DS=val['deep']+.5*val['dw'])
            co.append(dict(month=m,**val))
            slopes.extend([[k,y,m,n,j,t,c] for t,c in val.items()])
        if not co:continue
        L=pd.DataFrame(co).set_index('month').reindex(g.month).reset_index(drop=True)
        for t in L:
            regress(means,[k,y,t],L[t],g[[]])
            if k in ['held','ex_electronics','held_trim'] and t in ['deep','dw','strong_DS','weak_DS'] and L[t].count()>16:
                for z in [terms,pcs+['G']+terms,pcs+av+['G']+terms]:
                    regress(effects,[k,y,t,len(z)],L[t],g[z])
        if k=='held':
            for spec in ['constant','macro']:
                args=x.copy()
                if spec=='macro':
                    for z in ['term_mid','G']:
                        v['c_'+z]=v[z]-g[z].mean()
                        for t in groups:
                            name=t+'_'+z
                            v[name]=v[t]*v['c_'+z];args.append(name)
                ans=panel_fit(v,y,args)
                if ans is None:continue
                b,s,adj,dof=ans
                for t,est,se in zip(args,b,s):
                    pan.append([spec,y,t,len(v),v.id.nunique(),v.month.nunique(),est,se,est-1.96*se,est+1.96*se,adj,dof])
    table(cover,'scope month n issuers tr tr6 leverage momentum beta A B joint','coverage')
    table(pan,'model target term n firms months coef se lo hi within_adj_R2 dof','fixed')
    table(audit,'model target month n k identified','checks')
    table(slopes,'model target month n k variable slope','slopes')
    table(effects,'model target variable controls'+suffix,'fmb_macro')
    return table(means,'model target variable'+suffix,'fmb')
def check_gap(g):
    # Follow-up diagnostics after examining the estimates. All 6m returns here hold the original firm.
    raw=pd.read_csv(dest/'slopes.csv')
    v=read26('valuations')
    y=raw.query("target=='tr6' and variable in ['deep','dw','strong_DS','weak_DS']")
    checks=[];rob=[];phase=[]
    x=g[pcs+av+terms+['G']].copy()
    ff=g[F].rolling(6).sum().shift(-5)
    end=g.month.shift(-5)
    for spec in ['held','held_trim','ex_electronics','held_betas']:
        z=y[y.model==spec].pivot(index='month',columns='variable',values='slope').reindex(g.month).reset_index(drop=True)
        for gap in (['base','ex_electronics'] if spec=='ex_electronics' else ['base']):
            x['G']=10*v.loc[v.universe==gap,'gap'].values
            for key in ['deep','dw','strong_DS','weak_DS']:
                for sample,sel in [('all',end.notna()),('before2026',end<'2026-01'),('no_feb26',(end<'2026-02')|(g.month>'2026-02')),
                                   ('common',forward(g,6).DS.notna())]:
                    r=z[key].where(sel)
                    for label,X in [('macro',x),('plus6',pd.concat([x,ff],axis=1))]:
                        regress(checks,[spec,gap,key,sample,label],r,X,[12])
                        if sample=='all' and key in ['weak_DS','dw'] and spec in ['held','ex_electronics']:
                            frac,p=prior.nested(r,X,list(X.drop(columns='G')),['G'],prior.wild_draws(len(g),12,9999))
                            rob.append([spec,gap,key,label,len(r.dropna()),frac,p])
                        if sample=='all' and label=='macro' and spec=='held':
                            for j in range(6):
                                ok=r.notna()&(g.index%6==j)
                                A=np.column_stack([np.ones(ok.sum()),X[ok]])
                                if np.linalg.matrix_rank(A)<A.shape[1]:continue
                                b=np.linalg.lstsq(A,r[ok],rcond=None)[0]
                                phase.append([key,j,ok.sum(),b[-1]])
    table(checks,'model gap variable sample controls'+suffix,'gap_checks')
    table(rob,'model gap variable controls n partial_R2 p_wild','gap_wild')
    table(phase,'variable offset n slope_G','phase')
def execute():
    g,h=load()
    print('Time series',flush=True)
    s,m=series(g,h)
    print('Firm data',flush=True)
    p=panel(g,h)
    print('Cross sections',flush=True)
    f=cross(p,g)
    check_gap(g)
    t=s.query("lag==12 and universe=='base' and sample=='all' and model=='FF5M' and term=='const' and target in ['DS','level_add','level_add_term']").copy()
    t['variable']='alpha'
    q=m.query("lag==12 and universe=='base' and sample=='all' and model=='plus6' and target=='compound' and h==6 and term in ['G','term_mid']").copy()
    q['variable']=q.term
    d=f.query("lag==12 and model=='held' and target in ['tr_valid','tr6','joint'] and variable in ['deep','dw']")
    primary=pd.concat([t,q,d])[['model','target','variable','n','coef','se','t','p','lo','hi']]
    assert len(primary)==11 and primary.p.notna().all()
    primary['holm']=old.holm(primary.p)
    save(primary,'primary')
    print(primary.round(5).to_string(index=False))
    (dest/'inputs.json').write_text(json.dumps(a.inputs,indent=2),encoding='utf8')
    files=[root/'src'/k for k in ['pc27.py','pc26.py','pc25.py','pc24.py','macro23.py','allocation.py','core_study.py','signals.py','trap_identification.py']]+[dest/'inputs.json',dest/'DESIGN.md',a.old/'raw/woo/METHODOLOGY.md']+sorted(dest.glob('*.csv'))
    (dest/'versions.json').write_text(json.dumps({p.relative_to(root).as_posix():digest(p) for p in files},indent=2),encoding='utf8')
if __name__=='__main__':execute()
