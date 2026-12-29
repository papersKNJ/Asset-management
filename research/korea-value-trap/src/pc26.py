"""R026: as-of valuation spreads, financing bands, lags and dynamic allocation."""
import pc25 as prior
from pc25 import old,a,root,pd,np,json,digest,pcs,H,chi2,norm,score,forward,maximum
dest=root/'runs/pc26'
av=prior.av
inter=['gap_'+c for c in pcs]
lags=[f'{c}_{w}' for w in ['1_3','4_6','7_12'] for c in pcs]
bands=['term_side','term_mid','credit_side','credit_mid']
design={
 'linear':pcs,'level':pcs+av,'bands':pcs+bands,'lag':pcs+lags,'value':['G'],
 'add':pcs+['G'],'interaction':pcs+['G']+inter,'level_add':pcs+av+['G'],
 'level_interaction':pcs+av+['G']+inter,'combined':pcs+av+bands+lags+['G']+inter}
# Post-estimation diagnostics, excluded from the 24 primary tests.
design.update(term_only=pcs+bands[:2],credit_only=pcs+bands[2:],delay3=['lag3_'+k for k in pcs])
design.update(level_add_term=design['level_add']+bands[:2],level_add_delay=design['level_add']+design['delay3'])
tests={'term':(pcs+['term_side'],['term_mid']),'credit':(pcs+['credit_side'],['credit_mid']),
       'lag':(pcs,lags),'value':(pcs,['G']),'interaction':(design['add'],inter),
       'level_interaction':(design['level_add'],inter)}
def save(v,name):v.to_csv(dest/(name+'.csv'),index=False,encoding='utf-8-sig')
def tab(rows,cols,key):
    v=pd.DataFrame(rows,columns=cols.split());save(v,key);return v
def stock_inputs(h):
    p=a.load(a.old/'tables/panel.csv').query("spec=='strict'")
    e=a.load(a.old/'tables/early_panel.csv').query("spec=='strict'")
    e['available']=e.date
    u=pd.concat([p,e])[['month','id','cutoff','T','basket','available','date','bm','book','cap','w']]
    v=h.merge(u,on=['month','id','T','basket'],suffixes=('','_check'),how='left',validate='1:1')
    assert len(v)==5432 and (v.available<=v.cutoff).all() and (v.date<=v.cutoff).all() and (v.cutoff<v['T']).all()
    assert np.allclose(v.bm,v.book/v.cap) and (v.bm>0).all() and np.allclose(v.w,v.w_check)
    return v
def valuation(u):
    d=u.assign(style=u.basket.str[0],wgt=.5*u.weight)
    idx=[d.month,d['style']]
    assert np.allclose(d.wgt.groupby(idx).sum(),1)
    bm=(d.wgt*d.bm).groupby(idx).sum().unstack()
    geom=(d.wgt*np.log(d.bm)).groupby(idx).sum().unstack()
    d0=d.groupby('month')[['cutoff','T']].first()
    d0['available_max']=d.groupby('month').available.max()
    d0['count']=d.groupby('month').size()
    d0['bm_D']=bm.D;d0['bm_S']=bm.S
    d0['ratio']=bm.D/bm.S;d0['gap']=np.log(d0.ratio)
    d0['geo']=geom.D-geom.S
    b=(d.weight*d.bm).groupby([d.month,d.basket]).sum().unstack()
    d0['high_gap']=np.log(b.DR/b.SR);d0['low_gap']=np.log(b.DW/b.SW)
    assert (d0.gap>0).all()
    return d0.reset_index()
def macro(g,shift=0):
    f=old.read23('features').set_index('holding_month')
    f.index=pd.PeriodIndex(f.index,freq='M')
    months=pd.period_range('2016-04','2026-11',freq='M')
    series,_=score(f,months)
    u=series[['pc1_score','pc2_score','pc3_score']].copy()
    u.index=months;u.columns=pcs
    ix=pd.PeriodIndex(g.month,freq='M')-shift
    x=u.loc[ix].reset_index(drop=True)
    assert np.allclose(x,g[pcs])
    x[av]=x[pcs].abs()
    for r,s in [(1,3),(4,6),(7,12)]:
        w=u.shift(r).rolling(s-r+1).mean().loc[ix]
        for c in pcs:x[f'{c}_{r}_{s}']=w[c].values
    histories={i:u.shift(i).loc[ix].reset_index(drop=True) for i in range(13)}
    x[design['delay3']]=histories[3].values
    assert np.isfinite(x.values).all() and histories[12].notna().all().all()
    # Use the contemporaneous training distribution for the current PC3 direction.
    refs=old.read23('loadings').query("month=='2017-05'").set_index('key').loc[f.columns,'w3'].values
    rows=[]
    for j,t in enumerate(ix):
        train=f.loc[:t-1]
        z=(train-train.mean())/train.std()
        vec=np.linalg.svd(z.values,full_matrices=False)[2][2]
        vec*=np.sign(vec@refs)
        pc3=(z.values@vec);pc3/=pc3.std(ddof=1)
        for k in ['term','credit','fund','PC3']:
            v=pc3 if k=='PC3' else train[k].values
            cur=float(x.loc[j,k] if k=='PC3' else f.loc[t,k])
            lo,hi=np.quantile(v,[1/3,2/3]);q1,q3=np.quantile(v,[.25,.75])
            side=int(cur>hi)-int(cur<lo)
            rows.append([g.month[j],str(t),str(t-1),k,len(v),cur,lo,hi,side,q1,q3,int(cur>q3)-int(cur<q1)])
    b=pd.DataFrame(rows,columns='month applied through key n current lower upper side q1 q3 side50'.split())
    for k in ['term','credit','fund','PC3']:
        side=b[b.key==k].side.to_numpy()
        x[k+'_side']=side;x[k+'_mid']=(side==0).astype(int)
    return x,histories,b
def inputs(g,u,x,field='gap'):
    v=valuation(u)
    assert g.month.equals(v.month)
    x=x.copy()
    x['G']=v[field]*10
    # Arbitrary fixed center affects the main effects but not the test of all interactions.
    x[inter]=x[pcs].mul(x.G-5,axis=0)
    x['prior_DS']=g.DS.shift(2)
    return x,v
def reg(g,x,z,method,draws,store):
    h=int(z.h.iloc[0])
    cases={'all':z.DS.notna()}
    if method=='base':cases.update(before2026=z.end.lt('2026-01'),no_feb26=(z.end.lt('2026-02')|z.month.gt('2026-02')))
    for sm,mask in cases.items():
        main=method=='base' and sm=='all'
        for target in (['DS','log','r_part','w_part','D','S'] if main else ['DS']):
            y=z[target].where(mask)
            for key,(base,extra) in tests.items():
                cols=base+extra
                for L in (a.lags if main and target=='DS' else [12]):
                    fit=a.fit(y,x[cols],L)
                    stamp=[method,sm,h,target,key,L,int(y.count())]
                    if fit is None:
                        store['joint'].append([*stamp,len(extra),0,*([np.nan]*6)])
                        continue
                    b,V,ok,adj,_,con,cond=fit
                    q=len(extra);C=V[-q:,-q:]
                    rank=np.linalg.matrix_rank(C)
                    stat=b[-q:]@np.linalg.pinv(C)@b[-q:]
                    frac,wild=prior.nested(y,x,base,extra,draws if L==12 and main and target=='DS' else None)
                    store['joint'].append([*stamp,q,rank,stat,chi2.sf(stat,q) if q==rank else np.nan,frac,wild,adj,cond])
                    se=np.sqrt(np.maximum(0,np.diag(V)))
                    for j,c in enumerate(['const']+cols):
                        t=b[j]/se[j] if se[j]>1e-12 else np.nan
                        store['coef'].append([*stamp,c,b[j],se[j],b[j]-1.96*se[j],b[j]+1.96*se[j],t,2*norm.sf(abs(t)),adj,con[j]])
                    if L!=12:continue
                    eye=np.eye(len(b))
                    contrast={}
                    if key in ['term','credit']:
                        contrast={'middle_low':eye[-1]+eye[-2],'middle_high':eye[-1]-eye[-2],'middle_tails':eye[-1]}
                    if key=='interaction':
                        contrast={'all_zero':eye[-4]}
                        for j,c in enumerate(pcs):
                            for sign in [-1,1]:
                                contrast[c+('_neg' if sign<0 else '_pos')]=eye[-4]+.5*sign*eye[j-3]
                    for name,vec in contrast.items():
                        beta=vec@b;m=1.96*np.sqrt(max(0,vec@V@vec))
                        store['contrast'].append([method,sm,h,target,key,name,beta,beta-m,beta+m])
            if main and target=='DS':
                for label,cols in [('alone',['G']),('past',pcs+['prior_DS','G']+inter),('interaction',pcs+['G']+inter)]:
                    fit=a.fit(y,x[cols])
                    b,V,ok,adj=fit[:4]
                    for j,k in enumerate(['const']+cols):
                        if k in ['G','prior_DS']+inter:
                            m=1.96*np.sqrt(V[j,j])
                            store['aux'].append([h,label,ok.sum(),k,b[j],b[j]-m,b[j]+m,adj])
def distribution(g,x,z,b,h,store):
    for field in ['side','side50']:
        for key in b.key.unique():
            side=b.loc[b.key.eq(key),field].reset_index(drop=True)
            for val in [-1,0,1]:
                mask=side.eq(val)&z.DS.notna()
                store['band'].append([h,key,field,val,maximum(mask,h),*a.mean(z.DS.where(mask))])
    for L in [-1,0,1]:
        for C in [-1,0,1]:
            m=x.term_side.eq(L)&x.credit_side.eq(C)&z.DS.notna()
            store['grid'].append([h,L,C,maximum(m,h),*a.mean(z.DS.where(m))])
    for j in range(1,13):
        if h!=1:continue
        for kind,y in [('available',g.DS.shift(1-j)),('common12',g.DS.shift(1-j).where(forward(g,12).DS.notna()))]:
            beta,V,ok,adj=a.fit(y,x[pcs])[:4]
            for i,k in enumerate(pcs,1):
                se=np.sqrt(V[i,i])
                store['local'].append([kind,j,k,ok.sum(),beta[i],beta[i]-1.96*se,beta[i]+1.96*se,2*norm.sf(abs(beta[i]/se)),adj])
def lag_scan(g,z,h,histories,store):
    for j,f in histories.items():
        beta,V,ok,adj=a.fit(z.DS,f)[:4]
        for i,c in enumerate(pcs,1):
            se=np.sqrt(V[i,i])
            store['scan'].append([h,j,c,ok.sum(),beta[i],beta[i]-1.96*se,beta[i]+1.96*se,2*norm.sf(abs(beta[i]/se)),adj])
def summary(store):
    pre='universe sample h target test lag n '
    J=pd.DataFrame(store['joint'],columns=(pre+'df rank stat p_hac partial_R2 p_wild adj_R2 condition').split())
    m=(J.universe=='base')&(J['sample']=='all')&(J.target=='DS')&(J.lag==12)
    assert m.sum()==24
    for name in ['wild','hac']:
        J.loc[m,'holm_'+name]=old.holm(J.loc[m,'p_'+name].fillna(1))
    save(J,'joint');save(J[m],'primary')
    tab(store['coef'],pre+'term beta se lo hi t p adj_R2 contribution','regressions')
    tab(store['contrast'],'universe sample h target test contrast beta lo hi','contrasts')
    tab(store['aux'],'h model n term beta lo hi adj_R2','value_controls')
    tab(store['band'],'h variable boundaries regime disjoint n mean lo hi','bands')
    tab(store['grid'],'h term credit disjoint n mean lo hi','grid')
    for key,head in [('local','sample step'),('scan','h delay')]:
        df=pd.DataFrame(store[key],columns=(head+' term n beta lo hi p adj_R2').split())
        for _,u in df.groupby(head.split()[0]):df.loc[u.index,'holm']=old.holm(u.p)
        df['holm_all']=old.holm(df.p)
        save(df,key)

def forecast(x,z,h):
    arr=x.to_numpy();names=list(x.columns)
    ids={name:[names.index(k) for k in cols] for name,cols in design.items()}
    y=z.DS.to_numpy()
    rows=[]
    for i in range(len(z)):
        idx=np.flatnonzero(np.isfinite(y)&(np.arange(len(y))<=i-h-1))
        if len(idx)<24:continue
        yy=y[idx];mu=yy.mean()
        row=dict(month=z.month[i],through=z.end[idx[-1]],n=len(idx),history=mu,vol=yy.std(ddof=1),actual=y[i],end=z.end[i],h=h)
        assert row['through']<=str(pd.Period(z.month[i],freq='M')-2)
        data=arr[np.r_[idx,i]].copy()
        # Center both ingredients in the training fold, before standardizing products.
        for j,k in enumerate(inter):
            g=data[:,names.index('G')];p=data[:,names.index(pcs[j])]
            data[:,names.index(k)]=(g-g[:-1].mean())*(p-p[:-1].mean())
        avg=data[:-1].mean(0);sd=data[:-1].std(0)
        A=(data-avg)/np.where(sd>1.e-10,sd,1)
        for model,ix in ids.items():
            u=A[:,ix]
            X=u[:-1]
            coef=np.linalg.solve(X.T@X+len(idx)*.25*np.eye(len(ix)),X.T@(yy-mu))
            row[model]=mu+u[-1]@coef
        rows.append(row)
    return pd.DataFrame(rows).set_index('month').reindex(z.month).reset_index()
def compare(g,f,h,method,rows):
    for tr in [36,24]:
        ready=f.n.ge(tr)
        for name in design:
            for ref in ['history','linear','add','level','level_add']:
                if name==ref:continue
                for sample,m in [('all',ready),('before2026',ready&f.end.lt('2026-01')),('no_feb26',ready&(f.end.lt('2026-02')|f.month.gt('2026-02')))]:
                    u=f.actual.where(m);ok=u.notna()
                    if not ok.any():continue
                    err=(f[name]-u)**2;ctrl=(f[ref]-u)**2
                    n,delta,lo,hi=a.mean(err-ctrl)
                    rows.append([method,h,tr,name,ref,sample,n,maximum(ok,h),g.month[ok].min(),g.month[ok].max(),1-err.mean()/ctrl.mean(),
                                 err.mean()**.5,ctrl.mean()**.5,(u[ok]*f.loc[ok,name]>0).mean(),delta,lo,hi])
def policies(g,u,fs,method,results,books,common):
    w={'fixed':np.full(len(g),.5)};keys=[]
    for h,f in fs.items():
        for tr in [36,24]:
            ready=f.n.ge(tr);use=ready&g.use
            for name in design:
                k=f'h{h}_n{tr}_'+name
                tilt=.25*((f[name]-f.history)/f.vol).clip(-1,1)
                v=.5+tilt.where(ready,0).rolling(h,min_periods=1).mean()
                w[k]=v.values
                w[k+'_mean']=np.where(ready,v[use].mean(),.5)
                w[k+'_prior']=v.where(ready).expanding().mean().shift().fillna(.5).values
                keys.append((h,tr,name,k,ready,use))
    W=pd.DataFrame(w)
    gross,turn=prior.ledger(g,u,W)
    net=gross-.001*turn
    for h,tr,name,k,ready,use in keys:
        s=f'h{h}_n{tr}_'
        if method=='base':
            books.append(pd.DataFrame(dict(month=g.month,h=h,train=tr,model=name,deep=W[k],use=use,prior=W[k+'_prior'],avg=W[k+'_mean'],
                       gross=gross[k],trade=turn[k],fixed_gross=gross.fixed,fixed_trade=turn.fixed,gap=net[k]-net.fixed))[ready])
        refs={'fixed':'fixed','linear':s+'linear','level':s+'level','mean':k+'_mean','prior':k+'_prior'}
        if name in ['interaction','combined','level_interaction','level_add_term','level_add_delay']:refs.update(add=s+'add',level_add=s+'level_add')
        for ref,r in refs.items():
            if k==r:continue
            for bp in ([0,10,30] if method=='base' and ref=='fixed' else [10]):
                d=(gross[k]-gross[r]-bp/10000*(turn[k]-turn[r])).where(use)
                masks={'all':use}
                if bp==10 and ref in ['fixed','add','level','level_add']:
                    masks.update(before2026=use&g.month.lt('2026-01'),no_feb26=use&g.month.ne('2026-02'),
                                 full=use&ready.shift(h,fill_value=False),drop_best=use&(g.index!=d.idxmax()))
                    if h<=6:masks['common6']=use&fs[6].n.ge(tr)
                for sample,mask in masks.items():
                    if not mask.any():continue
                    n,mu,lo,hi=a.mean(d.where(mask))
                    results.append([method,h,tr,name,ref,bp,sample,n,g.month[mask].min(),g.month[mask].max(),W[k][mask].mean(),
                                    W[k][mask].min(),W[k][mask].max(),turn[k][mask].mean(),mu*12,lo*12,hi*12])
        if method=='base' and h==6 and tr==36:
            pay=u.merge(pd.DataFrame({'month':g.month,'tilt':W[k]-.5})[use],on='month',validate='m:1')
            pay['part']=pay.tilt*pay.weight*pay.tr*np.where(pay.basket.str.startswith('D'),.5,-.5)
            assert np.allclose(pay.groupby('month').part.sum(),(gross[k]-gross.fixed)[use])
            common.append(pay[['month','sector','id','name','basket','tr','weight','tilt','part']].assign(model=name))
def checks(g,x,method,draws,aux,phase,paths):
    z=forward(g,6)
    pieces={'value_after_level':(pcs+av,['G']),'term_after_gap':(pcs+['G','term_side'],['term_mid']),
            'term_after_level_gap':(pcs+av+['G','term_side'],['term_mid']),
            'delayed_PC1':(design['delay3'][1:],['lag3_PC1']),
            'delay_after_current':(pcs,design['delay3']),
            'delay_PC1_after_current':(pcs+design['delay3'][1:],['lag3_PC1'])}
    for name,(base,extra) in pieces.items():
        for sample,keep in [('all',z.DS.notna()),('before2026',z.end.lt('2026-01')),('no_feb26',z.end.lt('2026-02')|z.month.gt('2026-02'))]:
            y=z.DS.where(keep)
            frac,wild=prior.nested(y,x,base,extra,draws)
            b,V,ok,adj=a.fit(y,x[base+extra])[:4]
            for j,k in enumerate(extra,len(base)+1):
                m=1.96*np.sqrt(V[j,j])
                aux.append([method,sample,name,k,ok.sum(),b[j],b[j]-m,b[j]+m,frac,wild,adj])
        if method!='base':continue
        for offset in range(6):
            sel=z.DS.notna()&(g.index%6==offset)
            X=np.c_[np.ones(sel.sum()),x.loc[sel,base+extra]]
            if np.linalg.matrix_rank(X)<X.shape[1]:continue
            b=np.linalg.lstsq(X,z.DS[sel],rcond=None)[0]
            for j,k in enumerate(extra,len(base)+1):phase.append([name,k,offset,sel.sum(),b[j]])
    for j in range(12):
        for sm,sel in [('all',g.valid.shift(-j,fill_value=False)),('common12',forward(g,12).DS.notna())]:
            y=g.DS.shift(-j).where(sel)
            y=y.where(g.month.shift(-j).lt('2026-01'))
            b,V,ok,adj=a.fit(y,x[pcs])[:4]
            for k,c in enumerate(pcs,1):
                m=1.96*np.sqrt(V[k,k])
                paths.append([method,sm,j+1,c,ok.sum(),b[k],b[k]-m,b[k]+m])
def execute():
    g,h=old.data()
    h=stock_inputs(h)
    draws=prior.wild_draws(len(g))
    store={k:[] for k in ['joint','coef','contrast','band','grid','aux','local','scan']}
    predictions=[];scores=[];book=[];results=[];stocks=[];values=[];aux=[];phase=[];paths=[]
    for method in ['base','geo','ex_electronics','equal_sector','lag1']:
        print(method,flush=True)
        u,held=old.universe(g,h,method)
        raw,history,b=macro(u,int(method=='lag1'))
        x,v=inputs(u,held,raw,'geo' if method=='geo' else 'gap')
        checks(u,x,method,draws,aux,phase,paths)
        values.append(v.assign(universe=method))
        if method=='base':
            save(held[['month','id','name','cutoff','available','date','T','sector','basket','cap','book','bm','weight']],'stocks')
            save(pd.concat([u[['month']],x],axis=1),'features')
            save(b,'boundaries')
        fs={}
        for length in H:
            z=forward(u,length)
            reg(u,x,z,method,draws,store)
            if method=='base':
                distribution(u,x,z,b,length,store)
                lag_scan(u,z,length,history,store)
            f=forecast(x,z,length)
            compare(u,f,length,method,scores)
            predictions.append(f[f.n.notna()].assign(universe=method))
            fs[length]=f
        policies(u,held,fs,method,results,book,stocks)
    summary(store)
    tab(aux,'universe sample model term n beta lo hi partial_R2 p_wild adj_R2','diagnostics')
    tab(phase,'model term offset n beta','nonoverlap')
    tab(paths,'universe sample step term n beta lo hi','local_before2026')
    pred=pd.concat(predictions)
    check=a.load(prior.dest/'forecasts.csv',prior.dest).query("universe=='base'")
    assert np.allclose(check[['level','linear']],pred.query("universe=='base'")[['level','linear']])
    save(pd.concat(values),'valuations')
    save(pred,'forecasts')
    save(pd.concat(stocks),'stock_parts6')
    save(pd.concat(book),'ledger')
    tab(scores,'universe h train model ref sample n disjoint first last oos_R2 rmse ref_rmse hit mse_delta lo hi','scores')
    tab(results,'universe h train model ref bp sample n first last mean_D min_D max_D trades annual lo hi','policies')
    (dest/'inputs.json').write_text(json.dumps(a.inputs,indent=2),encoding='utf8')
    files=[root/'src'/k for k in ['pc26.py','pc25.py','pc24.py','macro23.py','allocation.py','core_study.py','signals.py','fetch.py']]+[dest/'inputs.json',dest/'DESIGN.md']+sorted(dest.glob('*.csv'))
    (dest/'versions.json').write_text(json.dumps({p.relative_to(root).as_posix():digest(p) for p in files},indent=2),encoding='utf8')
if __name__=='__main__':execute()
