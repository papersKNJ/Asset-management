"""R023, expanding macro PCA, month-by-month signals and same-security comparisons."""
import allocation as a
from allocation import root, pd, np, json, hashlib
from fetch import RAW
dest=root/'runs/macro23'
raw=RAW/'ecos/wide'
groups=['curve','money','demand','industry','external']
# name, label, formula, input(s), lag, sign used only to orient the stress axis
spec=[
 ('term','국고채 장단기차','spread','ten one',2,-1),
 ('credit','회사채 신용스프레드','spread','aa three',2,1),
 ('fund','단기자금 스프레드','spread','cp cd',2,1),
 ('m2','광의통화 M2','yoy','m2',4,-1),
 ('impulse','예금은행 총대출 증가율 변화','accel','loans',4,-1),
 ('inflation','소비자물가','yoy','cpi',3,1),
 ('retail','실질 소매판매','yoy3','retail',4,-1),
 ('capex','설비투자','yoy3','capex',4,-1),
 ('sentiment','소비자심리지수','gap','sentiment',2,-1),
 ('ip','광공업생산','yoy3','ip',4,-1),
 ('util','제조업 평균가동률','diff3','util',4,-1),
 ('inventory','제조업 재고율','diff3','inventory',4,1),
 ('fx','원/달러 월평균','fx3','fx',2,1),
 ('exports','수출물량','yoy3','exports',3,-1),
 ('tot','순상품교역조건','yoy','tot',3,-1)]
meta=pd.DataFrame(spec,columns='key label transform inputs lag stress'.split()).set_index('key')
meta['block']=np.repeat(groups,3)
inputs={}
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def track(f):
    inputs[f.relative_to(root).as_posix()]=digest(f)
    return f
def save(df,k):df.to_csv(dest/(k+'.csv'),index=False,encoding='utf-8-sig')
def data():
    vals={}; sources=[]
    records=json.loads(track(dest/'series.json').read_text('utf8'))
    for r in records:
        name=r['name']; p=track(raw/('m_'+name+'.json'))
        res=json.loads(p.read_bytes())['StatisticSearch']
        table=res['row']; row=table[0]
        assert len(table)==int(res['list_total_count'])
        for v in table:
            assert v['STAT_CODE']==r['stat']
            assert '/'.join(v['ITEM_CODE'+str(i)] for i in range(1,5) if v['ITEM_CODE'+str(i)])==r['item']
        months=pd.PeriodIndex([x['TIME'] for x in table],freq='M')
        assert months.equals(pd.period_range(months[0],months[-1],freq='M'))
        vals[name]=pd.Series([float(x['DATA_VALUE']) for x in table],index=months)
        assert np.isfinite(vals[name]).all()
        url='https://ecos.bok.or.kr/api/StatisticSearch/{key}/json/kr/1/5000/'+r['stat']+'/M/199901/202611/'+r['item']
        sources.append(dict(**r,table=row['STAT_NAME'],item1=row['ITEM_NAME1'],item2=row['ITEM_NAME2'],unit=row['UNIT_NAME'],
                            start=str(months[0]),end=str(months[-1]),n=len(table),url=url,sha256=digest(p)))
    save(pd.DataFrame(sources),'sources')
    d=pd.DataFrame(vals).sort_index()
    save(d.rename_axis('month').reset_index(),'raw_monthly')
    return d
def transform(d,alt=False):
    x={}
    for key,_,op,src,lag,_ in spec:
        names=src.split();v=d[names[0]]; y3=v.rolling(3).mean()
        if op=='spread':z=v-d['three' if key=='term' and alt else names[1]]
        elif op=='yoy':z=100*(v/v.shift(12)-1)
        elif op=='accel':z=(100*(v/v.shift(12)-1)).diff(6)
        elif op=='yoy3':z=100*(y3/y3.shift(12)-1)
        elif op=='diff3':z=y3.diff(12)
        elif op=='gap':z=v-100
        elif op=='fx3':z=100*(v/v.shift(3)-1)
        else:raise KeyError(key)
        x[key]=z.shift(lag)
    return pd.DataFrame(x)
def score(x,months,signs=None,detail=False):
    # Index is the holding month where the row can first be used.
    val=x.to_numpy(float); rows=[]; ls=[]; last=None
    if signs is None:signs=meta.loc[x.columns,'stress']
    direction=np.array(signs,float);direction/=np.linalg.norm(direction)
    for month in months:
        i=x.index.get_loc(month)
        assert i>=60 and np.isfinite(val[:i+1]).all()
        history=val[:i]
        z=(val[:i+1]-history.mean(0))/history.std(0,ddof=1)
        _,sv,vt=np.linalg.svd(z[:-1],full_matrices=False)
        vt*=np.where(vt@direction>=0,1.,-1.)[:,None]
        if last is None:ref=vt.copy()
        vt[1:3]*=np.where((vt[1:3]*ref[1:3]).sum(1)>=0,1.,-1.)[:,None]
        share=sv**2/(sv@sv)
        projected=vt[:3].T@(vt[:3]@direction)
        row=dict(month=str(month),n=i,train_end=str(x.index[i-1]),var1=share[0],var2=share[1],var3=share[2],
                 var123=sum(share[:3]),align=vt[0]@direction,cosine=vt[0]@last if last is not None else np.nan,
                 ratio=(sv[0]/sv[1])**2)
        last=vt[0]
        for j in [1,2]:
            row[f'pc{j+1}_score']=z[-1]@vt[j]/(sv[j]/np.sqrt(i-1))
            row[f'pc{j+1}_align']=vt[j]@ref[j]
        for label,w in [('pc1',vt[0]),('pc123',projected),('equal',direction)]:
            u=z@w; h=u[:-1];s=u[-1];q=np.quantile(h,.75)
            row.update({label+'_rank':(h<s).mean(),label+'_H':int(s>q),label+'_score':s/h.std(ddof=1),label+'_q':q/h.std(ddof=1)})
        rows.append(row)
        if detail:
            for j,key in enumerate(x.columns):
                lag=meta.loc[key,'lag']
                ls.append([str(month),key,meta.loc[key,'block'],str(month-int(lag)),str(month-int(lag)-1),val[i,j],z[-1,j],
                           *vt[:3,j],vt[0,j]*z[-1,j]/(sv[0]/np.sqrt(i-1)),projected[j],vt[0,j]**2])
    return pd.DataFrame(rows),pd.DataFrame(ls,columns='month key block observed trained_through value z w1 w2 w3 contribution w_projected weight_sq'.split())
def signals(d,g):
    months=pd.PeriodIndex(g.month,freq='M')
    x=transform(d).loc[:months[-1]].dropna()
    assert x.index.equals(pd.period_range(x.index[0],months[-1],freq='M'))
    main,l=score(x,months,detail=True)
    assert np.allclose(l.groupby('month').contribution.sum(),main.pc1_score)
    save(l,'loadings');save(main,'pca')
    save(x.rename_axis('holding_month').reset_index(),'features')
    save(meta.reset_index(),'dictionary')
    save(x.loc[x.index<months[0]].corr().rename_axis('key').reset_index(),'training_corr')
    save(l.groupby(['month','block'])[['weight_sq','contribution']].sum().reset_index(),'block_contributions')
    stats=l.groupby('key').agg(avg_w=('w1','mean'),min_w=('w1','min'),max_w=('w1','max'),mean_squared=('weight_sq','mean'),
                               positive_fraction=('w1',lambda s:(s>0).mean()),mean_abs_contribution=('contribution',lambda s:s.abs().mean()))
    save(meta.join(stats).reset_index(),'summary_loadings')
    z=l.pivot(index='month',columns='key',values='z').loc[g.month].reset_index(drop=True)
    b=pd.DataFrame({group:(z[sub.index]*sub.stress).mean(axis=1) for group,sub in meta.groupby('block')})
    save(pd.concat([g[['month']],b],axis=1),'block_signals')
    # R022 uses credit level to orient the sign of the first eigenvector.
    old=pd.DataFrame(dict(credit=d.aa-d.three,change=(d.aa-d.three).diff(3),
                           slope=d.cd-d.ten,cd3=d.cd.diff(3))).shift(2)
    short,_=score(old.loc[x.index],months,[1,0,0,0])
    long,_=score(old.loc['2001-03':months[-1]],months,[1,0,0,0])
    assert np.allclose(long.pc1_rank,g.rank1) and np.array_equal(long.pc1_H,g.H)
    sets={'wide':(main,'pc1'),'three_pc':(main,'pc123'),'equal':(main,'equal'),'legacy':(long,'pc1'),'same_start':(short,'pc1')}
    checks={'term_10_3':transform(d,True).loc[x.index],'delay':x.shift(1).dropna()}
    checks['reduced13']=x.drop(columns=['fund','util'])
    for group in groups:checks['omit_'+group]=x.drop(columns=meta.index[meta.block==group])
    for label,frame in checks.items():sets[label]=(score(frame,months)[0],'pc1')
    sig={}
    for label,(v,k) in sets.items():
        sig[label]=pd.DataFrame(dict(month=g.month,model=label,rank1=v[k+'_rank'],H=v[k+'_H'],score=v[k+'_score'],n=v.n))
    save(pd.concat(sig.values()),'signals')
    return sig,z,b
def portfolios(g,sig):
    h=a.load(a.old/'long/held.csv').query("spec=='strict'")
    sectors=a.load(a.dest/'stock_contribution.csv',a.dest)[['month','id','sector']]
    # Sectors also required on restart months for the next observed trade.
    p=a.load(a.old/'tables/panel.csv').query("spec=='strict'")[['month','id','sector']]
    e=a.load(a.old/'tables/early_panel.csv').query("spec=='strict'")[['month','id','industry']].rename(columns={'industry':'sector'})
    h=h.merge(pd.concat([p,e]),on=['month','id'],validate='1:1',how='left')
    assert h.sector.notna().all() and len(sectors)==h.month.isin(g.month[g.use]).sum()
    targets={'fixed':np.full(len(g),.5)}
    for label,v in sig.items():
        for mode,key in [('binary','H'),('smooth','rank1')]:
            k=label+'__'+mode
            w=.5-.25*v[key]
            targets[k]=w.to_numpy()
            targets[k+'_mean']=np.full(len(g),w[g.use].mean())
            targets[k+'_prior']=w.expanding().mean().shift().fillna(.5).to_numpy()
    W=pd.DataFrame(targets)
    save(pd.concat([g[['month']],W],axis=1),'deep_weights')
    output={}
    for universe in ['base','ex_electronics','equal_sector']:
        prev=None
        gross=pd.DataFrame(np.nan,index=g.index,columns=W.columns)
        turn=gross.copy()
        for i,m in enumerate(g.month):
            if not g.valid[i]:prev=None;continue
            v=h[h.month.eq(m)].set_index('id')
            if universe=='ex_electronics':v=v[v.sector.ne('전기·전자')]
            if universe=='equal_sector':w=v.w/v.groupby(['sector','basket']).w.transform('sum')/v.sector.nunique()
            else:w=v.w/v.groupby('basket').w.transform('sum')
            assert w.groupby([v.sector,v.basket]).sum().unstack().std(axis=1).max()<1e-10
            deep=W.iloc[i].to_numpy()
            target=.5*w.to_numpy()[:,None]*np.where(v.basket.str.startswith('D').to_numpy()[:,None],deep,1-deep)
            assert np.allclose(target.sum(0),1) and (target>=0).all()
            curr=pd.DataFrame(target,index=v.index)
            r=v.tr.to_numpy()@target
            gross.iloc[i]=r
            if g.use[i]:
                turn.iloc[i]=1 if prev is None else curr.subtract(prev,fill_value=0).abs().sum().to_numpy()
                assert prev is not None or i==0
            prev=curr.mul(1+v.tr,axis=0).div(1+r,axis=1)
        if universe=='base':
            assert np.allclose(gross['legacy__binary'],g.P1,equal_nan=True)
        output[universe]=(gross,turn)
        save(pd.concat([g[['month']],gross.add_suffix('_gross'),turn.add_suffix('_turn')],axis=1),'ledger_'+universe)
    gross,turn=output['base']
    assert np.allclose(gross['wide__smooth'],g.S+g.DS*W['wide__smooth'],equal_nan=True)
    net=gross-.001*turn
    assert np.allclose(net.legacy__binary-net.fixed,g.P1_P0,equal_nan=True)
    assert np.allclose(net.legacy__smooth-net.legacy__smooth_mean,g.smooth_smoothM,equal_nan=True)
    return W,output

def compare(g,sig,W,out):
    rows=[];pieces=[];periods=[];profile=[];targets={}
    for sample,(gross,turn) in out.items():
        base=g.use
        for label,v in sig.items():
            if sample!='base' and label not in ['wide','legacy','reduced13','three_pc']:continue
            h=v.H
            for mode in ['binary','smooth']:
                k=label+'__'+mode
                net=gross[k]-.001*turn[k]
                profile.append([sample,label,mode,base.sum(),h.sum(),h[base].sum(),(h.diff().fillna(h)>0).sum(),
                                W[k][base].mean(),turn[k][base].mean(),net.mean()*12,net.std()*np.sqrt(12),net.min()])
                refs={'fixed':'fixed','mean':k+'_mean','prior':k+'_prior','legacy':'legacy__'+mode,
                      'same_start':'same_start__'+mode,'equal':'equal__'+mode,'wide':'wide__'+mode}
                for ref,k0 in refs.items():
                    if k==k0:continue
                    d=gross[k]-gross[k0]; c=turn[k]-turn[k0]
                    if sample=='base' and ref in ['mean','fixed']:
                        tilt=W[k]-W[k0]
                        r=tilt*g.robust/2;w=tilt*g.weak/2
                        assert np.allclose(r+w,d,equal_nan=True,atol=1e-12)
                        for block,sel in [('all',base),('on',h.eq(1)),('off',h.eq(0)),('pre26',g.month.lt('2026-01'))]:
                            ix=base&sel
                            pieces.append([label,mode,ref,block,ix.sum(),*(s[ix].sum()*12/base.sum() for s in [r,w,-.001*c,d-.001*c])])
                        if label in ['wide','three_pc','reduced13','legacy']:
                            targets[label+'_'+mode+'_'+ref]=d-.001*c
                    for bp in [0,10,30] if sample=='base' else [10]:
                        y=d-bp/10000*c
                        masks={'all':base}
                        if bp==10:masks.update(before2026=g.month.lt('2026-01'),exclude2020_21=~g.month.str[:4].isin(['2020','2021']))
                        for key,mask in masks.items():
                            vals=y.where(mask)
                            for lag in (a.lags if key=='all' and sample=='base' and bp==10 else [12]):
                                n,mu,lo,hi=a.mean(vals,lag)
                                rows.append([sample,label,mode,ref,bp,key,lag,n,12*mu,12*lo,12*hi])
                if sample=='base' and mode=='binary':
                    for _,u in g[h.eq(1)].groupby(h.ne(h.shift()).cumsum()):
                        ix=u.index; s=u[u.use]
                        gap=net-gross.fixed+.001*turn.fixed
                        n,mu,lo,hi=a.mean(gap.where(~gap.index.isin(ix)))
                        periods.append([label,u.month.iloc[0],u.month.iloc[-1],len(ix),len(s),s.DS.mean(),s.robust.mean(),s.weak.mean(),
                                        gap.loc[ix].sum(min_count=1),n,12*mu,12*lo,12*hi])
    save(pd.DataFrame(rows,columns='universe model mode ref bp sample lag n annual lo hi'.split()),'comparisons')
    save(pd.DataFrame(profile,columns='universe model mode n high_all high_use runs avg_D turnover annual volatility worst'.split()),'profiles')
    save(pd.DataFrame(pieces,columns='model mode ref subset n robust weak cost total'.split()),'decomp')
    save(pd.DataFrame(periods,columns='model start end calendar use DS robust weak sum_net omit_n omit_annual omit_lo omit_hi'.split()),'episodes')
    save(pd.concat([g[['month','valid','use','DS','robust','weak','DDD']],pd.DataFrame(targets)],axis=1),'monthly')
    return targets

def regress(g,sig,z,b,targets):
    rows=[];pred=[];sc=[];state=[]
    x=pd.read_csv(dest/'pca.csv')[['pc1_score','pc2_score','pc3_score']].copy()
    x['H']=sig['wide'].H
    x['rank1']=sig['wide'].rank1
    x['old_rank']=g.rank1
    x['three_rank']=sig['three_pc'].rank1
    x['equal_rank']=sig['equal'].rank1
    x['same_rank']=sig['same_start'].rank1
    x=pd.concat([x,b,z.add_prefix('z_'),g[a.F]],axis=1)
    def record(stage,y,dep,model,cols,keep,sample='all'):
        for lag in (a.lags if sample=='all' else [12]):
            result=a.fit(dep.where(keep),x[cols],lag)
            if result is None:continue
            beta,V,ok,adj,_,con,cond=result
            se=np.maximum(0,V.diagonal())**.5
            for j,k in enumerate(['const']+cols):
                t=beta[j]/se[j] if se[j]>1e-13 else np.nan
                rows.append([stage,y,model,sample,lag,ok.sum(),k,beta[j],se[j],beta[j]-1.96*se[j],beta[j]+1.96*se[j],t,adj,con[j],cond])
    models=dict(state=['H'],pc1=['pc1_score'],rank=['rank1'],old=['old_rank'],increment=['old_rank','rank1'],
                pcs=['pc1_score','pc2_score','pc3_score'],projection=['three_rank'],term=['z_term'],blocks=groups,
                curve=['z_term','z_credit','z_fund']+groups[1:],equal=['equal_rank'],same=['same_rank'])
    for y in ['DS','robust','weak','DDD','QD','QS']:
        for key,cols in models.items():
            record('A',y,g[y],key,cols,g.valid)
            record('A',y,g[y],key,cols,g.use,'common')
            record('A',y,g[y],key,cols,g.valid&g.month.lt('2026-01'),'before2026')
        for axis in ['H','rank1']:
            bucket=x.H if axis=='H' else pd.cut(x.rank1,[-.1,.25,.5,.75,1],labels=False)+1
            for group in sorted(bucket.unique()):
                for sample,mask in [('gross',g.valid),('common',g.use)]:
                    state.append([y,sample,axis,group,*a.mean(g[y].where(mask&bucket.eq(group)))])
        if y not in ['DS','DDD','robust','weak']:continue
        for i,m in enumerate(g.month):
            u=g.valid&(g.index<i-1)
            if not g.valid[i] or u.sum()<36:continue
            for name in ['pc1','rank','old','increment','pcs','term','projection','equal','same','blocks']:
                cols=models[name]
                xx=np.c_[np.ones(u.sum()),x.loc[u,cols]]
                if np.linalg.matrix_rank(xx)<xx.shape[1]:continue
                beta=np.linalg.lstsq(xx,g.loc[u,y],rcond=None)[0]
                pred.append([y,name,m,g.month[u].max(),u.sum(),g.loc[u,y].mean(),np.r_[1.,x.loc[i,cols].to_numpy(float)]@beta,g.loc[i,y]])
    for y,dep in targets.items():
        for model,k in [('mean',0),('CAPM',1),('FF3',3),('FF5',5),('FF5M',6)]:
            record('B',y,dep,model,a.F[:k],g.use)
    pred=pd.DataFrame(pred,columns='target model month through n history prediction actual'.split())
    for y,frame in pred.groupby('target'):
        common=frame.pivot(index='month',columns='model',values='prediction').dropna()
        for key,u in frame.groupby('model'):
            u=u.set_index('month').loc[common.index]
            err=(u.prediction-u.actual)**2
            for ref,r in [('history',u.history),('old',common.old)]:
                ctrl=(r-u.actual)**2
                sc.append([y,key,ref,len(u),u.index.min(),u.index.max(),1-err.mean()/ctrl.mean(),(u.prediction*u.actual>0).mean(),
                           *a.mean((err-ctrl).reindex(g.month))[1:]])
    save(pd.DataFrame(sc,columns='target model ref n start end oos_R2 hit mse_delta lo hi'.split()),'forecast_scores')
    save(pred,'forecasts')
    save(pd.DataFrame(state,columns='target sample signal group n mean lo hi'.split()),'states')
    save(pd.DataFrame(rows,columns='stage target model sample lag n term coef se lo hi t adj_R2 contribution condition'.split()),'regressions')
def execute():
    g=a.load(a.dest/'monthly.csv',a.dest)
    assert (len(g),g.valid.sum(),g.use.sum())==(115,109,103)
    sig,z,b=signals(data(),g)
    W,out=portfolios(g,sig)
    regress(g,sig,z,b,compare(g,sig,W,out))
    inputs.update(a.inputs)
    (dest/'inputs.json').write_text(json.dumps(inputs,indent=2),encoding='utf8')
    files=[root/'src'/k for k in ['macro23.py','macro_source.py','allocation.py','core_study.py','signals.py','fetch.py']]+[dest/'inputs.json',dest/'DESIGN.md']+sorted(dest.glob('*.csv'))
    (dest/'versions.json').write_text(json.dumps({p.relative_to(root).as_posix():digest(p) for p in files},indent=2),encoding='utf8')
if __name__=='__main__':execute()
