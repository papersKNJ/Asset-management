"""P002: lagged capital expenditure expansion and subsequent operating weakness."""
import drivers as d
from drivers import pd,np,root,load,inputs,hashlib,json,rs
dest=root/'runs/sequence'
dest.mkdir(exist_ok=True,parents=True)
def save(t,k):t.to_csv(dest/(k+'.csv'),index=False,encoding='utf-8-sig')
def flag(s,ok):return s.astype(float).where(ok)
def history():
    dr=root/'runs/drivers'
    v=load(dr/'panel.csv',dr)
    cols='month id name sector corp_code fs_div end q cutoff available kind hist_kind4 hist_kind8 deep value_group logBM size profit drop leverage liquid wc sales0 sales4 turn0 turn4 sales_loss turn_loss prior_rate capex4 avg4 declining ready4 published4 f4 A B F stock12 peer12 rel trap event'.split()
    p=v[cols].copy()
    # No current spending or current-period capital account is required for inclusion.
    p['early_end']=(pd.to_datetime(p.end)-pd.offsets.MonthEnd(8)).dt.strftime('%Y%m%d').astype(int)
    assert p.early_end.lt(p.cutoff).all() and p.available.lt(p.cutoff).all()
    ex=root/'runs/execution'
    f=load(ex/'tables/rmw_accounts.csv',ex)
    f['rcept_no']=f.rcept_no.astype('Int64').astype('string')
    f=f.merge(d.raw()[['rcept_no','fs_div','capex']],how='left',on=['rcept_no','fs_div'],validate='m:1')
    ext=root/'runs/extension'
    k=load(ext/'tables/kind.csv',ext)
    k=k[k.ym.mod(100).isin([3,6,9,12])].copy()
    k['q']=(k.ym//100*4+k.ym%100//3).astype('int64')
    k=k.sort_values(['date','tm','kind']).drop_duplicates(['id','q','date'],keep='last')
    k=k.merge(f[['id','ym','kind','date','corp_code','fs_div','assets','sales','capex','rcept_no']],on=['id','ym','date','kind'],how='left',validate='1:1')
    k=k.sort_values('date')
    def at(q):
        x=p[['id','early_end']].assign(q=q.astype('int64')).sort_values('early_end')
        a=pd.merge_asof(x,k,by=['id','q'],left_on='early_end',right_on='date',direction='backward')
        a.index=x.index
        a=a.sort_index()
        a=a.where(a.fs_div.eq(p.fs_div)&a.corp_code.eq(p.corp_code))
        assert (a.date.isna()|a.date.le(p.early_end)).all()
        return a
    # At each end point, only interim statements require the previous annual and YTD legs.
    leg={}
    for j in (4,8,12):
        leg[j]=at(p.q-j)
    for j in (4,8):
        leg[j+1]=at(p.q-j-p.q.mod(4))
    for j,r in leg.items():
        tag={4:'4',5:'4fy',8:'8',9:'8fy',12:'12'}[j]
        for c in ['kind','date','rcept_no']:
            p['early_'+c+tag]=r[c].astype('Int64')
    for j in (4,8):
        z=str(j)
        a,b,c=leg[j],leg[j+1],leg[j+4]
        annual=p.q.mod(4).eq(0)
        def trailing(key):
            return a[key].where(annual,a[key]+b[key]-c[key])
        valid=a.capex.ge(0)&(annual|(b.capex.ge(0)&c.capex.ge(0)))
        total=trailing('capex')
        p['spend'+z]=total.where(valid&total.ge(0))
        assets=((a.assets+c.assets)/2).where(a.assets.gt(0)&c.assets.gt(0))
        p['assets'+z]=assets
        p['rate'+z]=p['spend'+z]/assets
        sales=trailing('sales')
        p['early_sales'+z]=sales.where(sales.gt(0))
        p['early_turn'+z]=p['early_sales'+z]/assets
    w=p.early_kind4.eq(p.hist_kind4)&p.early_kind8.eq(p.hist_kind8)&p.q.mod(4).eq(0)
    assert np.allclose(p.loc[w,'rate4'],p.loc[w,'prior_rate'],equal_nan=True)
    return p

def signals(p):
    p=p.copy()
    ok=p.spend4.notna()&p.spend8.notna()
    p['increase']=flag(p.spend4.gt(p.spend8),ok)
    p['rate_up']=flag(p.rate4.gt(p.rate8),p.rate4.notna()&p.rate8.notna())
    p['up20']=flag(p.spend4.ge(1.2*p.spend8),ok&p.spend8.gt(0))
    p['high_up']=flag(p.increase.eq(1)&p.rate4.gt(.03),ok&p.rate4.notna())
    p['invest_change']=(p.spend4-p.spend8)/p.assets4
    p['sales_growth']=p.sales0/p.sales4-1
    p['turn_growth']=p.turn0/p.turn4-1
    p['weak']=flag(p.sales0.lt(p.sales4)&p.turn0.lt(p.turn4),np.isfinite(p[['sales_loss','turn_loss']]).all(axis=1))
    p['clean_start']=flag(p.early_sales4.ge(p.early_sales8)&p.early_turn4.ge(p.early_turn8),p.early_turn4.notna()&p.early_turn8.notna())
    p['expansion_first']=p.increase*p.weak
    p['early_weak']=flag(p.sales0.lt(p.early_sales4)&p.turn0.lt(p.early_turn4),p.early_turn4.notna()&p.turn0.notna())
    p['rule_valid']=p.expansion_first.notna()
    p['model_valid']=p.rule_valid&np.isfinite(p[d.base]).all(axis=1)
    p['cell']=np.where(p.rule_valid,2*p.increase+p.weak,np.nan)
    assert p.F.eq(0).all() and np.allclose(p.event,p.A*p.B,equal_nan=True)
    assert np.allclose(p.trap[p.event.notna()],p.event.dropna())
    return p

def bounds(p):
    old=root/'runs/continuation'
    u=load(old/'tables/panel.csv').query("spec=='strict' and month<='2025-12'").copy()
    x=load(old/'tables/security.csv')
    ex=load(old/'tables/outcome_exchanges.csv').query("spec=='strict'")
    z=x.pivot(index='month',columns='id',values='tr')
    assert list(z.index)==list(pd.period_range(z.index.min(),z.index.max(),freq='M').astype(str))
    forward=(1+z).rolling(12,min_periods=12).apply(np.prod,raw=True).shift(-11)-1
    ix=['month','id']
    u['own']=forward.stack().reindex(pd.MultiIndex.from_frame(u[ix])).to_numpy()
    u=u.merge(ex[ix+['stock12','reason']],on=ix,how='left',validate='1:1')
    u['own']=u.own.where(u.reason.isna(),u.stock12)
    assert (u.cap>0).all() and u.own.min()>=-1
    u['unknown']=u.cap.where(u.own.isna(),0)
    u['minimum']=u.cap*u.own.fillna(-1.)
    g=u.groupby(['month','sector'])
    den=g.cap.transform('sum')-u.cap
    u['unknown_weight']=(g.unknown.transform('sum')-u.unknown)/den
    u['peer_floor']=(g.minimum.transform('sum')-u.minimum)/den
    p=p.merge(u[ix+['own','unknown_weight','peer_floor']],on=ix,validate='1:1')
    assert np.allclose(p.stock12,p.own,equal_nan=True)
    exact=p.stock12.notna()&p.unknown_weight.eq(0)
    assert exact.equals(p.peer12.notna())
    assert np.allclose(p.peer12[exact],p.peer_floor[exact])
    below=p.stock12.lt(p.peer_floor-1e-10)
    p['extra_B']=below&p.B.isna()
    p['extra_trap']=p.extra_B&p.A.eq(1)
    p['bounded']=p.trap.mask(p.extra_trap,1.)
    assert p.loc[p.extra_trap,'trap'].isna().all()
    return p
def describe(p):
    g=p[p.deep.eq(1)&p.rule_valid].copy()
    g['year']=g.month.str[:4]
    cells=[];cross=[];bounds_rows=[];influence=[];pairs=[];rule=[]
    for year,v in [('all',g),*g.groupby('year')]:
        for c,x in v.groupby('cell'):
            a=x[x.event.notna()]
            cells.append([year,c,len(x),x.id.nunique(),x.A.count(),x.A.mean(),x.B.count(),x.B.mean(),len(a),a.id.nunique(),
                a.month.nunique(),a.event.sum(),a.event.mean(),a.A.mean(),a.B.mean(),a.stock12.median(),a.rel.median(),x.trap.count(),x.extra_trap.sum(),x.bounded.count()])
    for title,v in [('all',g),('known_A_TR',g[g.A.notna()&g.stock12.notna()]),('declining',g[g.declining])]:
        for c,x in v.groupby('cell'):
            bounds_rows.append([title,c,len(x),x.event.count(),x.event.sum(),x.trap.eq(0).sum(),x.extra_trap.sum(),x.bounded.isna().sum(),x.bounded.eq(1).mean(),1-x.bounded.eq(0).mean()])
    u=g[g.event.notna()].copy()
    for name,s in [('all',u),('first_report',u.drop_duplicates(['id','kind'])),('declining',u[u.declining]),('fresh',u[u.clean_start.eq(1)])]:
        for k in ['increase','rate_up','up20','high_up']:
            a=s[s[k].notna()]
            hit=a[k].eq(1)&a.weak.eq(1)
            tp=a.loc[hit,'event'].sum()
            rule.append([name,k,len(a),len(a[hit]),a.event.sum(),tp,a.loc[hit,'event'].mean(),a.loc[~hit,'event'].mean(),tp/a.event.sum() if a.event.sum() else np.nan])
            for weak,x in a.groupby('weak'):
                r=x[x[k].eq(1)];l=x[x[k].eq(0)]
                cross.append([name,k,weak,len(r),r.id.nunique(),r.event.sum(),r.event.mean(),len(l),l.id.nunique(),l.event.sum(),l.event.mean(),r.event.mean()-l.event.mean()])
    weak=u[u.weak.eq(1)]
    for c in ['year','sector','id']:
        for key in weak[c].unique():
            v=weak[weak[c].ne(key)]
            r=v[v.increase.eq(1)];l=v[v.increase.eq(0)]
            influence.append([c,key,len(r),r.event.sum(),len(l),l.event.sum(),r.event.mean()-l.event.mean()])
    for label,q in [('weak',g[g.weak.eq(1)]),('weak_declining',g[g.weak.eq(1)&g.declining]),('weak_fresh',g[g.weak.eq(1)&g.clean_start.eq(1)])]:
        for mode,keys in [('month',['month']),('sector',['month','sector'])]:
            # Compare every opposing pair before revealing future outcomes.
            w=q[q.increase.eq(1)].merge(q[q.increase.eq(0)],on=keys,suffixes=('_up','_flat'))
            if label=='weak' and mode=='sector':save(w,'matched_pairs')
            for y in ['event','A','B','stock12','bounded']:
                r=w.dropna(subset=[y+'_up',y+'_flat'])
                m=r.groupby(keys)[[y+'_up',y+'_flat']].mean().groupby(level=0).mean()
                pairs.append([label,mode,y,len(w),len(r),len(r.drop_duplicates(['id_up','id_flat'])),*m.mean().tolist(),*rs.block(m.iloc[:,0]-m.iloc[:,1])])
    for x,c,k in [(cells,'year cell n firms known_A all_A known_B all_B known known_firms known_months traps rate A B median_stock median_relative resolved extra bounded','cells'),
            (bounds_rows,'scope cell n both events non_events extra unknown lower upper','bounds'),
            (cross,'scope rule weak up_n up_firms up_events up_rate flat_n flat_firms flat_events flat_rate gap','contrasts'),
            (rule,'scope rule n signals traps hits precision rest recall','rules'),
            (influence,'field omitted up_n up_traps flat_n flat_traps gap','influence'),
            (pairs,'scope match outcome potential observed distinct_pairs up flat months diff lo hi draws','matched')]:
        save(pd.DataFrame(x,columns=c.split()),k)
    save(g[g.expansion_first.eq(1)],'flagged')
    save(u,'complete')

def cluster(p):
    a=p[p.deep.eq(1)&p.rule_valid&p.event.notna()&p.weak.eq(1)].copy()
    rows=[]
    for scope,u in [('all',a),('first_report',a.drop_duplicates(['id','kind'])),('declining',a[a.declining]),('fresh',a[a.clean_start.eq(1)])]:
        for c in ['increase','rate_up','high_up','up20']:
            x=u.dropna(subset=[c])
            m=x.assign(nup=x[c],nflat=1-x[c],up=x[c]*x.event,flat=(1-x[c])*x.event).groupby('id')[['nup','nflat','up','flat']].sum()
            pick=np.random.default_rng(47013).integers(len(m),size=(5000,len(m)))
            r=m.to_numpy()[pick].sum(axis=1)
            r=r[(r[:,0]>0)&(r[:,1]>0)]
            diff=r[:,2]/r[:,0]-r[:,3]/r[:,1]
            rows.append([scope,c,len(x),len(m),int((m.up>0).sum()),int((m.flat>0).sum()),m.up.sum()/m.nup.sum()-m.flat.sum()/m.nflat.sum(),*np.quantile(diff,[.025,.975]),len(r)])
    save(pd.DataFrame(rows,columns='scope rule n firms up_event_firms flat_event_firms gap lo hi draws'.split()),'clusters')
features={'base':d.base,'weakness':d.base+['sales_loss','turn_loss','weak'],
          'additive':d.base+['sales_loss','turn_loss','weak','increase'],
          'sequence':d.base+['sales_loss','turn_loss','weak','increase','expansion_first']}
def forecast(p):
    trainlog=[];out=[]
    g=p[p.model_valid].copy()
    g['bucket']=g.id.map(lambda s:int(hashlib.sha256(s.encode()).hexdigest()[:8],16)%5)
    for y in ['event','A','B']:
        for month,q in g[g.deep.eq(1)].groupby('month'):
            cut=q.cutoff.iloc[0]
            old=g[g.ready4.lt(cut)&g[y].notna()]
            if not d.fit_ok(old,y):continue
            for fold in ([-1]+sorted(q.bucket.unique()) if y=='event' else [-1]):
                a=old[old.bucket.ne(fold)]
                test=q if fold==-1 else q[q.bucket.eq(fold)]
                if not d.fit_ok(a,y):continue
                assert test.cutoff.nunique()==1 and a.month.max()<month and a.ready4.max()<cut
                if fold!=-1:assert not set(a.id)&set(test.id)
                trainlog.append([y,month,cut,fold,len(a),a.month.nunique(),a[y].sum(),a.month.max(),a.ready4.max()])
                r=test[['month','id','kind','cutoff','sector','name','increase','weak','expansion_first','declining','clean_start','bounded','event','A','B']].copy()
                r['outcome']=y;r['fold']=fold;r['actual']=test[y];r['frequency']=a[y].mean()
                for k,cols in features.items():r[k]=rs.fit(a,test,y,cols)
                out.append(r)
    z=pd.concat(out,ignore_index=True)
    save(z,'predictions')
    save(pd.DataFrame(trainlog,columns='outcome month cutoff fold n months events through latest'.split()),'training')
    return z
def assess(z):
    rows=[];extremes=[];rules=[]
    for (y,held),u in z.groupby(['outcome',z.fold.ge(0)]):
        for group,v in [('all',u),('weak',u[u.weak.eq(1)]),('signal',u[u.expansion_first.eq(1)]),('declining',u[u.declining])]:
            a=v.dropna(subset=['actual'])
            if not len(a):continue
            scores=['frequency',*features]
            loss=a[scores].sub(a.actual,axis=0).pow(2).groupby(a.month).mean()
            for c in scores:
                rows.append([y,held,group,c,len(v),len(a),a.id.nunique(),a.month.min(),a.month.max(),a.actual.sum(),a.actual.mean(),a[c].mean(),loss[c].mean(),*rs.block(loss[c]-loss.additive),*rs.block(loss[c]-loss.base)[1:4]])
            if y!='event':continue
            h=a.expansion_first.eq(1)
            rules.append([held,group,len(a),h.sum(),a.actual.sum(),a.loc[h,'actual'].sum(),a.loc[h,'actual'].mean(),a.loc[~h,'actual'].mean(),a.loc[h,'actual'].sum()/a.actual.sum() if a.actual.sum() else np.nan])
            for target in ['base','additive']:
                delta0=v.sequence.pow(2)-v[target].pow(2)
                delta1=(1-v.sequence).pow(2)-(1-v[target]).pow(2)
                known=(v.sequence-v.bounded).pow(2)-(v[target]-v.bounded).pow(2)
                low=known.fillna(np.minimum(delta0,delta1))
                high=known.fillna(np.maximum(delta0,delta1))
                extremes.append([held,group,target,len(v),v.bounded.count(),v.month.nunique(),low.groupby(v.month).mean().mean(),high.groupby(v.month).mean().mean()])
    save(pd.DataFrame(rows,columns='target held scope model predicted observed firms start end events rate prediction brier months delta lo hi draws vs_base lo_base hi_base'.split()),'scores')
    save(pd.DataFrame(rules,columns='held scope n signals traps hits precision rest recall'.split()),'forward_rule')
    save(pd.DataFrame(extremes,columns='held scope comparator n bounded months lower upper'.split()),'loss_bounds')
def bridge(p):
    prev=root/'runs/drivers'
    v=load(prev/'panel.csv',prev)
    # Replay the exact earlier, contemporaneous high-spend subgroup.
    m=v[v.deep.eq(1)&v.included&v.declining&v.event.notna()&v.sales_loss.gt(0)&v.turn_loss.gt(0)&v.capex_rate.gt(.03)]
    b=m[['month','id','capex_rate']].merge(p,on=['month','id'],validate='1:1')
    assert len(b)==17 and b.event.sum()==8 and b.weak.eq(1).all()
    save(b,'previous17')
    # Test how conditioning on usable investment history changes the previous broad sample.
    w=p[p.deep.eq(1)&p.declining&p.weak.notna()&p.event.notna()].copy()
    w['year']=w.month.str[:4]
    w['history_status']=np.select([w.rule_valid,w.spend4.isna()&w.spend8.isna(),w.spend8.isna()],
                                 ['available','both_missing','earlier_missing'],default='later_missing')
    save(w,'history_selection')
    out=[]
    for label,r in [('all',w),('from_first_signal',w[w.month.ge('2019-05')]),*w.groupby('year')]:
        for (valid,weak),s in r.groupby(['rule_valid','weak']):
            out.append([label,valid,weak,len(s),s.id.nunique(),s.event.sum(),s.event.mean()])
    save(pd.DataFrame(out,columns='period history weak n firms events rate'.split()),'history_coverage')
    rows=[]
    for label,x in [('all',p),('fresh',p[p.clean_start.eq(1)]),('declining',p[p.declining])]:
        u=x[x.deep.eq(1)&x.rule_valid&x.weak.eq(1)]
        for scope,v in [('all',u),('known_A_TR',u[u.A.notna()&u.stock12.notna()])]:
            r=v[v.increase.eq(1)];l=v[v.increase.eq(0)]
            lower=r.bounded.eq(1).mean()+l.bounded.eq(0).mean()-1
            upper=1-r.bounded.eq(0).mean()-l.bounded.eq(1).mean()
            rows.append([label,scope,len(r),len(l),r.bounded.eq(1).sum(),l.bounded.eq(1).sum(),r.bounded.isna().sum(),l.bounded.isna().sum(),lower,upper])
    save(pd.DataFrame(rows,columns='sample scope n_up n_flat confirmed_up confirmed_flat unknown_up unknown_flat min_gap max_gap'.split()),'gap_bounds')
def execute():
    p=bounds(signals(history()))
    save(p,'panel')
    describe(p)
    cluster(p)
    bridge(p)
    assess(forecast(p))
    (dest/'inputs.json').write_text(json.dumps(inputs,indent=2),encoding='utf8')
    files=[root/'src'/f for f in ['investment_sequence.py','drivers.py','rebound_study.py','trap_identification.py','core_study.py']]+[dest/'inputs.json',dest/'DESIGN.md']+sorted(dest.glob('*.csv'))
    (dest/'versions.json').write_text(json.dumps({f.relative_to(root).as_posix():hashlib.sha256(f.read_bytes()).hexdigest() for f in files},indent=2),encoding='utf8')
if __name__=='__main__':execute()
