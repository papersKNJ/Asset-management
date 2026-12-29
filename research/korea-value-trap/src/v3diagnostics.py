"""Descriptive timing, missing-label bounds and execution attribution."""
from v3analysis import *
def timing():
    r=read(OUT/'returns.csv').query("basis=='tr'")
    rows=[]
    for spec,g in r.groupby('spec'):
        g=g.sort_values('month')
        q=g.DR-g.DW
        qs=g.SR-g.SW
        h=g.H
        p=h[q.notna()].mean()
        history=h.expanding().mean().shift(1)
        m=g.P0+.125*q*p
        m_live=g.P0+.125*q*history
        assert abs((g.P3-m).mean()-.125*p*(1-p)*(q[h==1].mean()-q[h==0].mean()))<1e-10
        for label,y in [('QD',q),('QS',qs),('QD-QS',q-qs),('P3-M',g.P3-m),('P3-prior',g.P3-m_live),('P3-P2',g.P3-g.P2)]:
            pair=y.notna()
            h1=pair&(h==1)
            h0=pair&(h==0)
            # Calendar-lag HAC for a difference in regime means. Preserve missing dates.
            diff=y[h1].mean()-y[h0].mean()
            score=((y-y[h1].mean()).where(h1,0)/h1.sum()-(y-y[h0].mean()).where(h0,0)/h0.sum()).to_numpy()
            for lag in (3,6,12,24):
                se=np.sqrt(max(0,score@score+sum(2*(1-j/(lag+1))*(score[:-j]@score[j:]) for j in range(1,lag+1)))*pair.sum()/(pair.sum()-2))
                rows.append([spec,label,lag,h0.sum(),h1.sum(),y[h0].mean(),y[h1].mean(),diff,diff-1.96*se,diff+1.96*se,*hac(y,lag)])
    put(pd.DataFrame(rows,columns='spec contrast lag n0 n1 mean0 mean1 diff lo hi n scaled12 annual_lo annual_hi'.split()),'timing')
def bounds():
    rows=[]
    rng=np.random.default_rng(20261229)
    for level,signs in [('value_group',{'D':1,'S':-1}),('basket',{'DW':1,'DR':-1,'SW':-1,'SR':1})]:
        data=read(OUT/('outcome_'+level+'.csv'))
        for spec,g in data.groupby('spec'):
            assert not g.duplicated(['month',level]).any()
            panel=g.set_index(['month',level])
            def contrast(a,b):
                return sum(s*panel[a if s==1 else b].unstack()[k] for k,s in signs.items())
            x=contrast('rate','rate')
            low=contrast('lower','upper')
            high=contrast('upper','lower')
            H=g.groupby('month').H.first().reindex(x.index)
            assert list(x.index)==list(map(str,pd.period_range('2017-06','2025-12',freq='M'))) and low.notna().all() and high.notna().all()
            for mode in (['all'] if level=='value_group' else ['all','H1-H0']):
                def delta(v,h):
                    if mode=='all':return np.nanmean(v,axis=-1)
                    return np.nanmean(np.where(h==1,v,np.nan),axis=-1)-np.nanmean(np.where(h==0,v,np.nan),axis=-1)
                # Resample full formation months together. Omit draws lacking either regime.
                point=delta(x.to_numpy(),H.to_numpy())
                lo=low.mean() if mode=='all' else low[H==1].mean()-high[H==0].mean()
                hi=high.mean() if mode=='all' else high[H==1].mean()-low[H==0].mean()
                for length in [12,24]:
                    idx=(rng.integers(0,len(x)-length+1,size=(3000,int(np.ceil(len(x)/length)),1))+np.arange(length)).reshape(3000,-1)[:,:len(x)]
                    v=x.to_numpy()[idx];h=H.to_numpy()[idx]
                    if mode!='all':
                        valid=((h==1)&np.isfinite(v)).any(1)&((h==0)&np.isfinite(v)).any(1)
                        h=h[valid];v=v[valid]
                    samples=delta(v,h)
                    rows.append([spec,level,mode,length,len(samples),x.count(),point,*np.nanquantile(samples,[.025,.975]),lo,hi])
    put(pd.DataFrame(rows,columns='spec groups mode block draws paired_months observed boot_lo boot_hi missing_lo missing_hi'.split()),'bounds')
def inventory():
    p=read(OUT/'positions10.csv')
    p['off_target']=p.end_w.where(p.target_w.eq(0),0)
    p['distance']=(p.end_w-p.target_w).abs()
    v=read(OUT/'execution.csv').query('bp==10')
    z=v.merge(p.groupby(['spec','month','policy'])[['off_target','distance']].sum().reset_index(),how='left',validate='1:1')
    z['cash_w']=z.cash/z.nav
    z['cancel_w']=z.cancelled/z.start
    z['turn']=z.volume/z.start
    z['tracking']=.5*(z.distance+(z.cash+z.receivable)/z.nav)
    put(z,'inventory')
    put(z.groupby(['spec','policy']).agg(n=('month','size'),residual_months=('off_target',lambda v:v.gt(0).sum()),avg_residual=('off_target','mean'),avg_tracking=('tracking','mean'),avg_cash=('cash_w','mean'),max_name=('concentration','max'),avg_cancel=('cancel_w','mean'),turnover=('turn','mean')).reset_index(),'execution_summary')
def paired_gross():
    # Form the difference in security weights BEFORE reading returns.
    a=read(OUT/'held.csv')
    a['dw']=a.P3-a.P2
    a['blocking']=a.dw.ne(0)&a.tr.isna()
    a['contribution']=a.dw*a.tr.where(a.dw.ne(0),0)
    y=a.groupby(['spec','month','H']).agg(missing=('missing','sum'),blocking=('blocking','sum'),spread=('contribution','sum'),net_weight=('dw','sum')).reset_index()
    assert y.net_weight.abs().max()<1e-10
    y['spread']=y.spread.where(y.blocking.eq(0))
    r=read(OUT/'returns.csv').query("basis=='tr'")
    y=y.merge(r[['spec','month','P2','P3']],on=['spec','month'],validate='1:1')
    assert (y.spread-y.P3+y.P2).abs().max()<1e-10
    y['extra']=y.missing.gt(0)&y.blocking.eq(0)
    put(y,'paired_gross')
    windows=[];stats=[]
    for spec,t in y.groupby('spec'):
        for _,u in t[t.spread.notna()].groupby(t.spread.isna().cumsum()):
            windows.append([spec,u.month.min(),u.month.max(),len(u),u.H.sum(),u.extra.sum(),u.spread.mean()*12])
        stats.append([spec,t.extra.sum(),t.H[t.spread.notna()].sum(),*hac(t.spread)])
    put(pd.DataFrame(windows,columns='spec first last n H1 extra scaled12'.split()),'paired_windows')
    put(pd.DataFrame(stats,columns='spec extra H1 n scaled12 lo hi'.split()),'paired_hac')
if __name__=='__main__':
    paired_gross()
    timing()
    bounds()
    inventory()
