"""Recompute transition costs and execution starting one month earlier."""
from v4base import *
from portfolio import P,B,arithmetic
import shutil,v3stress,v3analysis,v3diagnostics
LONG=WORK/'long'
LONG.mkdir(exist_ok=True)
def save(df,name):df.to_csv(LONG/(name+'.csv'),encoding='utf-8-sig',index=False)
def extend():
    for f in ['delisting','right_sales','event_check']:shutil.copyfile(OUT/(f+'.csv'),LONG/(f+'.csv'))
    early=tab('early_held')
    assert early.reconciled.notna().all() and not early.zero.any() and tab('early_events').empty and tab('early_ksd').empty
    assert set(early.month)=={'2017-05'}
    early=pd.concat([early,early[early.spec.eq('strict')].assign(spec='expanded')],ignore_index=True)
    early['d']='20170531'
    early['tr']=early.reconciled
    early['missing']=False
    assert np.allclose(early.end_close/early.start-1,early.tr)
    m=market()
    test=early.merge(m[['id','d','price','volume']],left_on=['id','T'],right_on=['id','d'],validate='m:1')
    assert test.start.eq(test.price).all() and test.volume.gt(0).all()
    early['entry_locked']=False;early['exit_locked']=False;early['cash_n']=0
    cols='month spec T d id name basket w H tr missing entry_locked exit_locked cash_n'.split()+P
    h=pd.concat([early[cols],tab('held')[cols]],ignore_index=True)
    save(h,'held')
    rows=[]
    for spec,g in h.groupby('spec'):
        prev=None
        for mon,x in g.groupby('month'):
            x=x.set_index('id')
            r=dict(spec=spec,month=mon,basis='tr',n=len(x),H=int(x.H.iloc[0]),missing=x.tr.isna().sum(),restarted=prev is None)
            if r['missing']:
                rows.append(r);prev=None;continue
            w=x[P]
            b=(x.w*x.tr).groupby(x.basket).sum()
            q=w.T@x.tr
            ref,err=arithmetic(b,r['H'])
            assert (ref-q).abs().max()<1e-10
            turn=(w if prev is None else w.subtract(prev,fill_value=0)).abs().sum()
            r.update(b.to_dict());r.update(q.to_dict())
            for pol in P:
                r[pol+'_turn']=turn[pol]
                for bp in [10,30]:r[pol+'_'+str(bp)]=q[pol]-turn[pol]*bp/10000
            rows.append(r)
            prev=w.mul(1+x.tr,axis=0).div(1+q,axis=1)
    r=pd.DataFrame(rows)
    cmp=r.merge(tab('returns').query("basis=='tr'"),on=['month','spec'],suffixes=('','_v4'),validate='1:1')
    assert np.allclose(cmp.P3,cmp.P3_v4,equal_nan=True)
    assert np.allclose(cmp.P2,cmp.P2_v4,equal_nan=True)
    save(r,'returns')
    windows=[];stats=[]
    for spec,g in r.groupby('spec'):
        g=g.reset_index(drop=True)
        valid=g.P3.notna()
        for _,v in g[valid].groupby((~valid).cumsum()[valid]):
            windows.append([spec,v.month.min(),v.month.max(),len(v),v.H.sum(),12*(v.P3-v.P2).mean()])
        for bp in [0,10,30]:
            u='' if bp==0 else '_'+str(bp)
            for a,b in [('P3','P2'),('P2','P0'),('P1','P0'),('P3','P0')]:
                y=g[a+u]-g[b+u]
                if bp:y=y.where(~g.restarted|(g.index==0))
                for lag in [3,6,12,24]:stats.append([spec,a,b,bp,lag,g.H[y.notna()].sum(),*v3analysis.hac(y,lag)])
    save(pd.DataFrame(windows,columns='spec first last n H1 scaled12'.split()),'windows')
    save(pd.DataFrame(stats,columns='spec policy reference bp lag H1 n scaled12 lo hi'.split()),'hac')
    for mod in [v3stress,v3analysis,v3diagnostics]:
        mod.OUT=LONG;mod.put=save
    v3stress.simulate()
    v3analysis.inference()
    v3diagnostics.timing()
    v3diagnostics.inventory()
    v3diagnostics.paired_gross()
if __name__=='__main__':extend()
