"""R009 v2 supplemental tables. Source CSVs are read-only."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd


def compare(x, col, label):
    a=x.dropna(subset=[col])
    h=a.loss_pt>a.v
    k=a[col]>a.v
    return dict(sample=label,price=col,total=len(x),n=len(a),missing=len(x)-len(a),
                close_hits=h.sum(),ref_hits=k.sum(),removed=(h&~k).sum(),added=(~h&k).sum(),
                close_excess=(a.loss_pt-a.v).clip(lower=0).sum(),
                ref_excess=(a[col]-a.v).clip(lower=0).sum())


def paired(p, label, equal=False):
    if p.empty:
        return dict(sample=label,n=0)
    weights=1/p.groupby('expiry').expiry.transform('size') if equal else np.ones(len(p))
    def med(x):
        if not equal:
            return x.median()
        j=np.argsort(x.to_numpy())
        w=np.asarray(weights)[j]
        z=w.cumsum()/w.sum()
        i=np.searchsorted(z,.5-1e-12)
        return (x.iloc[j[i]]+x.iloc[j[i+1]])/2 if abs(z[i]-.5)<1e-12 else x.iloc[j[i]]
    avg=lambda x:np.average(x,weights=weights)
    r=dict(sample=label,n=len(p),controls=p.control_date.nunique(),cycles=p.expiry.nunique(),
           donor_cycles=p.control_expiry.nunique(),max_use=p.control_date.value_counts().max(),
           level=med(p.A_level),size=med(p.A_size),alt_size=med(p.deep_abs_alt_m-p.control_abs_alt_m),
           spot_bp=med(p.deep_abs_m_spot_bp-p.control_abs_m_spot_bp),
           positive=med(p.deep_positive_m-p.control_positive_m),risk=med(p.B_fixed_h),
           own_rate=avg(p.flip_own_010),control_rate=avg(p.flip_control_010))
    for name in ['hit_magnitude','hit_sign','hit_hedge','hit_context','hit_diff','alt_diff','excess_diff']:
        r[name]=avg(p[name])
    for name in ['spot','sigma','dte','abs_m','proxy','min_volume']:
        x,y=p['deep_'+name].astype(float),p['control_'+name].astype(float)
        r[name+'_deep']=avg(x)
        r[name+'_control']=avg(y)
        r[name+'_mae']=avg(abs(x-y))
    return r


def matching(d,b,src,out):
    rows,stress,omit,drop,baseline=[],[],[],[],[]
    for m,a in d.groupby('money'):
        baseline.append(dict(money=m,n=len(a),cycles=a.expiry.nunique(),spot=a.spot.mean(),
                             sigma=a.sigma.mean(),dte=a.dte.mean(),proxy=a.proxy.mean(),
                             volume_median=a.min_volume.median(),m90=a.abs_m.quantile(.9)))
    for name in ['main','liquidity','atm']:
        p=pd.read_csv(src/f'pairs_{name}.csv',parse_dates=['deep_date','control_date'])
        p['settles']=p.deep_date.map(d.roll)
        assert (p.settles==p.control_date.map(d.roll)).all()
        assert p.deep_date.is_unique
        drop.extend((name,t) for t in d[d.deep].index.difference(p.deep_date))
        keep=(p.deep_date.dt.year!=2026)&(p.control_date.dt.year!=2026)
        both=p.deep_date.map(b.spot/b.k2-1)>.05
        for tag,x in {'all':p,'no2026':p[keep],'both5':p[both],'expiry':p[p.settles],
                      'regular':p[~p.settles],'equal_cycle':p}.items():
            rows.append(paired(x,name+'_'+tag,tag=='equal_cycle'))
        for e in sorted(set(p.expiry)|set(p.control_expiry)):
            omit.append(paired(p[(p.expiry!=e)&(p.control_expiry!=e)],name+'_'+e))
        for tag,x in {'all':p,'regular':p[~p.settles],'expiry':p[p.settles]}.items():
            for cm in (False,True):
                z=x[(x.v_own>=x.deep_ref_loss)&(x.v_control>=x.deep_ref_loss)] if cm else x
                for size in [1,5,10,20,50]:
                    h=z[f'flip_own_{size:03}'].astype(bool)
                    k=z[f'flip_control_{size:03}'].astype(bool)
                    stress.append([name,tag,cm,size/100,len(z),h.sum(),k.sum(),(h&~k).sum(),(~h&k).sum(),(h&k).sum()])
        if name=='main':
            p.groupby('control_date').agg(reuse=('deep_date','size'),switch=('control_switch','first'),
                                           expiry=('control_expiry','first')).to_csv(out/'donors.csv')
    for name,data in [('matched',rows),('omit_cycle',omit),('baseline',baseline)]:
        pd.DataFrame(data).to_csv(out/(name+'.csv'),index=False)
    pd.DataFrame(drop,columns=['sample','date']).to_csv(out/'unmatched.csv',index=False)
    pd.DataFrame(stress,columns='match group common shock n deep control deep_only control_only both'.split()).to_csv(out/'stress.csv',index=False)


def reversals(d,b,out):
    a=d[(~d.roll)&(d.g_u>0)].copy()
    calendar=b.index.to_series()
    for n in [1,2,5]:
        after=calendar.shift(-1-n).reindex(a.index)
        a[f'why{n}']=np.select([after.isna(),after>=a.expiry,a[f'gap_after_{n}_bp'].isna()],
                                ['end','expiry','missing'],default='ok')
        a[f'r{n}']=a[f'reversal_after_{n}_bp']*b.nav/b.n/1e4
    rows,links=[],[]
    for name,sub in [('deep',a[a.deep]),('all',a)]:
        controls={}
        for e,g in sub.groupby('expiry'):
            score=g[['dte','abs_g']].rank(pct=True)
            for t in g[g.hit & g.deep].index:
                dist=(score-score.loc[t]).abs().sum(axis=1)[~g.hit].sort_index()
                if len(dist):
                    controls[t]=dist.idxmin()
        for t in a[a.deep&a.hit].index:
            links.append([name,t,controls.get(t,pd.NaT)])
        for n in [1,2,5]:
            k=f'r{n}'
            if name=='deep':
                for hit,g in sub.groupby('hit'):
                    why=g[f'why{n}']
                    rows.append(dict(sample='hit' if hit else 'nonhit',lag=n,total=len(g),n=g[k].count(),
                        expiry=(why=='expiry').sum(),missing=(why=='missing').sum(),end=(why=='end').sum(),
                        median=g[k].median(),positive=(g[k]>0).sum()))
            diff=pd.DataFrame([(t,c,a.at[t,k],a.at[c,k]) for t,c in controls.items()],
                              columns=['date','control','case','donor']).dropna()
            rows.append(dict(sample=name+'_matched',lag=n,total=len(controls),n=len(diff),
                             median=diff.case.median(),control_median=diff.donor.median(),
                             paired_median=(diff.case-diff.donor).median(),unique=diff.control.nunique()))
    a[a.deep].to_csv(out/'reversal_cases.csv')
    pd.DataFrame(links,columns=['pool','date','control']).to_csv(out/'reversal_matches.csv',index=False)
    pd.DataFrame(rows).to_csv(out/'reversal.csv',index=False)


def run(src,out):
    out.mkdir(exist_ok=False)
    d=pd.read_csv(src/'mechanism.csv',parse_dates=['date','expiry','next_date'],index_col='date')
    b=pd.read_csv(src.parents[1]/'R004/daily.csv',parse_dates=['date'],index_col='date')
    d['alt_loss']=d.loss_pt-d.alt_m
    par=pd.read_csv(src/'parity.csv',parse_dates=['date'],index_col='date')
    d=d.join(par[['black_loss','parity_loss','mad_t','mad_u']])
    x=d[d.deep]
    calls=[]
    for label,a in [('deep',x),('deep_expiry',x[x.roll]),('deep_regular',x[~x.roll]),
                    ('ITM',d[d.money=='ITM']),('ATM',d[d.money=='ATM']),('all',d),
                    ('deep_common',x.dropna(subset=['black_loss','parity_loss']))]:
        for col in ['ref_loss','alt_loss','black_loss','parity_loss']:
            if label=='all' and col in ('black_loss','parity_loss'):
                continue
            calls.append(compare(a,col,label))
    pd.DataFrame(calls).to_csv(out/'repricing.csv',index=False)
    x.to_csv(out/'crosscheck_deep.csv')
    x.groupby(['roll','group']).size().to_csv(out/'timing.csv')
    matching(d,b,src,out)
    reversals(d,b,out)
    spread=[]
    for hit,g in x.groupby('hit'):
        for when,col in [('t','spread_t_pt'),('u','spread_t1_pt')]:
            for eps in [1e-8,.01,.05]:
                z=g[col].dropna()
                spread.append([hit,when,eps,len(z),int((z>eps+1e-12).sum()),z.median(),z.max()])
    pd.DataFrame(spread,columns='hit time tolerance n violations median max'.split()).to_csv(out/'spreads.csv',index=False)
    h=pd.read_csv(src/'bounds.csv',parse_dates=['date'])
    h['removed']=h.date.map(d.both_removed)
    h['fragile']=h.date.map(d.fragile_010)
    h['start_width']=h.upper_t-h.lower_t
    h['missing']=(h.status_t=='missing')|(h.status_u=='missing')
    h['conflict']=(h.status_t=='infeasible')|(h.status_u=='infeasible')
    h['both_issues']=h.missing & h.conflict
    for k in ['always_hit','never_hit','mixed','unknown']:
        h[k]=h.result.eq(k)
    def summary(z):
        r={k:z[k].sum() for k in ['always_hit','never_hit','mixed','unknown','missing','conflict','both_issues']}
        r.update(n=len(z),valid=len(z)-r['unknown'],starts=z.lower_t.count())
        for c in ['min_start_adjustment','min_loss_adjustment','start_width','loss_width']:
            r[c]=z[c].median()
        return r
    rows=[]
    for (money,tol),z in h.groupby(['money','tol']):
        for name,y in [('all',z),('hit',z[z.hit]),('nonhit',z[~z.hit]),('removed',z[z.removed]),
                       ('fragile',z[z.fragile]),('other',z[~z.fragile])]:
            rows.append(dict(money=money,tol=tol,group=name,**summary(y)))
    pd.DataFrame(rows).to_csv(out/'bounds_summary.csv',index=False)
    h.groupby(['money','tol','status_t','status_u','result']).size().to_csv(out/'availability.csv')
    h[h.money=='deepITM'].to_csv(out/'bounds_deep.csv',index=False)


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
