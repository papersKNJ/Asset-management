"""P002 primary question. No modeled marks, order simulations, or price-only returns."""
from pathlib import Path
import sys,hashlib,json
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'.deps'))
import pandas as pd,numpy as np
from scipy.optimize import linear_sum_assignment
old=root/'runs/continuation'
dest=root/'runs/core'
dest.mkdir(exist_ok=True,parents=True)
inputs={}
def load(p,version=old):
    key=p.relative_to(root).as_posix()
    sha=hashlib.sha256(p.read_bytes()).hexdigest()
    assert sha==json.loads((version/'versions.json').read_text('utf8'))[key],key
    inputs[key]=sha
    return pd.read_csv(p,dtype={'id':str},low_memory=False)
def save(df,key):
    df.to_csv(dest/(key+'.csv'),encoding='utf-8-sig',index=False)
def hac(y,L=12):
    y=np.array(y,float)
    n=np.isfinite(y).sum()
    mu=np.nanmean(y)
    z=np.nan_to_num(y-mu)
    v=z@z+sum(2*(1-j/(L+1))*(z[:-j]@z[j:]) for j in range(1,L+1))
    se=np.sqrt(max(v,0)/n/(n-1))
    return [n,mu,mu-1.96*se,mu+1.96*se]
def policy():
    x=load(old/'long/returns.csv').query("spec=='strict' and basis=='tr'").sort_values('month').reset_index(drop=True)
    s=load(root/'data/processed/signal.csv',root/'runs')
    x=x.merge(s[['month','H','credit_H','score','observed','train_end']],on=['month','H'],validate='1:1')
    assert list(x.month)==list(pd.period_range('2017-05','2026-11',freq='M').astype(str))
    assert (x.observed<x.month).all() and (x.train_end<x.observed).all()
    h=load(old/'long/held.csv').query("spec=='strict'")
    valid=x.P0.notna()
    use=valid&(~x.restarted|x.index.to_series().eq(0))
    assert use.sum()==103 and valid.sum()==109
    H=x.H.to_numpy()
    assert np.array_equal(np.flatnonzero(H),np.arange(36,47))
    x['QD']=x.DR-x.DW
    x['QS']=x.SR-x.SW
    x['D_S']=(x.DR+x.DW-x.SR-x.SW)/2
    assert np.allclose((x.P3-x.P2)[valid],(-.125*(1-x.H)*x.QD)[valid])
    assert np.allclose((x.P1-x.P0)[valid],(-.25*x.H*x.D_S)[valid])
    assert np.allclose((x.P5-x.P0)[valid],(.125*x.H*(x.QD-x.QS))[valid])
    assert np.allclose((x.P5-x.P0)[valid],(x.P3-x.P4)[valid])
    # Each column is a strategy's tilt intensity. M uses the same evaluation months as the primary net test.
    const=H[use].mean()
    prior=x.H.expanding().mean().shift().fillna(0)
    starts=np.arange(len(x)-10)
    masks=(np.arange(len(x))[:,None]-starts[None,:])
    masks=((masks>=0)&(masks<11)).astype(float)
    Z=np.column_stack([np.zeros(len(x)),np.ones(len(x)),H,np.full(len(x),const),prior,x.credit_H,masks])
    labels=['P0','P2','P3','M','prior','credit']
    gross=np.full(Z.shape,np.nan);turn=gross.copy()
    prev=None
    for j,mon in enumerate(x.month):
        a=h[h.month.eq(mon)].set_index('id')
        assert a.index.is_unique and a.tr.isna().sum()==x.missing[j]
        if not valid[j]:prev=None;continue
        weights=pd.DataFrame(a.P0.to_numpy()[:,None]+(a.P2-a.P0).to_numpy()[:,None]*Z[j],index=a.index)
        assert np.allclose(weights.sum(),1) and (weights>=0).all().all()
        gross[j]=a.tr.to_numpy()@weights.to_numpy()
        assert use[j]==(prev is not None or j==0)
        turn[j]=(weights if prev is None else weights.subtract(prev,fill_value=0)).abs().sum()
        prev=weights.mul(1+a.tr,axis=0).div(1+gross[j],axis=1)
    for i,k in enumerate(labels[:3]):
        assert np.allclose(gross[:,i],x[k],equal_nan=True)
        assert np.allclose(turn[:,i],x[k+'_turn'],equal_nan=True)
    x['use']=use
    x['prior_intensity']=prior
    x['M_intensity']=const
    rows=[];windows=[];pieces=[]
    for bp in [0,10,30]:
        net=gross-turn*(bp/10000)
        d=pd.DataFrame(net[:,:6],columns=labels)
        for k in ['P1','P4','P5']:d[k]=x[k]-bp/10000*x[k+'_turn']
        d=d.where(use,axis=0)
        for a,b in [('P3','P2'),('P3','M'),('M','P2'),('P3','prior'),('P3','P0'),('P2','P0'),('P1','P0'),('P3','P1'),('P3','P4'),('P5','P0'),('credit','P2'),('P3','credit')]:
            y=d[a]-d[b]
            for lag in [3,6,12,24]:
                n,mu,lo,hi=hac(y,lag)
                rows.append([bp,lag,a,b,n,12*mu,12*lo,12*hi])
        if bp!=10:continue
        assert np.allclose((d.P3-d.P2)[use],(x.P3_10-x.P2_10)[use])
        x['net32']=d.P3-d.P2
        x['timing']=d.P3-d.M
        x['amount']=d.M-d.P2
        x['off_effect']=(-.125*(1-x.H)*x.QD).where(use)
        x['cost_effect']=(-.001*(x.P3_turn-x.P2_turn)).where(use)
        assert np.allclose(x.net32,x.timing+x.amount,equal_nan=True)
        assert np.allclose(x.net32,x.off_effect+x.cost_effect,equal_nan=True)
        # All possible eleven-month blocks, same calendar holes and prior drift including switch costs.
        for i in starts:
            y=(net[:,6+i]-net[:,1])[use]
            windows.append([x.month[i],x.month[i+10],int(masks[use,i].sum()),i==36,i+10<36 or i>46,y.mean()*12])
        assert abs(windows[36][-1]-x.net32.mean()*12)<1e-12
        for k,m in [('all',use),('pre',x.month<'2020-05'),('on',x.H==1),('post',x.month>'2021-03'),('since2023',x.month>='2023-01'),('exclude2020_21',~x.month.str[:4].isin(['2020','2021'])),('switch',x.H.diff().abs()==1),('off',x.H==0)]:
            z=x.net32.where(m)
            n,mu,lo,hi=hac(z)
            pieces.append([k,n,mu*12,lo*12,hi*12,12*z.sum()/use.sum(),12*x.off_effect.where(m).sum()/use.sum(),12*x.cost_effect.where(m).sum()/use.sum()])
    # Post-result influence checks. Static subtraction never changes the trading path.
    u=h.merge(x[['month','use']],on='month',validate='m:1').query('use').copy()
    u['gross_contribution']=(u.P3-u.P2)*u.tr
    assert np.allclose(u.groupby('month').gross_contribution.sum(),x.off_effect[use])
    save(u[['month','id','name','basket','P2','P3','tr','gross_contribution']].sort_values('gross_contribution',ascending=False),'contributions')
    yy=x.net32
    years=x.month.str[:4]
    influence=[]
    def check(key,z):
        n,mu,lo,hi=hac(z)
        influence.append([key,n,12*mu,12*lo,12*hi])
    for year in sorted(set(years)):
        check('omit_'+year,yy.where(years!=year))
    check('only_2026',yy.where(years=='2026'))
    for k in [1,2]:
        top=yy.nlargest(k).index
        check('omit_best_'+str(k),yy.drop(index=top).reindex(x.index))
        check('omit_both_tails_'+str(k),yy.drop(index=top.union(yy.nsmallest(k).index)).reindex(x.index))
    t=u.loc[u.gross_contribution.idxmax()]
    check('subtract_'+t.month+'_'+t.id,yy-x.month.eq(t.month)*t.gross_contribution)
    check('omit_2026_timing',x.timing.where(years!='2026'))
    check('omit_2026_amount',x.amount.where(years!='2026'))
    save(pd.DataFrame(influence,columns='test n annual lo hi'.split()),'influence')
    raw=[]
    for k,z in [('QD',x.QD),('QS',x.QS),('QD-QS',x.QD-x.QS),('D-S',x.D_S)]:
        for condition in [0,1]:
            for lag in [3,6,12,24]:
                raw.append([k,condition,lag,*hac(z.where(x.H==condition),lag)])
    save(pd.DataFrame(raw,columns='variable H lag n monthly lo hi'.split()),'states')
    save(pd.DataFrame(rows,columns='bp lag policy ref n annual lo hi'.split()),'policy')
    save(pd.DataFrame(pieces,columns='period n annual lo hi full_contribution off_effect cost_effect'.split()),'periods')
    save(pd.DataFrame(windows,columns='start end active actual disjoint annual'.split()),'windows')
    save(x[['month','observed','H','credit_H','use','QD','QS','D_S','prior_intensity','M_intensity','net32','timing','amount','off_effect','cost_effect']],'monthly')
def traps():
    o=load(old/'tables/outcomes.csv').query("spec=='strict' and mature").copy()
    assert len(o)==7566 and not o.duplicated(['month','id']).any()
    assert set(o.value_group)=={'D','S'}
    cells=o.fillna({'A':-1,'B':-1}).groupby(['value_group','A','B']).size().reset_index(name='n')
    save(cells,'AB')
    # Pair on formation information only. Matching maximizes count, then minimizes distance.
    months=sorted(o.month.unique())
    rng=np.random.default_rng(20261229)
    idx=(rng.integers(0,len(months)-11,(5000,9,1))+np.arange(12)).reshape(5000,-1)[:,:len(months)]
    pairs=[];out=[]
    for cal in [.005,.01,.02]:
        for (m,sector),v in o.groupby(['month','sector']):
            d=v[v.value_group=='D'].sort_values('id')
            s=v[v.value_group=='S'].sort_values('id')
            gap=np.abs(d.profit.to_numpy()[:,None]-s.profit.to_numpy())
            assert np.isfinite(gap).all()
            ii,jj=linear_sum_assignment(np.where(gap<=cal,gap,1+cal*len(v)))
            for a,b in zip(ii,jj):
                if gap[a,b]>cal:continue
                l=d.iloc[a];r=s.iloc[b]
                pairs.append([cal,m,sector,l.id,r.id,gap[a,b],l.profit-r.profit,l.trap,r.trap,l.A,r.A,l.B,r.B,l.profit4,r.profit4])
    p=pd.DataFrame(pairs,columns='cal month sector deep shallow distance profit_diff trap_d trap_s A_d A_s B_d B_s profit4_d profit4_s'.split())
    assert not p.duplicated(['cal','month','deep']).any() and not p.duplicated(['cal','month','shallow']).any()
    for cal,g in p.groupby('cal'):
        g=g.copy()
        joint=g[['A_d','A_s','B_d','B_s']].notna().all(axis=1)
        for side in ['d','s']:
            g['joint_'+side]=g['trap_'+side].where(joint)
        g['change_d']=g.profit4_d-g.profit_diff
        g['change_s']=g.profit4_s
        for k in ['trap','A','B','profit4','change','joint']:
            d=g[k+'_d'];s=g[k+'_s']
            v=(d-s).groupby(g.month).mean().reindex(months)
            z=np.nanmean(v.to_numpy()[idx],axis=1)
            low=high=np.nan
            if k in ('trap','A','B'):
                low=(d.fillna(0)-s.fillna(1)).groupby(g.month).mean().mean()
                high=(d.fillna(1)-s.fillna(0)).groupby(g.month).mean().mean()
            out.append([cal,k,len(g),g.distance.mean(),(d-s).count(),v.count(),v.mean(),*np.quantile(z,[.025,.975]),low,high])
    save(p,'pairs')
    save(pd.DataFrame(out,columns='cal variable pairs mean_distance observed_pairs months mean lo hi missing_lo missing_hi'.split()),'matched')
    save(load(old/'tables/bounds.csv').query("spec=='strict' and block==12"),'trap_tests')
if __name__=='__main__':
    policy();traps()
    (dest/'inputs.json').write_text(json.dumps(inputs,indent=2),encoding='utf8')
    print('Verified inputs and identities. Done.')
