"""R017. Equal weight conditional sorts and joint cross-sectional interactions."""
from accounts17 import np,pd,R,D,S,ROOT
traits=['size','liq','mom','equity']
tags=['observed','supplemental']
targets=['raw','hedged']
aux={'equity':['consol','incl_fin','lag6','early'],'liq':['turnover']}
def load():
    return pd.read_csv(D/'panel.csv',dtype={'ticker':str,'last_id':str})
def sort_month(g,trait,scenario):
    col=scenario if scenario in aux.get(trait,[]) else trait
    if scenario=='common':g=g.dropna(subset=traits)
    if scenario=='clean':g=g[g.bought & ~g.locked & ~g.flagged]
    a=g.dropna(subset=[col]).sort_values([col,'ticker'])
    n=len(a)
    if n<80:return []
    buckets=3 if scenario=='thirds' else 2
    rank=buckets*np.arange(n)//n
    rows=[]
    for side,group in [('low',0),('high',buckets-1)]:
        h=a[rank==group].sort_values(['downside','ticker'])
        q=5*np.arange(len(h))//len(h)+1
        for leg in [1,5]:
            z=h[q==leg]
            rows.append(dict(trait=trait,scenario=scenario,side=side,leg=leg,n=len(z),universe=n,
                avg=z[col].mean(),down=z.downside.mean(),beta=z.beta.mean(),pnl=z.ret.mean()*1e4,
                missed=(~z.bought).sum(),review=z.flagged.sum(),locked=z.locked.sum(),
                tickers=' '.join(z.ticker)))
    return rows

def interact(g,financial):
    chars=traits if financial else traits[:3]
    cols=['downside','beta',*chars,'rev','vol']
    h=g.dropna(subset=cols)
    if len(h)<80:return []
    a=h[cols].values
    sd=a.std(0)
    z=(a-a.mean(0))/sd
    factors=z[:,2:2+len(chars)]*z[:,0,None]
    X=np.column_stack([np.ones(len(h)),z,factors])
    y=h.ret.values*1e4
    Y=np.column_stack([y,y-h.beta.values*g.supplemental_premium.iloc[0]*1e4])
    coef,_,rank,_=np.linalg.lstsq(X,Y,rcond=None)
    assert rank==X.shape[1]
    np.testing.assert_allclose(coef[-len(chars):,0],coef[-len(chars):,1],atol=1e-7,rtol=0)
    return [dict(trait=key,spec='all4' if financial else 'market3',n=len(h),coef=c[0],hedge_coef=c[1],
                 condition=np.linalg.cond(X)) for key,c in zip(chars,coef[-len(chars):])]

def make(panel):
    rows=[];inter=[]
    for signal,g in panel.groupby('signal'):
        meta=dict(signal=signal,entry=g.entry.iloc[0],exit=g.exit.iloc[0],observed=g.observed.iloc[0],
                  market_excess=g.supplemental_premium.iloc[0]*1e4)
        for trait in traits:
            for scenario in ['base','thirds','common','clean',*aux.get(trait,[])]:
                rows.extend([{**meta,**r} for r in sort_month(g,trait,scenario)])
        for fin in [True,False]:
            inter.extend([{**meta,**r} for r in interact(g,fin)])
    return pd.DataFrame(rows),pd.DataFrame(inter)

def spreads(legs):
    idx=['signal','entry','exit','observed','market_excess','trait','scenario','side']
    a=legs.set_index(idx+['leg'])
    z=a.xs(5,level='leg')[['pnl','beta','down','avg']]-a.xs(1,level='leg')[['pnl','beta','down','avg']]
    z=z.rename(columns={'pnl':'raw','beta':'beta_gap','down':'down_gap','avg':'char_gap'}).reset_index()
    z['hedge']=z.market_excess*z.beta_gap
    z['hedged']=z.raw-z.hedge
    return z
if __name__=='__main__':
    import sys
    p=load()
    if '--smoke' in sys.argv:
        l,f=make(p[p.signal==p.signal.max()])
        print('smoke',len(l),len(f),len(spreads(l)))
    else:
        l,f=make(p)
        l.to_csv(D/'legs.csv',index=False)
        f.to_csv(D/'interaction.csv',index=False)
        spreads(l).to_csv(D/'monthly.csv',index=False)
        print(len(l),len(f))

