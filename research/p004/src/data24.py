"""Constituent concentration, pre-trade portfolios and marked daily ledgers."""
from hedge22 import ROOT,S,read,inputs,duckdb,slope,same,np,pd
B=S/'R023'
D=S/'R024'
R=ROOT/'runs/R024'
sa='005930';sk='000660'
drop={'all':[],'ex_sa':[sa],'ex_sk':[sk],'both':[sa,sk]}
variants=list(drop)+['common','neutral','no26']
metrics=['hhi','top5','top10','effective','entropy']
deps=['raw','controlled']
def concentration():
    p=read(B/'cap_weights.csv')
    p['ym']=p.date.str.replace('-','').str[:6].astype(int)
    rows=[]
    for ym,g in p.groupby('ym'):
        for name,remove in drop.items():
            w=g[~g.ticker.isin(remove)].sort_values('cap',ascending=False).set_index('ticker').cap
            w=w/w.sum()
            h=w@w
            rows.append([ym,name,len(w),1e4*h,100*w.iloc[:5].sum(),100*w.iloc[:10].sum(),
                         1/h,-(w*np.log(w)).sum()/np.log(len(w)),100*w.get(sa,0),100*w.get(sk,0)])
    c=pd.DataFrame(rows,columns=['ym','universe','n']+metrics+['samsung','hynix'])
    for col in metrics+['samsung','hynix']:
        c['d_'+col]=c.groupby('universe')[col].diff()*(-1 if col in ['effective','entropy'] else 1)
    c.to_csv(D/'concentration.csv',index=False)
    return c
def weights():
    p=pd.read_csv(S/'R021/market_positions.csv',dtype={'ticker':str,'final_code':str}).query("entry>='2017-02'").copy()
    industry=pd.read_csv(S/'R017/panel.csv',dtype={'ticker':str,'industry':str})
    p=p.merge(industry[['signal','ticker','industry','last']],on=['signal','ticker'],how='left',validate='1:1')
    assert ((p['last']<p.signal)|p.industry.isna()).all()
    p['sector']=p.industry.str[:2]
    p['ym']=p.entry.str.replace('-','').str[:6].astype(int)
    for v in variants:
        if v=='neutral':
            q=p.loc[p.sector.notna()&~p.ticker.isin([sa,sk])]
            w=q.common-q.groupby(['signal','sector']).common.transform('mean')
            p[v]=(w/w.clip(lower=0).groupby(q.signal).transform('sum')).reindex(p.index,fill_value=0.)
            same(p.groupby(['signal','sector'])[v].sum(),0.)
        else:
            ok=~p.ticker.isin(drop.get(v,[sa,sk]))
            if v in ['common','no26']:ok&=p.sector.notna()
            if v=='no26':ok&=p.sector!='26'
            q=p[ok]
            w=q.group_id.map({1:-1.,5:1.}).fillna(0.)/q.groupby(['signal','group_id']).ticker.transform('size')
            p[v]=w.reindex(p.index,fill_value=0.)
        same(p[v].clip(lower=0).groupby(p.signal).sum(),1.)
        same(p[v].clip(upper=0).groupby(p.signal).sum(),-1.)
    same(p['all'],p.signed)
    assert (p.ticker==p.final_code).all()
    p[['signal','entry','ym','ticker','group_id','sector','beta','downside','bought',*variants]].to_csv(D/'weights.csv',index=False)
    return p
def ledger(p):
    d=read(B/'daily.csv').set_index('date')
    quote=inputs().pivot(index='day',columns='ticker',values='gross_return')
    inc=read(S/'R020/increments.csv')
    within=inc[inc.type=='within'].pivot(index='day',columns='ticker',values='correction')
    late=inc[inc.type=='late'].merge(p[['signal','ticker',*variants]],on=['signal','ticker'],validate='1:1')
    delayed=late[variants].mul(late.correction*10000,axis=0).groupby(late.day).sum().reindex(d.index,fill_value=0)
    base=[];marked=[];hedges=[]
    for sig,g in p.groupby('signal'):
        days=d.index[d.signal==sig]
        assert sig<g.entry.iloc[0]<days[0] and g.exit.iloc[0]==days[-1]
        z=quote.loc[days,g.ticker].to_numpy(copy=True)
        z[:,~g.bought.values]=0
        val=np.cumprod(1+z,axis=0)
        change=np.diff(val,axis=0,prepend=np.ones((1,len(g))))
        same(change.sum(axis=0),g.ret)
        plus=change+within.reindex(index=days,columns=g.ticker).fillna(0).values
        same(plus.sum(axis=0),g.revised)
        base.append(pd.DataFrame(10000*(change@g[variants].values),index=days,columns=variants))
        marked.append(pd.DataFrame(10000*(plus@g[variants].values),index=days,columns=variants))
    past=pd.concat(base)
    pnl=pd.concat(marked)+delayed
    daily=[]
    for v in variants:
        out=d[['signal','ym','market_pnl','market']].copy()
        out['portfolio']=v
        out['unadjusted']=past[v]
        out['raw']=pnl[v]
        out['late']=delayed[v]
        ratios={}
        for sig,g in p.groupby('signal'):
            hist=past.loc[:sig,v].tail(252)
            b=g.beta@g[v]
            ratio=slope(d.loc[hist.index,'market_pnl'],hist) if len(hist)==252 else 2*b/3
            ratios[sig]=ratio
            hedges.append([v,sig,len(hist),hist.index.max() if len(hist) else '',b,ratio])
        out['hedge_beta']=out.signal.map(ratios)
        out['controlled']=out.raw-out.hedge_beta*out.market_pnl
        assert out.notna().all().all()
        if v=='all':
            same(out.raw,d.raw);same(out.controlled,d.controlled)
        daily.append(out.reset_index())
    daily=pd.concat(daily,ignore_index=True)
    daily.to_csv(D/'daily.csv',index=False)
    pd.DataFrame(hedges,columns='portfolio signal n last stock_beta hedge_beta'.split()).to_csv(D/'hedges.csv',index=False)
    monthly=daily.groupby(['portfolio','ym'])[deps].sum().reset_index().query('201703<=ym<=202512')
    monthly.to_csv(D/'pnl.csv',index=False)
    summary=[]
    for name,g in daily.groupby('portfolio'):
        for z in deps:
            tail=g.market.rank(method='first')<=len(g)//20
            u=g.loc[~tail,z];l=g.loc[tail,z]
            summary.append([name,z,g[z].sum()/107,slope(g.market_pnl,g[z]),u.mean(),(u>0).mean()*100,l.mean(),
                            100*l.clip(upper=0).sum()/g[z].clip(upper=0).sum()])
    pd.DataFrame(summary,columns='portfolio dep monthly beta normal win crash loss_share'.split()).to_csv(R/'exposure.csv',index=False)
    print('PASS 107 cohorts per portfolio, R022 pre/post match')
if __name__=='__main__':
    concentration();ledger(weights())
