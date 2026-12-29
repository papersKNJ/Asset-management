"""Cash dividends at ex date, holding-level reconciliation, never drop missing positions."""
from v2data import *
from portfolio import P,B,arithmetic
def reverse_details():
    rows=[]
    for f in sorted((RAW/'reverse').glob('*_issuDetailsList3.xml')):
        issuer=f.name.split('_')[0]
        pay=et.parse(str(f.with_name(issuer+'_payDetailsList2.xml'))).find('.//result/PAY_TERM_BEGIN_DT').get('value')
        for r in et.parse(str(f)).findall('.//result'):
            x={c.tag:c.get('value') for c in r}
            if x['STK_KACD']=='보통주':rows.append([x['SHOTN_ISIN'],x['LIST_DT'],float(x['STK_FIX_RATIO']),int(x['ISSU_QTY']),float(x['ESTM_STDPRC']),pay])
    return pd.DataFrame(rows,columns='id d ratio count_new reference paid'.split())
def bonus_details(s):
    rows=[]
    for f in sorted((RAW/'bonus').glob('*.xml')):
        record=f.stem.split('_')[-1]
        for r in et.parse(str(f)).findall('.//result'):
            x={c.tag:c.get('value') for c in r}
            if x.get('STK_KACD')!='보통주' or not x.get('STK_ALOC_RATIO'):continue
            z=s[(s.id==x['SHOTN_ISIN'])&(s.record==record)&s.RGT_RACD.eq('102')]
            if len(z)==1:rows.append([x['SHOTN_ISIN'],z.ex.iloc[0],float(x['STK_ALOC_RATIO'])/100,x['LIST_DT'],int(x['ISSU_QTY'])])
    return pd.DataFrame(rows,columns='id d ratio listing qty'.split())
def ledger(m,q):
    ds=m.d.unique()
    k=m.sort_values(['id','d']).reset_index(drop=True)
    k['prev']=k.groupby('id').price.shift()
    k['previous_shares']=k.groupby('id').shares.shift()
    k['consecutive']=k.d.map(dict(zip(ds[1:],ds[:-1])))==k.groupby('id').d.shift()
    k['base']=k.price-k['diff']
    k['reset']=k.base.ne(k.prev)&k.consecutive
    k['split_factor']=k.shares/k.previous_shares
    k['split']=k.reset&k.split_factor.isin([2.,5.,10.,20.,25.,50.,100.,.5,.2,.1,.05,.02,.01])&((k.base*k.split_factor-k.prev).abs()<.001)
    rev=reverse_details()
    put(rev,'reverse')
    for e in rev.itertuples():
        mask=k.id.eq(e.id)&k.d.eq(e.d)
        assert mask.sum()==1 and (k.loc[mask,'shares']==e.count_new).all()
        assert (k.loc[mask,'base']*e.ratio==k.loc[mask,'prev']).all()
        k.loc[mask,'split_factor']=e.ratio
        k.loc[mask,'split']=True
    g=q[q.applicable].copy()
    g['blocked']|=g.cash_ok&~g.ex_match
    g['d']=g.ex
    g['dividend']=g.cash.where(g.cash_ok,0.)
    div=g.groupby(['id','d'],as_index=False).agg(cash=('dividend','sum'),flag=('blocked','max'),record=('record','first'),paid=('paid','first'),kind=('kind','first'))
    s=read(OUT/'schedule.csv',converters={'RGT_RACD':str})
    other=s[s.RGT_RACD.isin(['101','102','103'])].rename(columns={'ex':'d'})
    other=other[~other.RGT_RACD_NM_DETAIL.str.contains('무배당',na=False)]
    rights=other.groupby(['id','d']).RGT_RACD.agg(lambda a:','.join(sorted(set(a)))).reset_index()
    div=div.merge(rights,on=['id','d'],how='outer',validate='1:1')
    div.loc[div.RGT_RACD.notna()&(div.kind.isna()|div.RGT_RACD.ne('103')),'flag']=True
    k=k.merge(div,on=['id','d'],how='left',validate='1:1')
    k['cash']=k.cash.fillna(0.)
    k['unresolved']=k.flag.eq(True)|(k.reset&~k.split)|(k.base<=0)|(~k.consecutive)|(k.reset&(k.cash>0))
    bonus=bonus_details(s)
    put(bonus,'bonus')
    for e in bonus.itertuples():
        msk=k.id.eq(e.id)&k.d.eq(e.d)&k.RGT_RACD.eq('102')&k.kind.isna()&k.consecutive
        if msk.sum()!=1:continue
        ix=k.index[msk][0]
        b=k.loc[ix]
        if e.ratio>0 and abs(b.base*(1+e.ratio)-b.prev)<.001 and e.listing>e.d:
            k.loc[ix,['split_factor','split','unresolved']]=[1+e.ratio,True,False]
    k['price_gross']=k.price/k.base
    k['gross']=(k.price+k.cash)/k.base
    k['check']=((k.price+k.cash)*k.split_factor.where(k.split,1)/k.prev-k.gross).abs()
    valid=~k.unresolved
    assert k.loc[valid,'check'].max()<1e-10
    k['qty_change']=k.shares.ne(k.previous_shares)&k.consecutive
    events=k[k.reset|k.kind.notna()|k.qty_change|k.RGT_RACD.notna()]
    put(events[['d','id','name','price','prev','base','previous_shares','shares','split_factor','split','kind','record','paid','cash','reset','unresolved','gross','check','RGT_RACD']],'event_ledger')
    end=k.groupby('id').tail(1)
    put(end[end.d<ds[-1]][['id','name','d','price','volume','shares']].assign(status='last_seen_only_recovery_unknown'),'exits')
    print('events',len(events),'resets',k.reset.sum(),'split candidate',k.split.sum(),'cash',k.cash.gt(0).sum(),'exit',sum(end.d<ds[-1]),'max err',k.loc[valid,'check'].max())
    print('max DPS yield',k.loc[k.cash.gt(0)].assign(yield_=lambda z:z.cash/z.base).nlargest(3,'yield_')[['id','name','d','cash','prev','yield_']])
    k['month']=k.d.str[:4]+'-'+k.d.str[4:6]
    # Holding starts at the closing price of T. Return begins next session.
    n=pd.Series(ds).str[:6].value_counts()
    k['zero']=k.volume.eq(0)
    k['paid_event']=k.cash.gt(0)
    r=k.groupby(['month','id'],as_index=False).agg(n=('price','size'),gross=('gross','prod'),px=('price_gross','prod'),unresolved=('unresolved','sum'),zero=('zero','sum'),split=('split','sum'),cash_events=('paid_event','sum'),resets=('reset','sum'))
    r['gap']=r.n!=r.month.str.replace('-','').map(n)
    r['ret_px']=(r.px-1).where(~r.gap)
    r['ret_div']=(r.gross-1).where(~r.gap)
    r['reconciled']=r.ret_div.where(r.unresolved.eq(0))
    # Independent check. Start with one unit at T, accumulate reinvested shares and value them at month-end.
    k['units']=k.split_factor.where(k.split,1.)*(1.+k.cash/k.price)
    check=k.groupby(['month','id']).agg(start=('prev','first'),end=('price','last'),units=('units','prod')).reset_index()
    r=r.merge(check,on=['month','id'],validate='1:1')
    r['unit_error']=(r.end*r.units/r.start-1-r.reconciled).abs()
    assert r.unit_error.max()<1e-10
    put(r,'security_month')
    return r
def join(p,m,r):
    x=p.merge(r,on=['month','id'],how='left',validate='m:1')
    e=m[['id','d','volume','price']].rename(columns={'d':'T','volume':'entry_volume','price':'entry'})
    x=x.merge(e,on=['T','id'],how='left',validate='m:1')
    x['bad']=x.reconciled.isna()|x.entry.isna()
    x['entry_locked']=~x.entry_volume.gt(0)
    x['unconfirmed_cash']=x.unresolved.gt(x.resets)
    return x
def run():
    m=market()
    r=ledger(m,read(OUT/'ksd_events.csv'))
    p=read(OUT/'panel.csv')
    p0=read(PRO/'panel_price.csv').assign(variant='A')
    p0=p0[['month','id','name','spec','variant','T','cutoff','basket','w','H','cap','adv','eligible_w','sector']+P]
    x=join(pd.concat([p0,p],ignore_index=True),m,r)
    x=x[x.w>0]
    put(x[x.month=='2026-12'],'model_dec')
    x=x[x.month<'2026-12']
    put(x,'held')
    issues=x[x.bad|x.entry_locked|(x.zero>0)]
    put(issues,'holding_exceptions')
    print('sector exceptions',issues[issues.spec.eq('sector')&issues.variant.eq('D')][['id','name','month','bad','zero','split','entry_locked']].to_string(index=False))
    keys=['spec','variant','month']
    stats=x.groupby(keys).agg(n=('id','size'),invalid=('bad','sum'),cash=('cash_events','sum'),locked=('entry_locked','sum'),zero=('zero','sum'),missing=('ret_px',lambda a:a.isna().sum())).reset_index()
    put(stats,'r004_status')
    print(stats.groupby(['spec','variant']).agg(months=('n','size'),complete=('invalid',lambda s:(s==0).sum()),events=('cash','sum'),miss=('missing','sum'),unresolved=('invalid','sum'),locked=('locked','sum'),zero=('zero','sum')))
    z=[]
    for (spec,v),g in x.groupby(['spec','variant']):
        for basis,ret in [('price','ret_px'),('cash_screen','ret_div'),('event_checked','reconciled')]:
            prev=None
            for month,a in g.groupby('month'):
                a=a.set_index('id')
                h=int(a.H.iloc[0])
                row=dict(spec=spec,variant=v,basis=basis,month=month,H=h)
                if a[ret].isna().any() or a.entry.isna().any():
                    prev=None;z.append(row);continue
                b=(a[ret]*a.w).groupby(a.basket).sum().reindex(B)
                expected,err=arithmetic(b,h)
                gross=a[P].T@a[ret]
                err=max(err,(gross-expected).abs().max())
                assert err<1e-10
                delta=a[P] if prev is None else a[P].subtract(prev,fill_value=0)
                turn=delta.abs().sum()
                row.update(gross.to_dict())
                row.update(b.to_dict())
                row.update(err=err,qd=b.DR-b.DW,resume=prev is None)
                for pol in P:
                    row[pol+'_turn']=turn[pol]
                    for bp in [10,30]:row[pol+'_'+str(bp)]=gross[pol]-turn[pol]*bp/10000
                z.append(row)
                prev=a[P].mul(1+a[ret],axis=0).div(1+gross,axis=1)
    z=pd.DataFrame(z)
    put(z,'returns')
    ref=read(PRO/'price_returns.csv')
    compare=z[(z.variant=='A')&(z.basis=='price')].merge(ref,on=['spec','month'],validate='1:1')
    print('old reproduction',len(compare),max((compare[p+'_x']-compare[p+'_y']).abs().max() for p in P+['P3_10','P2_10']))
    assert len(compare)==len(ref) and max((compare[p+'_x']-compare[p+'_y']).abs().max() for p in P+['P3_10','P2_10'])<1e-10
if __name__=='__main__':run()
