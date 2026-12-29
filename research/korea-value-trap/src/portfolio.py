import numpy as np,pandas as pd
B=['DR','DW','SR','SW']
P=['P0','P1','P2','P3','P4','P5']
def policy(h):
    if h not in (0,1):raise ValueError('signal')
    a=np.tile([.25]*4,(6,1))
    a[2]=[.375,.125,.25,.25]
    if h:
        a[1]=[.125,.125,.375,.375]
        a[3]=a[2]
        a[4]=[.25,.25,.375,.125]
        a[5]=[.375,.125,.125,.375]
    return pd.DataFrame(a,index=P,columns=B)
def weights(df,h):
    if df.id.duplicated().any() or df.sector.isna().any():raise ValueError('ID or sector')
    if not np.isfinite(df[['book','cap','profit']]).all().all() or (df[['book','cap']]<=0).any().any():raise ValueError('bad accounts')
    x=df[df.groupby('sector').id.transform('size')>=20].copy()
    if x.empty:raise ValueError('not enough names')
    x['bm']=x.book/x.cap
    x=x.sort_values(['sector','bm','id'],ascending=[True,False,True])
    rank=x.groupby('sector').cumcount()
    k=x.groupby('sector').id.transform('size')//5
    x['value_group']=np.select([rank<k,rank<2*k],['D','S'],default='other')
    x['eligible_w']=x.cap/x.cap.sum()
    x['sector_w']=x.groupby('sector').eligible_w.transform('sum')
    x=x.sort_values(['sector','value_group','profit','id'],ascending=[True,True,False,True])
    group=x.groupby(['sector','value_group'])
    j=group.cumcount()
    n=group.id.transform('size')
    x['basket']=np.select([j<n*2//5,j>=n-n*2//5],[x.value_group+'R',x.value_group+'W'],default='')
    x.loc[x.value_group=='other','basket']=''
    x['w']=x.sector_w*x.cap/x.groupby(['sector','basket']).cap.transform('sum')
    x.loc[x.basket=='','w']=0.
    for p,v in policy(h).iterrows():x[p]=x.w*x.basket.map(v).fillna(0.)
    z=x[x.w>0].pivot_table(index='sector',columns='basket',values='w',aggfunc='sum')[B]
    assert np.max(np.abs(z.to_numpy()-z.iloc[:,[0]].to_numpy()))<1e-10
    assert np.allclose(z.sum(),1) and np.allclose(x[P].sum(),1)
    return x
def arithmetic(b,h):
    qd=b.DR-b.DW
    qs=b.SR-b.SW
    p=policy(h)@b[B]
    residuals=[p.P1-p.P0+.125*h*(b.DR+b.DW-b.SR-b.SW),p.P3-p.P0-.125*h*qd,
        p.P3-p.P2+.125*(1-h)*qd,p.P5-p.P0-.125*h*(qd-qs),p.P3-p.P4-(p.P5-p.P0)]
    err=max(abs(v) for v in residuals)
    if not np.isfinite(err) or err>1e-10:raise ValueError('P&L')
    return p,err
def point_in_time(accounts,cut):
    q=accounts[(accounts.available_after<cut)&(accounts.end>=(pd.Timestamp(cut)-pd.DateOffset(months=6)))]
    q=q.sort_values(['end','available_after']).drop_duplicates('corp_code',keep='last')
    return q.drop_duplicates('id',keep=False)
def trap(a,b,f):
    if f is True or (a is True and b is True):return True
    if f is False and (a is False or b is False):return False
    return None
def fill_day(position,cash,remaining,price,adv,tradeable,cost):
    # Single session, whole shares. Locked holdings stay on the balance sheet.
    if not (np.isfinite([position,remaining,price,adv]).all() and (price>0).all() and (adv>=0).all() and (position>=0).all() and cash>=0 and 0<=cost<1):raise ValueError('ledger')
    cap=np.floor(.05*adv/price)*tradeable
    sell=np.minimum.reduce([np.maximum(-remaining,0),position,cap])
    budget=cash+sell@price*(1-cost)
    buy=np.minimum(np.maximum(remaining,0),cap)
    buy=np.floor(buy*min(1,budget/max(buy@price*(1+cost),1e-12)))
    done=buy-sell
    fees=(buy+sell)@price*cost
    end_cash=budget-buy@price*(1+cost)
    assert abs((position+done)@price+end_cash+fees-(position@price+cash))<.01
    assert end_cash>=-.001
    return position+done,max(end_cash,0),remaining-done,fees
