"""Independent arithmetic checks on saved R018 outputs. Run from P001."""
from pathlib import Path
import pandas as pd,numpy as np
def r(k):return pd.read_csv(Path('runs')/(k+'.csv'))
def o(k):return r('R018/'+k)
def close(a,b):np.testing.assert_allclose(a,b,rtol=1e-8,atol=1e-8)
d=r('R017/inputs').set_index('roll')
A=r('R002/states').set_index('date')
close(d.A,A.loc[d.known,'A'])
p=r('R009/paths')
q=o('decisions')
led=o('ledger')
cuts=o('thresholds')
w=r('R017/schedule').set_index('roll')
z=r('R012/selection').query("case=='main' and family=='F' and ticks==1").set_index('year')
assert len(led)==20*68 and not led.duplicated(['rule','roll']).any()
assert len(cuts)==72
for t in cuts.itertuples():
    tr=q.loc[(q.expiry<t.first)&(q.day==t.day)]
    assert tr.expiry.max()<=t.through<t.first and len(tr)==t.n
    close([t.p25,t.p50,t.p75],np.percentile(tr.gap,[25,50,75]))
def fee(a):return .01 if a<10 else .05
checks=0
for roll,g in p.groupby('roll'):
    g=g.reset_index(drop=True)
    b=g.iloc[0]
    a=d.loc[roll]
    q0=q[q.roll==roll].set_index('day')
    e=len(g)-1
    def trade(start):
        if a.enter==0:return 0,0.,0.
        h=start
        while h<e and (not g.openok[h] or g.minvol[h-1]<=5):h+=1
        h=min(h,e)
        prem=b.call+b.put
        cost=fee(b.call)+fee(b.put)
        pay=b.pay
        if h<e:
            pay=g.Copen[h]+g.Popen[h]
            cost+=fee(g.Copen[h])+fee(g.Popen[h])
        return h,(prem-pay-cost)*1e4/b.Kp,cost*1e4/b.Kp
    hits=[]
    first=e
    if a.enter:
        for j in range(1,e):
            if not g.closeok[j] or g.minvol[j]<=5:continue
            gap=(g.S1goal[j]+g.Cclose[j]+g.Pclose[j]-b.call-b.put)*1e4/b.Kp
            if gap<=1e-9:
                first=j
                break
            hits.append(j)
            h,y,c=trade(j+1)
            row=q0.loc[j]
            close([gap,h,y,c],[row.gap,row['fill'],row.now,row.unit])
            checks+=1
    assert list(q0.index)==hits
    h,y,c=trade(first+1)
    close(q0.gain,y-q0.now)
    assert (q0.trigger==(first<e)).all()
    if roll not in w.index:continue
    assert (cuts[cuts.year==a.year]['first']<=roll).all()
    T=cuts[cuts.year==a.year].set_index('day')
    alerts={i:next((j for j in hits if j<=12 and q0.loc[j,'gap']>=T.loc[j,'p'+str(i)]),0) for i in (25,50,75)}
    for row in led[led.roll==roll].itertuples():
        key=row.rule
        alert=0
        if key.startswith('F'):
            day=int(z.loc[a.year,'k']) if key=='FW' else int(key[1:])
        elif key=='S1':day=first+1
        else:
            level={'D25':25,'D75':75,'D':50,'M':25 if a.A else 75,'reverse':75 if a.A else 25,
                'looseLow':50 if a.A else 75,'tightHigh':25 if a.A else 50}[key]
            alert=alerts[level]
            day=(alert or first)+1
        ht,v,cost=trade(day)
        close([row.held,row.net,row.unit,row.weight,row.charge,row.alert],[ht,v,cost,w.loc[roll,'S1'],w.loc[roll,'S1']*a.stress,alert])
        if ht:assert row.end==g.date[ht]
        if alert:assert row.signal==g.date[alert] and row.end>row.signal
print('PASS 133 entry states,',checks,'missed decisions, 72 cutoffs, 1360 strategies by month')
a=q[(q.day==3)&q.continuous]
assert len(a)==65 and a['tail'].sum()==12 and (a.loc[a['tail'],'large']&a.loc[a['tail'],'high'].eq(1)).all()
for t in o('recovery_risk').query("key=='day3' and period=='all'").itertuples():
    g=a[a.high==t.high]
    close([t.n,t.mean,t.median,t.p100,t.p_target,t.p_win],[len(g),g.gain.mean(),g.gain.median(),(g.gain<=-100).mean(),g.trigger.mean(),(g.gain>1e-7).mean()])
P=o('performance')
J=w.index
book={k:g.set_index('roll').loc[J] for k,g in led.groupby('rule')}
for t in P.itertuples():
    g=book[t.rule]
    wt=.5*g.entered if t.case=='half' else g.weight
    y=(g.net-(t.ticks-1)*g.unit)*wt
    nav=np.r_[1,np.exp(np.cumsum(np.log1p(y.values/1e4+g.cd.values)))]
    close([t.rms,t.cagr,t.mdd,t.tail,t.sortino],[np.linalg.norm(wt*d.loc[J,'stress'])/np.sqrt(68),(nav[-1]**(12/68)-1)*100,
        (nav/np.maximum.accumulate(nav)-1).min()*100,y.nsmallest(4).mean(),np.sqrt(12)*y.mean()/np.sqrt((y.clip(upper=0)**2).mean())])
for t in o('preserved').itertuples():
    saved=pot=0
    for i in J:
        ref=book[t.ref].loc[i]
        now=book[t.rule].loc[i]
        final=book['S1'].loc[i]
        wt=.5*ref.entered if t.case=='half' else ref.weight
        def val(row):return wt*(row.net-(t.case=='double')*row.unit)
        if final.held>ref.held and val(final)>val(ref):
            pot+=val(final)-val(ref)
            if now.held>ref.held:saved+=max(0,min(val(now),val(final))-val(ref))
    close([t.potential,t.amount,t.share],[pot,saved,saved/pot])
for k,ref in [('D','D'),('S1','S1')]:
    old=r('R017/performance').query("pair=='annual' and rule==@ref and ticks==1")
    new=P.query("case=='main' and rule==@k")
    cols=['rms','cagr','mdd','sortino','tail','gamma','vega']
    close(old[cols].values,new[cols].values)
print('PASS day 3 groups, 60 performance rows, 120 recovery rows, R017 baseline metrics')
