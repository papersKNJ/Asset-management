"""Numerical regression against R011 and separate path reconstruction."""
import numpy as np
import pandas as pd
import src.joint_risk as jr
from src.risk.lee import call
b=pd.read_csv('runs/R011/daily.csv',index_col='date',parse_dates=['date','expiry'])
x=jr.history(b)
p=pd.read_csv(jr.OUT/'forecasts.csv',parse_dates=['date']).set_index('date')
r=pd.read_csv('runs/R011/forecasts.csv',parse_dates=['date']).set_index('date')
jr.init()
maxg=maxh=maxmc=maxref=0
for i in range(0,len(b),13):
    a=next(b.iloc[[i]].itertuples())
    def value(u):
        A=a.A*(1+u[0])*np.exp(u[1])
        c=sum(call(A,k,a.dte/365,v*np.exp(u[j]),a.rate,0)[0]
              for j,(k,v) in enumerate([(a.k1,a.iv1),(a.k2,a.iv2)],2))
        return a.n*(.5*c-a.spot*u[0])
    g,H=jr.deriv(a)
    step=1e-4
    eye=np.eye(4)*step
    def fd(E):
        return np.array([(value(u)-value(-u))/2 for u in E])/E[0,0],np.array([
            [(value(u+v)+value(-u-v)-value(u-v)-value(v-u))/4 for v in E] for u in E])/E[0,0]**2
    g1,h1=fd(eye)
    g2,h2=fd(eye/2)
    maxg=max(maxg,np.max(abs((4*g2-g1)/3-g)))
    maxh=max(maxh,np.max(abs((4*h2-h1)/3-H)))
print('FD errors',maxg,maxh)
assert maxg<.001 and maxh<.01
for i in range(252,len(b)-1,127):
    a=next(b.iloc[[i]].itertuples())
    gap=(b.index[i+1]-a.Index).days
    for row,old in zip(p.loc[[a.Index]].itertuples(),r.loc[[a.Index]].itertuples()):
        L=jr.loading(x.iloc[i-249:i+1].values,1 if row.method=='EW' else .94)
        g,H=jr.deriv(a)
        zero=np.zeros_like(L)
        zero[0]=L[0]
        ref=jr.simulate(a,zero,g,H,gap,old.cornish_fisher*jr.Z/old.partial_symmetric)
        maxref=max(maxref,max(abs(ref[m]-getattr(old,m)) for m in jr.MODELS))
        shock=L@jr.z
        s=a.spot*(1+shock[0])
        t=(a.dte-gap)/365
        q=a.q-shock[1]/t if t else 0
        loss=a.n*(a.spot-s)
        for j,(k,v,c) in enumerate([(a.k1,a.iv1,a.call1),(a.k2,a.iv2,a.call2)],2):
            loss+=a.n/2*(call(s,k,t,v*np.exp(shock[j]),a.rate,q)[0]-c)
        maxmc=max(maxmc,abs(np.quantile(loss,.99)-row.full_mc))
print('R011 off / full',maxref,maxmc)
assert max(maxref,maxmc)<1e-8
