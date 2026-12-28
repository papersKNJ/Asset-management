"""Portfolio weights, overlapping holdings, net orders and incremental attribution."""
from paths19 import *
strategies=['mom','high','low']
weightings=['ew','vw','cap20','tilt','industry']
def inputs(tag,limit=None):
    z=pd.read_csv(D/'universe.csv',dtype={'ticker':str,'industry':str})
    cal=pd.read_csv(D/'calendar.csv')
    codes=pd.read_csv(D/'codes.csv',dtype=str).ticker.values
    if tag=='observed':cal=cal[cal.observed]
    if limit:cal=cal.iloc[:limit]
    q=z[z.month.isin(cal.month)].copy()
    p={k:v[q.index] for k,v in np.load(D/'paths.npz').items()}
    q.month-=cal.month.min()
    cal=cal.reset_index(drop=True);q=q.reset_index(drop=True)
    q['id']=pd.Index(codes).get_indexer(q.ticker)
    assert (q.id>=0).all()
    return q,cal,p,codes

def cap(x,limit=.20):
    # Redistribute a binding cap proportionally within each selected leg.
    a=x/x.sum()
    assert len(a)*limit>=1-1e-12
    while a.max()>limit+1e-12:
        fixed=a>=limit
        a[fixed]=limit
        a[~fixed]*=(1-fixed.sum()*limit)/a[~fixed].sum()
    return a

def weights(z,style,remove=(),count=3):
    industry=style=='industry'
    key='base' if industry else 'full'
    m=z[key+'M'].values;d=z[key+'D'].values;month=z.month.values
    if industry and not np.isfinite(m[month==0]).any():
        start=month[np.isfinite(m)].min()
        sub=z.loc[month>=start].copy()
        sub.month-=start
        return np.vstack([np.zeros(((month<start).sum(),count)),weights(sub,style,remove,count)])
    ok=~z.ticker.isin(remove).values
    w=np.zeros((len(z),count))
    for j in range(count):
        pick=ok&(m==m)
        if j and style!='tilt':pick&=(d==(5 if j==1 else 1))
        for side,sign in [(5,1),(1,-1)]:
            sel=np.flatnonzero(pick&(m==side))
            b=z.cap.values[sel] if style in ['vw','cap20'] else np.ones(len(sel))
            if style=='tilt' and j:b*=1+(.25 if j==1 else -.25)*(d[sel]-3)
            periods=month[sel]
            sums=np.bincount(periods,weights=b,minlength=month.max()+1)
            assert np.min(sums)>0
            w[sel,j]=sign*b/sums[periods]
            if style=='cap20':
                for idx in np.split(sel,np.flatnonzero(np.diff(periods))+1):
                    w[idx,j]=sign*cap(z.cap.values[idx])
    if industry:
        good=np.isfinite(m)
        ids=pd.factorize(z.loc[good,'signal']+'_'+z.loc[good,'industry'].str[:2])[0]
        for j in range(count):
            w[good,j]-=(np.bincount(ids,w[good,j])/np.bincount(ids))[ids]
            amt=np.bincount(month,np.abs(w[:,j]))/2
            w[:,j]/=amt[month]
            np.testing.assert_allclose(np.bincount(ids,w[good,j]),0,atol=1e-12)
    for j in range(count):
        np.testing.assert_allclose(np.bincount(month,w[:,j]),0,atol=1e-12)
        np.testing.assert_allclose(np.bincount(month,np.abs(w[:,j])),2,atol=1e-12)
    return w

class Book:
    def __init__(self,z,cal,p,codes,h):
        self.z=z;self.cal=cal;self.h=h
        self.n=n=len(cal);self.k=k=len(codes)
        b=z.month.values
        self.origin=z.id.values
        self.age=l=np.minimum(n-b,h)
        self.end=b+l
        self.t=b
        self.stock_open=b*k+p['code'][:,0]
        self.stock_close=self.end*k+p['code'][np.arange(len(z)),l]
        self.buy=(p['code'][:,0]>=0)
        self.sell=(p['code'][np.arange(len(z)),l]>=0)
        self.v=p['value'][np.arange(len(z)),l]
        self.paths=p
        m=np.r_[1.,cal.market.values.cumprod()]
        c=np.r_[1.,cal.cash.values.cumprod()]
        self.x0=-z.beta.values
        self.x1=z.beta.values*m[self.end]/m[b]
        self.hedge=-z.beta.values*(m[self.end]/m[b]-c[self.end]/c[b])
        i,age=np.where(np.arange(h)[None,:]<l[:,None])
        self.i=i
        self.month=b[i]+age
        self.dx=-z.beta.values[i]*(np.diff(m)[self.month]/m[b[i]]-np.diff(c)[self.month]/c[b[i]])
        self.dy=p['value'][i,age+1]-p['value'][i,age]
        self.alt=p['recovery'][i,age+1]-p['recovery'][i,age]
        self.mark=p['value'][i,age]
        self.invest=p['code'][i,age]>=0
        self.grid=self.month*k+p['code'][i,age]
        self.flag=p['flags'][i,age]
        self.lock=p['locks'][np.arange(len(z)),l-1]
    def calculate(self,w):
        n=self.n;k=self.k;h=self.h
        a=w/h
        v=a[self.i]
        def monthly(val):return np.bincount(self.month,val,minlength=n)
        raw=monthly(v*self.dy)*1e4
        hedge=monthly(v*self.dx)*1e4
        rec=monthly(v*self.alt)*1e4
        tx=np.bincount(self.stock_open[self.buy],a[self.buy],minlength=(n+1)*k)
        tx-=np.bincount(self.stock_close[self.sell],(a*self.v)[self.sell],minlength=(n+1)*k)
        turn=np.abs(tx.reshape(n+1,k)).sum(1)
        hx=np.abs(np.bincount(self.t,a*self.x0,minlength=n+1)+np.bincount(self.end,a*self.x1,minlength=n+1))
        # All trades at a monthly boundary net before charging. Include final liquidation.
        turn[-2]+=turn[-1];hx[-2]+=hx[-1]
        ix=self.invest
        held=np.bincount(self.grid[ix],(v*self.mark)[ix],minlength=n*k).reshape(n,k)
        short=np.maximum(-held,0).sum(1)
        exposure=np.abs(held).sum(1)
        stockfee=10*turn[:-1]+100/12*short
        missed=np.bincount(self.t,np.abs(a)*(~self.buy),minlength=n)
        locked=np.bincount(self.end-1,np.abs(a*self.v)*self.lock,minlength=n)
        flagged=monthly(np.abs(v)*self.flag)
        data=dict(raw=raw,hedge=hedge,rec=rec,stockfee=stockfee,indexfee=hx[:-1],
            turnover=turn[:-1],short=short,gross_exposure=exposure,missed=missed,locked=locked,flagged=flagged)
        attr=np.stack([np.bincount(self.origin,a*g,minlength=k)*1e4/n for g in [self.v-1,self.hedge]])
        np.testing.assert_allclose(attr.sum(1),[raw.mean(),hedge.mean()],atol=1e-7)
        return data,attr
    def horizon(self,w):
        n=self.n-self.h+1
        return np.stack([np.bincount(self.t,w*g,minlength=self.n)[:n]*1e4 for g in [self.v-1,self.hedge]])
def series(data,hedge):
    fee=data['stockfee']+hedge*data['indexfee']
    gross=data['raw']+hedge*data['hedge']
    return gross,fee,gross-fee

def concentration(amount):
    pos=np.maximum(amount,0);neg=np.maximum(-amount,0)
    ab=np.abs(amount)
    order=np.argsort(-pos,kind='stable')
    return dict(total=amount.sum(),positive=pos.sum(),negative=-neg.sum(),
        hhi=((ab/ab.sum())**2).sum(),**{'top'+str(k):pos[order[:k]].sum()/pos.sum() for k in [1,3,5]})

def run(tag,limit=None):
    z,cal,p,codes=inputs(tag,limit)
    info=pd.read_csv(S/'R004/month_end.csv',dtype={'ticker':str})
    names=info[info.d<=cal.signal.iloc[-1]].sort_values('d').groupby('ticker').nm.last().reindex(codes)
    arrays={s:weights(z,s) for s in weightings}
    order=z[['signal','ticker','fullM','fullD','baseM','baseD','bought']].copy()
    for style,wt in arrays.items():
        for j,name in enumerate(strategies):order[style+'_'+name]=wt[:,j]
    if not limit:order.to_csv(D/f'{tag}_orders.csv',index=False)
    months=[];attr=[];summary=[];leave=[];complete=[]
    for h in horizons:
        b=Book(z,cal,p,codes,h)
        for style,wt in arrays.items():
            meta=dict(tag=tag,h=h,style=style)
            entries=[];contrib=[]
            for j,name in enumerate(strategies):
                data,part=b.calculate(wt[:,j])
                entries.append(data);contrib.append(part)
                months.append(pd.DataFrame(dict(**meta,strategy=name,entry=cal.entry,exit=cal.exit,**data)))
                x,y=b.horizon(wt[:,j])
                complete.append(pd.DataFrame(dict(**meta,strategy=name,entry=cal.entry.values[:len(x)],
                             exit=cal.exit.values[h-1:],raw=x,hedged=x+y)))
            if style not in ['ew','vw']:continue
            for hedged,target in enumerate(targets):
                base,high,low=[q[0]+hedged*q[1] for q in contrib]
                key={**meta,'target':target}
                amounts=dict(mom=base,high=high,add=high-base,interaction=high-low)
                attr.append(pd.DataFrame(dict(**key,ticker=codes,name=names.values,**amounts)))
                for kind,val in amounts.items():
                    summary.append(dict(**key,kind=kind,**concentration(val)))
                ranked=codes[np.argsort(-(high-base),kind='stable')]
                for cut in [1,3,5]:
                    exc=ranked[:cut]
                    alt=weights(z,style,exc,2)
                    m1,m2=[series(b.calculate(alt[:,j])[0],hedged)[2] for j in range(2)]
                    leave.append(dict(**key,cut=cut,removed=' '.join(exc),mom=m1.mean(),high=m2.mean(),add=(m2-m1).mean(),
                        delta_sr=np.sqrt(12)*(m2.mean()/m2.std(ddof=1)-m1.mean()/m1.std(ddof=1))))
        print(tag,h,'OK',flush=True)
    return [pd.concat(months),pd.concat(complete),pd.concat(attr),pd.DataFrame(summary),pd.DataFrame(leave)]
if __name__=='__main__':
    import sys
    if '--smoke' in sys.argv:run('observed',13)
    else:
        out=[run(tag) for tag in tags]
        for name,parts in zip(['monthly','complete','stocks','concentration','exclusions'],zip(*out)):
            f=pd.concat(parts,ignore_index=True)
            if name=='stocks':f=f[(f[['mom','high','add','interaction']].abs()>1e-12).any(axis=1)]
            if name in ['monthly','complete']:
                f=f[(f['style']!='industry')|(f.entry>='2016-05-01')]
            f.to_csv((D if name in ['monthly','complete'] else R)/f'{name}.csv',index=False)
