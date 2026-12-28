import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
from test7 import ROOT,S,np,pd,verify
R=ROOT/'runs/R009'
D=S/'R009'
names=['normal_bp','hit_excess_pp','crash_loss_bp','severity_bp','concentration_pp']
def build(tag):
    p,l,m,d=verify(tag)
    b=p.groupby(['signal','group_id']).beta.mean().unstack()
    d=d.copy()
    d['entry']=d.signal.map(m.set_index('signal').entry)
    d['year']=d.entry.str[:4]
    d['a']=d.signal.map(b[5]-b[1])
    d['b5']=d.signal.map(b[5])
    d['prev']=d.groupby('signal').date.shift().fillna(d.entry)
    rates=pd.read_csv(ROOT/'data/raw/R009/bok.csv')
    i=np.searchsorted(rates.date,d.prev)-1
    assert i.min()>=0
    d['source_date']=rates.date.values[i]
    d['rate']=rates.pct.values[i]/100
    d['cash']=d.rate*(pd.to_datetime(d.date)-pd.to_datetime(d.prev)).dt.days/365
    def change(r):
        v=(1+r).groupby(d.signal).cumprod()
        return (v-v.groupby(d.signal).shift(fill_value=1))*10000
    d['market_change']=change(d.market)
    prem=d.market_change-change(d.cash)
    d['raw']=change(d.q5)-change(d.q1)
    d['hedged']=d.raw-d.a*prem
    d['zero']=d.raw-d.a*d.market_change
    d['long']=change(d.q5)
    d['long_hedged']=d.long-d.b5*prem
    assert np.allclose(d.raw,d.spread_pnl*10000,atol=1e-8,rtol=0)
    assert np.allclose(d.groupby('signal').hedged.sum()/10000,m.spread.values-(m.market.values-((1+d.cash).groupby(d.signal).prod()-1))*d.groupby('signal').a.first())
    d.to_csv(D/f'{tag}.csv',index=False)
    return d
def crash(d,p=.05):
    c=np.zeros(len(d),bool)
    c[np.argsort(d.market.values,kind='stable')[:int(len(d)*p)]]=True
    return c
def stats(x,c):
    u=x[~c];v=x[c];pos=u[u>0];loss=np.maximum(-x,0)
    return np.array([u.mean(),100*((u>0).mean()-.5),-v.mean(),-v.mean()-pos.mean(),100*(loss[c].sum()/loss.sum()-c.mean())])
def boot(d,k):
    # In sorted daily order, each row gets the multiplicity of its month.
    # Split a repeated boundary day if the tail ends inside its copies.
    g=d.sort_values('market',kind='stable')
    ix=pd.factorize(g.signal,sort=True)[0]
    n=ix.max()+1
    start=np.random.default_rng(4001).integers(n,size=(10000,(n+k-1)//k))
    idx=((start[:,:,None]+np.arange(k))%n).reshape(10000,-1)[:,:n]
    data=[]
    for name in ['raw','hedged']:
        x=g[name].values
        data.extend([x,x>0,np.maximum(x,0),np.maximum(-x,0)])
    data=np.ascontiguousarray(np.array(data).T)
    res=[]
    for batch in np.split(idx,50):
        h=np.zeros((len(batch),n))
        np.add.at(h,(np.arange(len(batch))[:,None],batch),1)
        w=h[:,ix]
        days=w.sum(1)
        nc=np.floor(days*.05)
        wn=days-nc
        wc=np.clip(nc[:,None]-w.cumsum(1)+w,0,w)
        total=w@data
        tail=wc@data
        values=[]
        for j in [0,4]:
            s,b,p,l=(total-tail)[:,j:j+4].T
            loss=-tail[:,j]/nc
            values.append(np.column_stack([s/wn,100*(b/wn-.5),loss,loss-p/b,100*(tail[:,j+3]/total[:,j+3]-nc/days)]))
        res.append(np.stack(values,axis=1))
    out=np.concatenate(res)
    assert np.isfinite(out).all()
    return out
def main():
    a=build('observed');b=build('supplemental')
    summary=[];tests=[];sens=[];annual=[];events=[];holm=[]
    h1=pd.read_csv(ROOT/'runs/R008/results.csv')
    for label,d in [('primary',a),('confirmation',b[b.year>='2020']),('extension',b),('development',b[b.year<'2020'])]:
        d=d.reset_index(drop=True)
        c=crash(d)
        ids=(c & ~np.r_[False,c[:-1]]).cumsum()*c
        clusters=[]
        for i in range(1,ids.max()+1):
            g=d[ids==i]
            clusters.append([label,i,g.date.iloc[0],g.date.iloc[-1],len(g),g.raw.sum(),g.hedged.sum()])
        events.extend(clusters)
        for name in ['raw','hedged','long','long_hedged','zero']:
            x=d[name].values
            u,h,v,s,t=stats(x,c)
            summary.append([label,name,d.signal.nunique(),len(x),c.sum(),ids.max(),d.market[c].max(),u,h+50,-v,v-s,s,t+c.mean()*100,100*(x[c]<0).mean(),x[~c].min(),pd.Series(x).skew(),np.sort(x)[:c.sum()].mean(),x.sum()/d.signal.nunique(),d.a.groupby(d.signal).first().mean()])
            if name not in ('raw','hedged'):continue
            for yr in sorted(set(d.year)):
                keep=(d.year!=yr).values
                annual.append([label,name,yr,x[~keep&~c].sum(),x[~keep&c].sum(),sum(~keep&c)])
                sens.append([label,name,'omit_'+yr,*stats(x[keep],crash(d[keep]))])
            j=min(clusters,key=lambda e:e[5 if name=='raw' else 6])[1]
            keep=ids!=j
            sens.append([label,name,'omit_cluster_'+str(j),*stats(x[keep],c[keep])])
            for p in [.01,.1]:sens.append([label,name,'tail_'+str(p),*stats(x,crash(d,p))])
        for k in [6,3,12]:
            draws=boot(d,k)
            ps=[]
            for i,name in enumerate(['raw','hedged']):
                obs=stats(d[name].values,c)
                for j,key in enumerate(names):
                    z=draws[:,i,j];t=obs[j]
                    p=(1+sum(z-t>=t))/10001
                    ps.append(p)
                    tests.append([label,k,name,key,t,*np.quantile(z,[.025,.975]),p])
            if k==6 and label in ['primary','confirmation']:
                p1=h1[(h1['sample']==label)&(h1.model=='design')&h1.term.isin(['spread','delta'])].p
                assert len(p1)==2
                p=np.array([p1.max(),max(ps)])
                adj=np.maximum(p,min(1,2*p.min()))
                holm.append([label,*p,*adj])
        print(label,'done',flush=True)
    for file,rows,head in [
        ('summary',summary,'sample series months days crashes clusters threshold normal_bp win_pct crash_bp win_bp severity_bp loss_share_pct crash_loss_pct worst_normal_bp skew tail_mean_bp monthly_bp avg_beta_gap'),
        ('tests',tests,'sample block series metric estimate low high p'),
        ('sensitivity',sens,'sample series scenario '+' '.join(names)),
        ('annual',annual,'sample series entry_year normal_sum_bp crash_sum_bp crashes'),
        ('events',events,'sample cluster start end days raw_bp hedged_bp'),
        ('holm',holm,'sample H001 H002 H001_adj H002_adj')]:
        pd.DataFrame(rows,columns=head.split()).to_csv(R/(file+'.csv'),index=False)
if __name__=='__main__':main()
