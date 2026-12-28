from event11 import *
Y=['raw','hedged']
sides=['down','up','down_minus_up']
def groups(f,k=90,rule='first'):
    mask=(f['rank']>=k/100 if rule=='all' else f['first'+str(k)]).to_numpy().copy()
    mask &= f.side.values!=0
    if rule=='separate':
        end=-1
        for i in np.flatnonzero(mask):
            if i<end:mask[i]=False
            else:end=i+60
    return [np.flatnonzero(mask & (f.side.values==v)) for v in [-1,1]]
def multipliers(n,ids,L):
    start=np.random.default_rng(4001).integers(n,size=(10000,(n+L-1)//L))
    counts=np.zeros((len(start),len(ids)),dtype=np.int16)
    # Count each event in the resampled calendar without allocating full paths.
    for i in range(start.shape[1]):
        counts+=((ids[None,:]-start[:,i,None])%n<min(n-i*L,L))
    return counts
def table(x):
    y=x[:,np.array(H)-1,2:]
    return np.concatenate([y,np.diff(y,axis=1)],axis=1)
def inference(f,x,L,name):
    p=table(x)
    obs=[];reps=[];n=[]
    for ids in groups(f):
        w=multipliers(len(f),ids,L)
        count=w.sum(1)
        den=np.where(count>0,count,np.nan)
        n.append(len(ids))
        obs.append(p[ids].mean(0))
        reps.append(((w.astype(float)@p[ids].reshape(len(ids),-1))/den[:,None]).reshape(-1,13,2))
    obs.append(obs[0]-obs[1]);reps.append(reps[0]-reps[1]);n.append(min(n))
    rows=[]
    for side,b,z,total in zip(sides,obs,reps,n):
        valid=np.isfinite(z[:,0,0]);z=z[valid]
        lo,hi=np.quantile(z,[.025,.975],axis=0)
        pv=(1+(np.abs(z-b)>=np.abs(b)).sum(0))/(1+len(z))
        ok=total>=10 and len(z)>=9900
        for i,h in enumerate(H+H[1:]):
            for j,y in enumerate(Y):
                rows.append([name,L,side,y,'cumulative' if i<7 else 'increment',0 if i<7 else H[i-7],h,
                             b[i,j],lo[i,j],hi[i,j],len(z),ok,pv[i,j] if ok else np.nan])
    a=pd.DataFrame(rows,columns='sample block direction series kind after day mean low high valid eligible p'.split())
    assert len(a)==78
    a['holm']=holm(a.p.fillna(1).to_numpy())
    return a
def calc():
    sums=[];paths=[];sens=[];tests=[];years=[];roster=[]
    for name in ['primary','extension','development','confirmation']:
        tag='observed' if name=='primary' else 'supplemental'
        f=pd.read_csv(D/f'{tag}_signals.csv')
        x=np.load(D/f'{tag}.npy')
        if name in ['development','confirmation']:
            keep=(f.end<='2020-01-02') if name=='development' else (f.entry>='2020-01-02')
            f=f[keep].reset_index(drop=True);x=x[keep]
        print(name,len(f),flush=True)
        for L in [63,126]:
            tests.append(inference(f,x,L,name))
        for k in levels:
            for side,ids,s in zip(sides,groups(f,k),[-1,1]):
                ctrl=np.flatnonzero((f.side==s)&(f['rank']<.9))
                n=len(ids)
                if not n:continue
                a=x[ids];mean=a.mean(0)
                for i in ids:roster.append([name,k,side,*f.iloc[i].tolist()])
                for j in range(60):paths.append([name,k,side,n,j+1,*mean[j]])
                for h in H:
                    for j,leg in enumerate(Y,2):
                        y=a[:,h-1,j]
                        z=x[ctrl,h-1,j]
                        adverse=np.minimum(0,a[:,:h,j].min(1))
                        # Empirical lower 5% mean using fractional weight at cutoff.
                        tail=np.clip(.05*n-np.arange(n),0,1)
                        sums.append([name,k,side,leg,n,h,y.mean(),np.median(y),np.mean(y<0),np.average(np.sort(y),weights=tail),adverse.mean(),adverse.min(),len(z),z.mean(),y.mean()-z.mean()])
                if k==90:
                    for year in sorted(set(f.entry.str[:4])):
                        take=ids[f.entry.str[:4].to_numpy()[ids]!=year]
                        if len(take):
                            for h in H:years.append([name,side,year,len(take),h,*x[take,h-1,2:].mean(0)])
            for rule in ['first','separate','all']:
                for side,ids in zip(sides,groups(f,k,rule)):
                    if len(ids):
                        for h in H:sens.append([name,k,rule,side,len(ids),h,*x[ids,h-1,2:].mean(0)])
    pd.concat(tests).to_csv(R/'tests.csv',index=False)
    for file,rows,cols in [
        ('summary',sums,'sample level direction series n day mean median loss_rate es05 mean_mae worst_mae control_n control_mean gap'),
        ('curves',paths,'sample level direction n day q1 q5 raw hedged'),
        ('overlap',sens,'sample level rule direction n day raw hedged'),
        ('omit_year',years,'sample direction omitted n day raw hedged'),
        ('events',roster,'sample level direction '+' '.join(f.columns))]:
        pd.DataFrame(rows,columns=cols.split()).to_csv(R/(file+'.csv'),index=False)
if __name__=='__main__':calc()

