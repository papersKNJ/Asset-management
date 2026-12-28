"""Post-result concentration diagnostics. Dynamic paths from one common design per horizon."""
from data23 import R,D,read,base,deps,np,pd,same
from models23 import std,sm,holm
def main():
    m=read(D/'monthly.csv')
    p=read(D/'cap_weights.csv')
    p['ym']=p.date.str.replace('-','').str[:6].astype(int)
    w=p.pivot(index='ym',columns='ticker',values='weight').fillna(0)
    w=w.rename(columns=str)
    leader=w.mean().idxmax()
    rest=w.drop(columns=leader)
    df=pd.DataFrame({'dhhi':1e4*w.pow(2).sum(axis=1).diff(),'leader':1e4*w[leader].pow(2).diff(),
                     'rest':1e4*rest.pow(2).sum(axis=1).diff(),'ex_leader':1e4*rest.div(rest.sum(axis=1),axis=0).pow(2).sum(axis=1).diff(),
                     'w':w[leader],'leader_code':leader})
    same(df.loc[m.ym,'dhhi'],m.dhhi)
    same(df.dhhi.iloc[1:],(df.leader+df.rest).iloc[1:])
    df.to_csv(R/'concentration.csv')
    m=m.join(df.drop(columns=['dhhi','w','leader_code']),on='ym')
    d=read(D/'daily.csv')
    d['q1_total']=d.q1+d.late_q1
    m=m.join(d.groupby('ym')[['q1_total','q5_raw']].sum(),on='ym')
    m['overlay']=m.controlled-m.raw
    same(m.q5_raw-m.q1_total,m.raw)
    rows=[];years=[];parts=[];blocks=[]
    for dep in deps:
        for h in [3,6]:
            for tag,col,k in [('base','dhhi',1),('simple','dhhi',0),('two','dhhi',2),('only_leader','leader',1),('exclude','ex_leader',1)]:
                x=std(m[[*base[:-1],col,'index',dep]])
                cols=[x.iloc[:,:6]]+[x.shift(i).add_suffix('_'+str(i)) for i in range(1,k+1)]
                X=sm.add_constant(pd.concat(cols,axis=1)).iloc[k:-h]
                if k==0:X=X[['const','dhhi']]
                y=m[dep].rolling(h).sum().shift(-h).loc[X.index]
                fit=sm.OLS(y,X).fit(cov_type='HAC',cov_kwds={'maxlags':h+1,'use_correction':True})
                rows.append([dep,h,tag,len(X),fit.params[col],fit.bse[col],fit.pvalues[col]])
                if tag!='base':continue
                for yr in sorted(set(m.ym//100)):
                    keep=[j for j in X.index if yr not in set(m.ym.iloc[j-k:j+h+1]//100)]
                    years.append([dep,h,yr,len(keep),sm.OLS(y.loc[keep],X.loc[keep]).fit().params[col]])
                for label,keep in [('early',X.index[m.ym.iloc[X.index+h]<202201]),('late',X.index[m.ym.iloc[X.index-k]>=202201])]:
                    fit2=sm.OLS(y.loc[keep],X.loc[keep]).fit()
                    rows.append([dep,h,label,len(keep),fit2.params[col],np.nan,np.nan])
                rng=np.random.default_rng(2300)
                for kk in [6,12]:
                    draws=[]
                    for j in range(3000):
                        ix=((rng.integers(len(X),size=((len(X)+kk-1)//kk,1))+np.arange(kk))%len(X)).ravel()[:len(X)]
                        b,_,rank,_=np.linalg.lstsq(X.values[ix],y.values[ix],rcond=None)
                        assert rank==X.shape[1]
                        draws.append(b[X.columns.get_loc(col)])
                    blocks.append([dep,h,kk,*np.quantile(draws,[.025,.5,.975])])
                for item in ['q5_raw','q1_total','raw','overlay','controlled','middle','index','dhhi','rotation']:
                    vals=np.stack([m[item].shift(-j).loc[X.index] for j in range(1,h+1)],axis=1)
                    paths=np.linalg.lstsq(X.values,vals,rcond=None)[0][X.columns.get_loc(col)]
                    if item==dep:same(paths.sum(),fit.params[col])
                    parts.append([dep,h,item,paths.sum(),*paths,*([np.nan]*(6-h))])
    for dat,fn,names in [(rows,'robust','dep h spec n effect se p'),(years,'omit_windows','dep h year n effect'),
               (parts,'paths','model h component total m1 m2 m3 m4 m5 m6'),(blocks,'block','dep h span low median high')]:
        pd.DataFrame(dat,columns=names.split()).to_csv(R/f'{fn}.csv',index=False)
    lp=read(R/'lp.csv').query("spec=='main' and freq=='month'").copy()
    lp['family_all']=holm(lp.p)
    lp.to_csv(R/'family.csv',index=False)
    print(leader,df.loc[m.ym,['dhhi','leader','ex_leader']].corr().round(3))
if __name__=='__main__':main()
