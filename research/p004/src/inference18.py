from sort18 import *
from inference17 import result,adjust
def run():
    c=pd.read_csv(D/'cells.csv');s=pd.read_csv(D/'spreads.csv')
    v=pd.read_csv(D/'industries.csv',dtype={'sector':str})
    daily=[];summary=[];tests=[];yr=[];attr=[]
    for tag in tags:
        sel=lambda a:a[a.observed].copy() if tag=='observed' else a.copy()
        cells=sel(c);sp=sel(s);u=sel(v)
        avg=cells.groupby(['scenario','M','D'],as_index=False).agg(months=('raw','size'),avg_members=('members','mean'),
            min_members=('members','min'),max_members=('members','max'),mean_gross=('gross','mean'),mean_beta=('beta','mean'),raw=('raw','mean'),hedged=('hedged','mean'))
        avg['tag']=tag;summary.append(avg)
        for target in targets:
            a=sp.pivot(index='entry',columns=['scenario','M'],values=target)
            z=pd.DataFrame(index=a.index)
            for scenario in a.columns.get_level_values(0).unique():
                mat=a[scenario].dropna(how='all').dropna(axis=1,how='all').sort_index(axis=1)
                assert mat.notna().all().all()
                z[scenario]=mat.iloc[:,-1]-mat.iloc[:,0]
                for k in mat:
                    tests.append(dict(tag=tag,target=target,scenario=scenario,term='M'+str(k),block=6,
                        family='positive' if scenario=='neutral' else 'aux_positive',**result(mat[k].values,6,True)))
            z['change']=z.neutral-z.paired
            z['selection']=z.paired-z.full
            for scenario in z:
                b=z[scenario].dropna()
                family='main' if scenario=='neutral' else 'paired' if scenario in ['paired','change'] else 'aux_gap'
                for k in [3,6,12]:
                    tests.append(dict(tag=tag,target=target,scenario=scenario,term='G',block=k,family=family,**result(b.values,k)))
                for year in b.index.str[:4].unique():
                    ix=b.index.str[:4]==year
                    yr.append(dict(tag=tag,target=target,scenario=scenario,year=year,n=ix.sum(),only=b[ix].mean(),omit=b[~ix].mean()))
            z['target']=target;z['tag']=tag;daily.append(z.reset_index())
            for name,g in [('all',u),('2025',u[u.entry>='2025']),('ex2025',u[u.entry<'2025'])]:
                cols=[target+'_'+q for q in ['before','after','industry']]
                means=g.groupby('sector')[cols].sum()/g.entry.nunique()
                means.columns=['paired','neutral','removed']
                means['tag']=tag;means['target']=target;means['period']=name
                np.testing.assert_allclose(means.neutral.sum(),z.neutral.reindex(g.entry.unique()).mean(),atol=1e-8)
                attr.append(means.reset_index())
    t=pd.DataFrame(tests)
    t['holm']=np.nan
    idx=t.family.isin(['main','paired','positive'])
    t.loc[idx,'holm']=t[idx].groupby(['tag','family','block']).p.transform(lambda x:adjust(x.values))
    for name,obj in [('matrix',pd.concat(summary)),('gaps',pd.concat(daily)),('tests',t),('years',pd.DataFrame(yr)),('attribution',pd.concat(attr))]:
        obj.to_csv(R/f'{name}.csv',index=False)
    print(t.query("term=='G' and block==6 and scenario in ['full','paired','neutral','change']")[['tag','target','scenario','n','mean','low','high','p','holm']].round(3).to_string(index=False))
if __name__=='__main__':run()
