"""Post-hoc support diagnostics and P004 evidence cross-check."""
from models24 import R,D,B,np,pd,read,same,design,result,sm,sa,sk,ROOT
def check():
    p=read(B/'cap_weights.csv')
    p['ym']=p.date.str[:7].str.replace('-','').astype(int)
    v=p.pivot(index='ym',columns='ticker',values='cap')
    a=read(D/'activity_input.csv').pivot(index='ym',columns='ticker',values='amt')
    m=read(D/'analysis.csv').set_index('ym')
    b=v.drop(columns=[sa,sk])
    for date in m.index:
        cur=b.index.get_loc(date)
        x=b.iloc[[cur-1,cur]].dropna(axis=1)
        h=(x.div(x.sum(axis=1),axis=0)**2).sum(axis=1)*10000
        m.loc[date,'continuing']=h.iloc[1]-h.iloc[0]
        for name,cap in [('large',v),('otherlarge',b)]:
            names=cap.iloc[cur-1].dropna().index.intersection(a.columns)
            first=cap.iloc[cur-1][names].nlargest(5).index
            tr=a.loc[v.index[[cur-1,cur]],names].dropna(axis=1)
            assert len(tr.columns)>175 and len(first.intersection(tr.columns))==5
            share=100*tr[first].sum(axis=1)/tr.sum(axis=1)
            m.loc[date,name]=share.iloc[-1]-share.iloc[0]
    m[['large','otherlarge','continuing']].to_csv(D/'alternative.csv')
    tab=[];omit=[];sg=[]
    flow=read(D/'activity.csv').query("h==6").set_index('ym')
    for shock in ['all_hhi','ex_sa_hhi','ex_sk_hhi','both_hhi','continuing','large','otherlarge','all_samsung','all_hynix']:
        for item in ['neutral_raw','neutral_controlled','turn','cap','util']:
            X=design(m,shock,item)
            y=m[item].rolling(6).sum().shift(-6) if '_' in item else flow[item+'_change'].reindex(m.index)
            ok=y.notna()&X.notna().all(axis=1)
            params=result(X,y,shock,6)
            tab.append([shock,item,*params,m[shock].std(),m.loc[ok,shock].std(),params[1]*m.loc[ok,shock].std()/m[shock].std()])
            if item=='neutral_controlled' and shock in ['both_hhi','all_hhi']:
                for yr in sorted(set(m.index//100)):
                    good=[m.index[j] for j in range(1,len(m)-6) if yr not in set(m.index[j-1:j+7]//100)]
                    omit.append([shock,yr,len(good),sm.OLS(y.loc[good],X.loc[good]).fit().params[shock]])
    pd.DataFrame(tab,columns='shock target n effect se low high p std_full std_fit scaled_fit'.split()).to_csv(R/'sensitivity.csv',index=False)
    pd.DataFrame(omit,columns=['shock','year','n','effect']).to_csv(R/'omit.csv',index=False)
    for dep in ['raw','controlled']:
        y=m[['both_hhi','turn','index','neutral_'+dep]].values
        x=np.column_stack([np.ones(len(y)-1),y[:-1]])
        z=np.column_stack([x,x*(x[:,1]>0)[:,None]])
        for lag in [2,4,6,12]:
            fit=sm.OLS(y[1:,-1],z).fit(cov_type='HAC',cov_kwds={'maxlags':lag,'use_correction':True})
            wald=fit.wald_test(np.eye(10)[6:],scalar=True,use_f=False)
            for j,col in enumerate(['constant','hhi','turn','index','own']):
                sg.append([dep,lag,col,fit.params[5+j],fit.pvalues[5+j],wald.pvalue])
    pd.DataFrame(sg,columns='dep lag term difference p joint'.split()).to_csv(R/'interactions.csv',index=False)
    # Verify the decisions against archived original test outputs, not against narrative text.
    h21=read(ROOT/'runs/R021/holm.csv').query('block==6').set_index('sample')
    h22=read(ROOT/'runs/R022/holm.csv').query('block==6').set_index('sample')
    exp=read(ROOT/'runs/R021/exposure.csv').set_index('sample')
    summary=[]
    for s in ['expanded','historical','confirmation']:
        assert h21.loc[s,['adj1','adj2']].min()>.05 and exp.at[s,'gap']>0
        v=read(ROOT/'runs/R021/tests.csv')
        sub=v[(v['sample']==s)&(v.block==6)].set_index('metric')
        summary.append([s,h21.at[s,'months'],exp.at[s,'gap'],sub.at['raw','estimate'],sub.at['delta','estimate'],h21.at[s,'adj1'],h21.at[s,'adj2']])
    assert h22[['adj1','adj2']].min().min()>.05 and h22.adj13.max()<.05
    pd.DataFrame(summary,columns='sample months realized_gap raw delta adj1 adj2'.split()).to_csv(R/'objective.csv',index=False)
if __name__=='__main__':check()
