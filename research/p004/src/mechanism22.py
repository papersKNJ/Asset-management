"""Exploratory decomposition after inspecting the VAR. Same-day regressions only."""
from hedge22 import R,D,read,holm,same,np,pd,slope
from economy22 import names,sm
def main():
    rows=[];omit=[];cost=[]
    for s in ['expanded','historical']:
        d=read(D/f'{s}_daily.csv').set_index('date')
        f=read(D/f'{s}_factors.csv').set_index('date')
        d['q1_total']=d.q1+d.late_q1
        d['overlay']=-d.direct252*d.market_pnl
        same(d.q5_raw-d.q1_total,d.raw)
        same(d.raw+d.overlay,d.controlled)
        for state,ii in [('all',d.index),('crash',d.index[d.crash]),('normal',d.index[~d.crash])]:
            for name,x in [('raw',d.raw),('old',-d.hedge),('new',d.overlay),('net',d.controlled)]:
                cost.append([s,state,name,len(ii),x.loc[ii].mean(),x.loc[ii].sum()/d.signal.nunique()])
        for model in ['index','market_pnl']:
            X=f[names[:-1]].copy()
            if model!='index':X['index']=d.market_pnl
            for dep in ['q5_raw','q1_total','raw','overlay','controlled']:
                y=d.loc[f.index,dep]
                res=sm.OLS(y,sm.add_constant(X)).fit(cov_type='HAC',cov_kwds={'maxlags':10,'use_correction':True})
                for factor,adj in zip(X.columns,holm(res.pvalues.iloc[1:])):
                    rows.append([s,model,dep,factor,res.params[factor]*X[factor].std(),res.params[factor],res.pvalues[factor],adj,res.rsquared])
        yr=d.entry.str[:4]
        for year in sorted(yr.unique()):
            h=d.loc[yr!=year]
            z=f.loc[yr.reindex(f.index)!=year]
            # Fixed models, leave out outcome months only; no new forecasting claim.
            fit=sm.OLS(z.pnl,sm.add_constant(z[names[:-1]])).fit()
            omit.append([s,year,h.signal.nunique(),h.controlled.sum()/h.signal.nunique(),slope(h.market_pnl,h.hedged),
                         slope(h.market_pnl,h.controlled),fit.params.middle*z.middle.std(),fit.params.fx*z.fx.std()])
    for data,name,cols in [(rows,'loadings','sample market dep factor one_sd coefficient p adjusted r2'),
                           (omit,'omit','sample year months mean_bp old_beta beta middle fx'),
                           (cost,'account','sample state part days mean_bp monthly')]:
        pd.DataFrame(data,columns=cols.split()).to_csv(R/f'{name}.csv',index=False)
if __name__=='__main__':main()
