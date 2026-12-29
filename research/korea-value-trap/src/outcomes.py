"""Separate, retrospective diagnostic. Do not import outcomes into portfolio formation."""
from study import *
def run():
    x=pd.read_csv(OUT/'panel_price.csv',low_memory=False,dtype={'id':str,'T':str,'corp_code':str,'cutoff':str})
    x=x[(x.spec=='pool')&x.value_group.isin(['D','S'])].copy()
    a=pd.read_csv(OUT/'accounts.csv',dtype={'id':str,'corp_code':str,'available_after':str})
    keys=['id','corp_code','year','q','fs_div']
    a.year-=1
    y=x.merge(a[keys+['profit','available_after']].rename(columns={'profit':'newprofit','available_after':'outcome_version'}),on=keys,how='left',validate='m:1')
    px=db.sql("select d,id,price/(price-diff) gross from 'data/processed/krx.parquet' order by d").df().pivot(index='d',columns='id',values='gross')
    out=[]
    for m,g in y.groupby('month'):
        g=g.copy()
        t=g['T'].iloc[0]
        stop=(pd.Period(m,freq='M')+11).strftime('%Y%m')
        g['mature']=stop<='202611'
        g['fwd']=np.nan
        if stop<='202611':
            period=px[(px.index>t)&(px.index.str[:6]<=stop)]
            g['fwd']=g.id.map(period.prod(min_count=len(period))-1)
        out.append(g)
    z=pd.concat(out)
    z['delta_profit']=z.newprofit-z.profit
    z['A']=(z.delta_profit<0).where(z.delta_profit.notna()).astype(float)
    z['up']=(z.fwd>0).where(z.fwd.notna()).astype(float)
    save(z[['month','id','corp_code','value_group','basket','H','end','profit','newprofit','outcome_version','delta_profit','A','fwd','mature','up']],'outcomes_price')
    r=z[z.mature].copy()
    r['cell']=np.where(r.A.isna()|r.up.isna(),'unknown',np.where(r.A==1,'worse','stable')+np.where(r.up==1,'_up','_flat_down'))
    cross=pd.crosstab(r.value_group,r.cell).reset_index()
    print(cross)
    save(cross,'outcome_cells')
    buckets=[]
    for field in ['value_group','basket']:
        t=r[r[field].notna()]
        s=t.groupby(['month','H',field]).agg(n=('id','size'),known=('A','count'),events=('A','sum'),A=('A','mean'),fwd=('fwd','mean'),observed=('fwd','count')).reset_index().rename(columns={field:'group'})
        s['lower']=s.events/s.n
        s['upper']=(s.events+s.n-s.known)/s.n
        buckets.append(s)
    c=pd.concat(buckets)
    save(c,'maturity')
    print(c.groupby('group').agg(n=('n','sum'),known=('known','sum'),A=('A','mean'),lo=('lower','mean'),hi=('upper','mean'),observed=('observed','sum'),fwd=('fwd','mean')))
    b=c.pivot(index=['month','H'],columns='group',values='A')
    b['D-S']=b.D-b.S
    b['DID']=b.DW-b.DR-(b.SW-b.SR)
    print(b[['D-S','DID']].groupby('H').agg(['size','mean']))
    print(b[['D-S','DID']].mean())
    save(b.reset_index(),'profit_gaps')
if __name__=='__main__':run()
