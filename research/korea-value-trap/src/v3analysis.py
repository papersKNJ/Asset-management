from v3source import *
def exchange_paths(p,x):
    # Final proceeds are available only on delivery. No interim marks or forward-looking inputs.
    exits=read(OUT/'delisting.csv',converters={c:str for c in ['effective','liquid','successor','delisted']})
    events=read(OUT/'event_check.csv')
    audits=[]
    for t in exits[exits.stock_value.gt(0)&exits.effective.str.len().eq(8)].itertuples():
        mon=t.effective[:4]+'-'+t.effective[4:6]
        for i,u in p[(p.id==t.id)&p.mature&(p['T']<t.effective)].iterrows():
            end=(pd.Timestamp(u.month+'-01')+pd.offsets.MonthEnd(12)).strftime('%Y%m%d')
            if t.effective>end:continue
            path=x[x.id.eq(u.id)&x.month.between(u.month,mon,inclusive='left')].sort_values('month')
            link=x[(x.id==u.id)&(x.month==mon)]
            ev=events[((events.id==t.id)&events.month.eq(mon)&events.d.lt(t.effective))|((events.id==t.successor)&events.d.between(t.effective,t.liquid))]
            reason='ok'
            if t.liquid>end or t.liquid<t.effective:reason='timing'
            elif len(link)!=1 or not np.isfinite(link.start.iloc[0]):reason='no entry'
            elif len(path)!=pd.Period(mon,'M').ordinal-pd.Period(u.month,'M').ordinal or not path.ok.all():reason='prior gap'
            elif (ev.unresolved|ev.credit.gt(0)|ev.factor.ne(1)|ev.issue.eq('certificate')).any():reason='overlap'
            val=np.nan
            if reason=='ok':
                val=(1+path.tr).prod()*t.stock_value/link.start.iloc[0]-1
            p.at[i,'stock12']=val
            audits.append([u.spec,u.month,u.id,u['name'],u.value_group,t.effective,t.liquid,end,t.stock_value,reason,val])
    put(pd.DataFrame(audits,columns='spec month id name value_group effective liquid horizon stock_value reason stock12'.split()),'outcome_exchanges')
def outcomes():
    p=read(OUT/'panel.csv').query("spec in ['strict','expanded'] and month<'2026-12'").copy()
    x=read(OUT/'security.csv')
    z=x.pivot(index='month',columns='id',values='tr')
    # No partial path compounding when an event is unknown.
    forward=(1+z).rolling(12,min_periods=12).apply(np.prod,raw=True).shift(-11)-1
    p['stock12']=forward.stack().reindex(pd.MultiIndex.from_frame(p[['month','id']])).to_numpy()
    p['mature']=p.month.le('2025-12')
    assert p.loc[~p.mature,'stock12'].isna().all()
    k=['spec','month','sector']
    exchange_paths(p,x)
    p['weighted']=p.cap*p.stock12
    g=p.groupby(k)
    p['peer12']=((g.weighted.transform('sum')-p.weighted)/(g.cap.transform('sum')-p.cap)).where(g.stock12.transform('count')==g.id.transform('size'))
    f=read(OUT/'versions_linked.csv')
    f=f[(~f.revised)&f.date.le('20261130')].copy()
    f['period']=f.ym//100*4+(f.ym%100)//3
    f=f.drop_duplicates(['id','corp_code','period'],keep=False)
    p['target']=pd.to_datetime(p.end).dt.year*4+pd.to_datetime(p.end).dt.quarter+4
    p['previous']=p.target-4
    p['annual']=((p.target-1)//4)*4
    for t in ['target','previous','annual']:
        fields=['id','corp_code','fs_div']
        a=f[fields+['period','assets','op','date','kind']].rename(columns={'period':t,**{s:s+'_'+t for s in ['assets','op','date','kind']}})
        p=p.merge(a,on=fields+[t],how='left',validate='m:1')
    p['profit4']=np.where(p.target%4==0,p.op_target,p.op_target+p.op_annual-p.op_previous)/((p.assets_target+p.assets_previous)/2)
    p['profit4']=p.profit4.where(p.date_target.gt(p.cutoff)&p.assets_target.gt(0)&p.assets_previous.gt(0))
    p['A']=p.profit4.lt(p.profit).where(p.profit4.notna()).astype(float)
    p['B']=p.stock12.lt(p.peer12).where(p.peer12.notna()).astype(float)
    d=read(OUT/'delisting.csv',converters={'delisted':str})
    p=p.merge(d[['id','delisted','DELIST_RSN_DSC']],on='id',how='left',validate='m:1')
    horizon=(pd.to_datetime(p.month+'-01')+pd.offsets.MonthEnd(12)).dt.strftime('%Y%m%d')
    event=p.delisted.gt(p['T'])&p.delisted.le(horizon)
    p['F']=0.
    p.loc[event,'F']=np.nan
    p.loc[event&p.DELIST_RSN_DSC.str.contains('거절|계속성|자본잠식|부도|파산',na=False),'F']=1.
    p.loc[event&(p.DELIST_RSN_DSC.str.contains('합병|완전자회사',na=False)|p.id.isin(d[d.stock_value.gt(0)].id)),'F']=0.
    p['trap']=np.select([p.F.eq(1)|(p.A.eq(1)&p.B.eq(1)),p.F.eq(0)&(p.A.eq(0)|p.B.eq(0))],[1.,0.],default=np.nan)
    p.loc[~p.mature,['F','trap','A','B']]=np.nan
    p=p[p.value_group.isin(['D','S'])].copy()
    put(p[['spec','month','id','name','sector','value_group','basket','H','end','profit','profit4','date_target','kind_target','stock12','peer12','mature','A','B','F','trap']],'outcomes')
    u=p[p.mature].copy()
    u['AB']=np.where(u.A.isna()|u.B.isna(),'unknown','A'+u.A.fillna(0).astype(int).astype(str)+'B'+u.B.fillna(0).astype(int).astype(str))
    put(pd.crosstab([u.spec,u.value_group],u.AB).reset_index(),'cells')
    for level in ['basket','value_group']:
        t=u.groupby(['spec','month','H',level]).agg(n=('id','size'),A=('A','mean'),A_n=('A','count'),B=('B','mean'),B_n=('B','count'),F=('F','sum'),known=('trap','count'),events=('trap','sum'),rate=('trap','mean')).reset_index()
        t['lower']=t.events/t.n
        t['upper']=(t.events+t.n-t.known)/t.n
        put(t,'outcome_'+level)
    print(t.groupby(['spec','value_group']).agg(n=('n','sum'),known=('known','sum'),A_n=('A_n','sum'),B_n=('B_n','sum'),F=('F','sum'),rate=('rate','mean'),lo=('lower','mean'),hi=('upper','mean')).round(4))
def hac(a,lag=12):
    n=a.count()
    u=(a-a.mean()).fillna(0).to_numpy()
    sv=u@u+sum(2*(1-i/(lag+1))*u[i:]@u[:-i] for i in range(1,lag+1))
    se=np.sqrt(max(sv,0)/n/(n-1))
    return [n,a.mean()*12,(a.mean()-1.96*se)*12,(a.mean()+1.96*se)*12]
def inference():
    v=read(OUT/'execution.csv')
    r=read(OUT/'returns.csv').query("basis=='tr'")
    rows=[];blocks=[];hits=[]
    for (spec,bp),x in v.groupby(['spec','bp']):
        frame=r[r.spec.eq(spec)].set_index('month')
        g=x.pivot(index='month',columns='policy',values='ret').reindex(frame.index)
        anchors=x[x.policy.eq('P3')].set_index('month').anchor
        q=g.P3-g.P2
        target=(frame['P3'+('_'+str(bp) if bp else '')]-frame['P2'+('_'+str(bp) if bp else '')])
        target=target.where(~target.index.isin(anchors.unique()),frame.P3-frame.P2)
        for a,b in g.groupby(anchors):
            blocks.append([spec,bp,a,b.index[-1],len(b),frame.loc[b.index,'H'].sum(),*(np.prod(1+b[k])-1 for k in ['P0','P2','P3'])])
        for name,keep in [('segments',g.P2.notna()),('continuing',g.P2.notna()&~g.index.isin(anchors.unique())),('pre2026',g.P2.notna()&(g.index<'2026-01')),('exclude2020_21',g.P2.notna()&~g.index.str[:4].isin(['2020','2021']))]:
            y=q.where(keep)
            rows.append([spec,bp,name,frame.H[keep].sum(),*hac(y),12*target[keep].mean(),12*(g.P2-g.P0)[keep].mean()])
        if bp==10:
            h=frame[['H','P2','P3','P2_10','P3_10']].copy()
            h['target32']=target
            h['sim32']=q
            h['gap']=q-target
            h['spec']=spec
            h['anchor']=anchors
            hits.append(h.reset_index())
    z=pd.DataFrame(rows,columns='spec bp sample H1 n scaled12 lo hi target_same_months p20'.split())
    put(z,'stress_test')
    put(pd.concat(hits),'matched')
    put(pd.DataFrame(blocks,columns='spec bp start end n H1 P0 P2 P3'.split()),'execution_windows')
    print(z[z.bp==10].round(5).to_string(index=False))
    # Snapshot quality and use of terminal proceeds in a holding interval.
    h=read(OUT/'held.csv')
    d=read(OUT/'delisting.csv',converters={'delisted':str})
    a=h.merge(d[['id','delisted','basis','effective','stock_value','stated_cash']],on='id',how='inner')
    a['during']=a.delisted.gt(a['T'])&a.delisted.le(a.d)
    a['exchange_inside']=a.effective.astype('Int64').astype(str).gt(a['T'])&a.effective.astype('Int64').astype(str).le(a.d)
    put(a[['spec','month','id','name','T','d','effective','delisted','during','exchange_inside','basis','stock_value','stated_cash']],'held_exits')
    print('during',a.during.sum(),a.exchange_inside.sum())
if __name__=='__main__':
    inference()
    outcomes()
