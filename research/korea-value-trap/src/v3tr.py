from v3rights import universe
from v3source import *
from portfolio import P,B,arithmetic
from results import estimate
def details():
    s=universe()
    rows=[]
    for f in sorted((INPUT/'rights').glob('*_issuDetailsList*.xml')):
        id,code,record,act=f.stem.split('_')
        for r in et.parse(str(f)).findall('.//result'):
            a={c.tag:c.get('value') for c in r}
            if a['SHOTN_ISIN']!=id or a.get('STK_KACD')!='보통주':continue
            dt1=s[(s.id==id)&(s.code==code)&(s.record==record)]
            if len(dt1)!=1:continue
            if code in ('101','102'):
                d=dt1.iloc[0].d
                ratio=float(a.get('STK_ALOC_RATIO') or 0)/100
            else:
                d=a.get('LIST_DT')
                ratio=float(a.get('STK_FIX_RATIO') or 0)
            rows.append([id,code,d,record,ratio,a.get('ISSU_QTY'),a.get('LIST_DT'),a.get('PERS_FIX_ISSUPRC'),dt1.iloc[0].detail])
    x=pd.DataFrame(rows,columns='id code d record ratio quantity listing subscription detail'.split())
    put(x,'rights')
    return s,x
def resolve(m):
    s,detail=details()
    par=db.read_parquet(str(INPUT/'hf/dart/allFilings/20250312.parquet')).filter("rcept_no='20250312000430'").project("content_raw").fetchall()[0][0]
    assert '액면가감액무상감자' in re.sub(r'\s+','',re.sub('<[^>]+>','',par))
    def verify(day,no,terms):
        body=db.read_parquet(str(INPUT/f'hf/dart/allFilings/{day}.parquet')).filter(f"rcept_no='{no}'").project('content_raw').fetchall()[0][0]
        assert all(a in re.sub(r'\s+','',re.sub('<[^>]*>','',body)) for a in terms)
    verify('20250408','20250408002060',['액면가감액무상감자로감자전/후주식수의변동은없습니다','202,356,634'])
    verify('20200416','20200414002366',['1주당2,975원','대금지급예정일:2020년5월18일','117,401,592'])
    ev=read(OLD/'event_ledger.csv')
    from v3events import certificates,postponed
    div=read(OLD/'ksd_events.csv')
    sales=certificates(m,detail)
    shifted=postponed(s[s.code.eq('103')],div)
    div=div[div.applicable&~div.duplicate].set_index(['id','ex'])
    cal=s[s.code.eq('103')].drop_duplicates(['id','d'],keep=False).set_index(['id','d'])
    # Include formerly listed issuers. A current market flag is never a filter for a historical event.
    extra=s[s.code.isin(['101','102','103'])&~s.detail.str.contains('무배당')].drop_duplicates(['id','d'])
    ext=extra.merge(ev[['id','d']],on=['id','d'],how='left',indicator=True)
    ext=ext[ext._merge.eq('left_only')].merge(m[['id','d','price','diff','name']],on=['id','d'])
    ext['base']=ext.price-ext['diff']
    ext['prev']=ext.base
    ext['cash']=0.
    ext['unresolved']=True
    ext['split']=False
    ext['reset']=False
    ext['RGT_RACD']=ext.code
    ev=pd.concat([ev,ext[ev.columns.intersection(ext.columns)]],ignore_index=True)
    ev=ev[ev.d.between('20170601','20261130')].copy()
    ev['month']=ev.d.str[:4]+'-'+ev.d.str[4:6]
    ev['credit']=ev.cash
    ev['factor']=np.where(ev.split,ev.split_factor,1.)
    ev['issue']=np.where(ev.unresolved,'unresolved','previous_check')
    ev['delivery']=''
    for i,t in ev[ev.unresolved].iterrows():
        k=(t.id,t.d)
        a=detail[(detail.id==t.id)&(detail.d==t.d)]
        ratio=1.;cash=0.;route=[]
        if k in div.index:
            b=div.loc[k]
            if b.kind!='무배당':
                if k not in cal.index or b.record!=cal.loc[k,'record']:continue
                if b.cash_ok and b.cash<t.price*.5:
                    cash=b.cash;route.append('DPS')
                elif b.kind in ['동시배당','주식배당'] and b.stock_pct>0 and pd.notna(b.DELI_DT) and (b.kind=='주식배당' or b.cash>0 and pd.notna(b.paid)):
                    ratio+=b.stock_pct/100
                    cash=b.cash if b.kind=='동시배당' else 0
                    ev.at[i,'delivery']=str(int(b.DELI_DT))
                    route.append('stock_div')
                else:continue
        elif k in cal.index and '무배당' not in cal.loc[k,'detail']:
            if k in shifted and not t.reset:route.append('later_record')
            else:continue
        if k==('007120','20190517') and len(a)==2 and not route:
            q=a.sort_values('code')
            assert q.code.tolist()==['201','205'] and q.ratio.tolist()==[5,.25]
            assert t.previous_shares*5==int(q.iloc[0].quantity) and t.shares==int(q.iloc[1].quantity)
            assert abs(t.previous_shares*1.25-t.shares)<1
            ev.loc[i,['factor','issue','unresolved']]=[1.25,'split_reduction',False]
            continue
        if len(a)>1:continue
        if len(a)==1 and not route and a.iloc[0].code=='205':
            b=a.iloc[0]
            if k==('003620','20250509') and b.ratio==1 and int(b.quantity)==t.shares==202356634:
                ev.loc[i,['issue','unresolved']]=['par_only',False]
                continue
            if k==('095720','20200518') and b.ratio==.875 and int(b.quantity)==t.shares==t.previous_shares*.875:
                ev.loc[i,['factor','credit','delivery','issue','unresolved']]=[.875,.125*2975,t.d,'cash_reduction',False]
                continue
        if '101' in str(t.RGT_RACD):
            if k not in sales.index or len(a)!=1 or route:continue
            trade=sales.loc[k]
            ev.loc[i,['issue','unresolved','delivery']]=['certificate',False,trade.quoted]
            continue
        if not a.empty:
            b=a.iloc[0]
            if b.code=='101' or b.ratio<=0:continue
            if b.code=='102':
                if not b.listing or b.listing<=t.d:continue
                ratio+=b.ratio
                ev.at[i,'delivery']=b.listing
            elif b.code=='205' and t.id=='128820' and t.d=='20250529' and b.ratio==1 and t.shares==t.previous_shares==int(b.quantity):
                ev.loc[i,['issue','unresolved']]=['par_only',False]
                continue
            elif b.code in ['201','202'] or (b.code=='205' and '무상감자' in b.detail):
                if int(b.quantity)!=t.shares:continue
                # Some reductions quote old units per new unit. Require confirmation from both share registers.
                if b.code=='205' and b.ratio>1 and abs(t.previous_shares/t.shares-b.ratio)<1e-5:ratio/=b.ratio
                else:ratio*=b.ratio
            else:continue
            route.append(b.code)
        elif '102' in str(t.RGT_RACD):continue
        if not route or t.prev<=0:continue
        if not (.97<=t.base*ratio/t.prev<=1.03):
            if route==['102']:
                issued=m[(m.id==t.id)&(m.d==b.listing)]
                if len(issued)!=1 or int(issued.iloc[0].shares)-int(t.shares)!=int(b.quantity):continue
            elif route==['205'] and abs(t.previous_shares*ratio-t.shares)<=1:pass
            else:continue
        if t.reset and ratio==1:continue
        ev.loc[i,['factor','credit','issue','unresolved']]=[ratio,cash,'+'.join(route),False]
    ev['adjustment']=(ev.price*ev.factor+ev.credit)/ev.prev/(ev.price/ev.base)
    for i,t in ev[ev.issue.eq('certificate')].iterrows():
        sale=sales.loc[(t.id,t.d)]
        ev.at[i,'adjustment']*=1+sale.proceeds/sale.price
    ev['adjustment']=ev.adjustment.where(~ev.unresolved,1.)
    ev['pays']=ev.credit.gt(0)&~ev.unresolved
    put(ev[['id','d','month','name','price','prev','base','credit','factor','delivery','adjustment','issue','unresolved','RGT_RACD','kind']],'event_check')
    r=read(OLD/'security_month.csv').query("month>='2017-06'")
    rates=ev.groupby(['month','id']).agg(adj=('adjustment','prod'),bad=('unresolved','sum'),cash_n=('pays','sum')).reset_index()
    x=r.merge(rates,on=['month','id'],how='left',validate='1:1')
    x['ok']=x.bad.fillna(0).eq(0)&x.ret_px.notna()&x.start.notna()
    x['tr']=((1+x.ret_px)*x.adj.fillna(1)-1).where(x.ok)
    # An old frozen quote cannot stand for a claim after the exchange takes effect.
    exits=read(OUT/'delisting.csv',converters={'effective':str,'liquid':str,'delisted':str})
    cutoff=exits.effective.where(exits.effective.str.len().eq(8),exits.delisted)
    deadline=x.id.map(dict(zip(exits.id,cutoff)))
    frozen=deadline.notna()&x.month.str.replace('-','').ge(deadline.str[:6])
    put(x[frozen&x.tr.notna()][['id','month','start','end']].assign(effective=deadline),'stale')
    x.loc[frozen,'tr']=np.nan
    x.loc[frozen,'ok']=False
    check=x[x.reconciled.notna()&x.tr.notna()]
    assert (check.tr-check.reconciled).abs().max()<1e-10
    put(x[['id','month','ret_px','tr','ok','cash_n','bad','zero','start','end']],'security')
    return x,ev
def portfolios(x,e,m):
    p=read(OUT/'panel.csv')
    entry=m[['id','d','price','volume']].rename(columns={'d':'T','volume':'entry_vol','price':'entry'})
    end=m[m.d.isin(m.groupby(m.d.str[:6]).d.max())][['id','d','volume']].copy()
    end['month']=end.d.str[:4]+'-'+end.d.str[4:6]
    y=p[(p.month<'2026-12')&(p.w>0)].merge(x[['month','id','ret_px','tr','cash_n','bad','start']],on=['month','id'],how='left',validate='m:1').merge(entry,on=['id','T'],how='left',validate='m:1').merge(end,on=['id','month'],how='left',validate='m:1')
    assert y.entry.eq(y.start).all()
    y['exit_locked']=~y.volume.gt(0)
    y['entry_locked']=~y.entry_vol.gt(0)
    y['missing']=y.tr.isna()
    put(y,'held')
    put(e[e.unresolved].merge(y[['month','id','spec']],on=['month','id']),'exceptions')
    rows=[]
    for spec,t in y.groupby('spec'):
        for basis in ['tr','ret_px']:
            prev=None
            for mon,a in t.groupby('month'):
                a=a.set_index('id')
                h=int(a.H.iloc[0])
                z=dict(spec=spec,basis=basis,month=mon,H=h,n=len(a),locked_in=a.entry_locked.sum(),locked_out=a.exit_locked.sum(),missing=a[basis].isna().sum(),cash=a.cash_n.sum(),restarted=prev is None)
                if a[basis].isna().any():
                    prev=None;rows.append(z);continue
                b=(a[basis]*a.w).groupby(a.basket).sum().reindex(B)
                gross=a[P].T@a[basis]
                expected,err=arithmetic(b,h)
                err=max(err,(gross-expected).abs().max())
                assert err<1e-10
                turn=(a[P] if prev is None else a[P].subtract(prev,fill_value=0)).abs().sum()
                z.update(**gross.to_dict(),**b.to_dict(),error=err)
                for pol in P:
                    z[pol+'_turn']=turn[pol]
                    for cost in [10,30]:z[pol+'_'+str(cost)]=gross[pol]-cost*turn[pol]/10000
                rows.append(z)
                prev=a[P].mul(1+a[basis],axis=0).div(1+gross,axis=1)
    r=pd.DataFrame(rows)
    put(r,'returns')
    runs=[];stats=[]
    for (spec,basis),g in r.groupby(['spec','basis']):
        g=g.reset_index(drop=True)
        assert len(g)==114 and g.month.tolist()==list(map(str,pd.period_range('2017-06','2026-11',freq='M')))
        valid=g.P3.notna()
        a=g[valid]
        print(spec,basis,len(a),a.H.sum(),a.locked_in.sum(),a.locked_out.sum(),(a.P3-a.P2).mean()*1e4)
        for _,v in a.groupby((~valid).cumsum()[valid]):
            runs.append([spec,basis,v.month.min(),v.month.max(),len(v),v.H.sum(),(v.P3-v.P2).mean(),(v.P3_10-v.P2_10).mean()])
        for cost in [0,10,30]:
            u='' if cost==0 else '_'+str(cost)
            for pol,ref in [('P3','P2'),('P2','P0'),('P1','P0'),('P3','P0'),('P5','P0')]:
                diff=g[pol+u]-g[ref+u]
                # Avoid trading into a gap at a fictitious cost. Keep gross observations, require prior valid month for net.
                if cost:diff=diff.where(~g.restarted|g.index.to_series().eq(0))
                for lag in [3,6,12,24]:
                    n=diff.count()
                    z=diff.fillna(0)-valid.astype(float)*0
                    score=(diff-diff.mean()).fillna(0).to_numpy()
                    var=score@score+sum(2*(1-j/(lag+1))*(score[:-j]@score[j:]) for j in range(1,lag+1))
                    se=np.sqrt(max(0,var)/(n*(n-1)))
                    stats.append([spec,basis,cost,pol,ref,lag,n,g[diff.notna()].H.sum(),diff.mean(),12*diff.mean(),12*(diff.mean()-1.96*se),12*(diff.mean()+1.96*se),diff.mean()/se if se else np.nan])
    put(pd.DataFrame(runs,columns='spec basis first last n H1 gross32 net32_start_included'.split()),'windows')
    put(pd.DataFrame(stats,columns='spec basis bp policy reference lag n H1 mean scaled12 lo hi t'.split()),'hac')
if __name__=='__main__':
    m=market()
    x,e=resolve(m)
    portfolios(x,e,m)
