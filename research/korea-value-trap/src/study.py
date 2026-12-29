from prepare import db,days,OUT,RAW,save
from portfolio import *
import re
def sector(s):
    for k,pattern in [('금융','금융|보험|신탁|은행|연금'),('건설','건설|공사업'),('유통','도매|소매|판매|상품 중개'),('운송','운송|운수|해운'),('정보통신','소프트웨어|프로그래밍|출판|자료처리|정보 서비스|방송업|전기 통신|영화'),('제조','제조|가공|건조업|주조업|인쇄|방적|처리업|정제|직조|도축|가스 제조'),('전기공급','전기업|공기조절'),('부동산','부동산'),('전문서비스','연구개발|컨설팅|광고업|엔지니어링')]:
        if re.search(pattern,s):return k
    return ''
def read_data():
    a=pd.read_csv(OUT/'accounts.csv',dtype={k:str for k in ['id','corp_code','available_after','rcept_no','date','rcept_no_prior','rcept_fy']},parse_dates=['end'])
    sig=pd.read_csv(OUT/'signal.csv').set_index('month')
    m=db.sql("select * from 'data/processed/krx.parquet' order by d,id").df()
    ds=m.d.unique().tolist()
    byday=m.groupby('d',sort=False)
    mat={k:m.pivot(index='d',columns='id',values=k) for k in ['price','diff','value','volume','shares']}
    base=mat['price']-mat['diff']
    mat['gross']=mat['price']/base.where(base>0)
    mat['reset']=(base!=mat['price'].shift())&base.notna()&mat['price'].shift().notna()
    mat['adv']=mat['value'].rolling(60,min_periods=60).mean()
    return a,sig,ds,byday,mat
def vintage(cut):
    fs=[p for p in (RAW/'dartlab/metadata/corpListVintage').glob('*.parquet') if p.stem[-8:]<cut]
    if not fs:return None
    f=max(fs)
    q=db.read_parquet(str(f)).df()
    q=q[q.시장구분=='유가'].copy()
    q['sector']=q.업종.fillna('').map(sector)
    q['vintage']=f.stem[-8:]
    return q[['종목코드','업종','sector','vintage','결산월']].rename(columns={'종목코드':'id'})
def build():
    a,sig,ds,byday,mat=read_data()
    targets=[];audit=[]
    ends=[d for i,d in enumerate(ds) if d==ds[-1] or ds[i+1][:6]!=d[:6]]
    for i,t in enumerate(ends):
        if t<'20170501':continue
        j=ds.index(t)
        cut=ds[j-1]
        month=str(pd.Period(t[:6],freq='M')+1)
        h=int(sig.loc[month,'H'])
        stocks=byday.get_group(cut)[['id','name','price','cap','volume','shares']].copy()
        stocks['adv']=stocks.id.map(mat['adv'].loc[cut])
        recent=point_in_time(a,cut)
        x=stocks.merge(recent,on='id',validate='1:1')
        cover=len(x)
        # Exclude mismatched share classes and extreme stale share counts.
        y=x[x.ordinary&(x.book>0)&(x.cap>0)&(x.volume>0)&(x.adv>0)&(x.price>0)&
            ~x.name.str.contains('스팩|리츠|투자회사|인프라펀드|금융|증권|손해보험|생명보험|은행|캐피탈|화재보험')].copy()
        v=vintage(cut)
        for spec in ['pool','sector']:
            if spec=='sector':
                if v is None:continue
                z=y.merge(v,on='id',validate='1:1')
                z=z[~z.sector.isin(['금융','']) & (z.결산월=='12월')]
            else:z=y.assign(sector='pool',vintage='')
            n=len(z)
            z=z.sort_values(['adv','id']).iloc[n//5:]
            if z.empty or z.groupby('sector').size().max()<20:continue
            w=weights(z,h)
            w['month']=month
            w['T']=t
            w['cutoff']=cut
            w['spec']=spec
            w['H']=h
            w['entry_vol']=w.id.map(mat['volume'].loc[t])
            w['entry_price']=w.id.map(mat['price'].loc[t])
            w['ret']=np.nan
            w['resets']=0
            w['zero_days']=0
            if i+1<len(ends):
                date=ends[i+1]
                r=mat['gross'].loc[ds[j+1]:date]
                rr=r.prod(min_count=len(r))-1
                w['ret']=w.id.map(rr)
                w['resets']=w.id.map(mat['reset'].loc[ds[j+1]:date].sum())
                w['zero_days']=w.id.map(mat['volume'].loc[ds[j+1]:date].eq(0).sum())
                w.loc[w.entry_price.isna(),'ret']=np.nan
            assert (w.available_after<cut).all()
            audit.append(dict(spec=spec,month=month,cutoff=cut,T=t,krx=len(stocks),accounts=cover,pre_adv=n,post_adv=len(z),eligible=len(w),eligible_cap_share=w.cap.sum()/stocks.cap.sum(),sectors=w.sector.nunique(),holdings=(w.w>0).sum(),missing_held=((w.w>0)&w.ret.isna()).sum(),zero_entry=((w.w>0)&(w.entry_vol==0)).sum(),stale_held=((w.w>0)&(w.end<pd.Timestamp(cut)-pd.DateOffset(months=4))).sum()))
            targets.append(w)
    df=pd.concat(targets,ignore_index=True)
    save(df,'panel_price')
    save(pd.DataFrame(audit),'coverage')
    print(pd.DataFrame(audit).tail(11).to_string(index=False))
    return df
def diagnose(df):
    out=[];orders=[]
    for spec,sub in df.groupby('spec'):
        prev=None
        p=sub[sub.month<'2026-12'].groupby('month').H.first().mean()
        for month,a in sub.groupby('month'):
            h=int(a.H.iloc[0])
            x=a[a.w>0].set_index('id').copy()
            x['M']=x.P0*(1-p)+x.P2*p
            target=x[P+['M']]
            if prev is None:trade=target
            else:trade=target.subtract(prev,fill_value=0)
            if month=='2026-12':
                for pol in P:
                    for code,delta in trade[pol].items():
                        orders.append(dict(spec=spec,month=month,policy=pol,id=code,target=target[pol].get(code,0),pretrade=0 if prev is None else prev[pol].get(code,0),change=delta,notional_krw=delta*1e11))
                continue
            row=dict(spec=spec,month=month,H=h,n=len(x),unresolved=x.ret.isna().sum(),event_count=x.resets.sum(),zero_days=x.zero_days.sum(),restart=int(prev is None))
            if x.ret.isna().any() or not np.isfinite(x.ret).all():
                prev=None
                out.append(row)
                continue
            b=(x.ret*x.w).groupby(x.basket).sum().reindex(B)
            calc,err=arithmetic(b,h)
            r=target.T@x.ret
            err=max(err,abs(r[P]-calc).max())
            assert err<1e-10
            row.update(b.to_dict())
            row.update(r.to_dict())
            row.update(err=err,QD=b.DR-b.DW,QS=b.SR-b.SW,eligible=(a.ret@a.eligible_w))
            for pol in target:
                row[pol+'_turn']=trade[pol].abs().sum()
                row[pol+'_max']=target[pol].max()
                for bp in [10,30]:
                    row[f'{pol}_{bp}']=r[pol]-bp*.0001*row[pol+'_turn']
            prev=target.mul(1+x.ret,axis=0).div(1+r,axis=1)
            assert np.allclose(prev.sum(),1)
            out.append(row)
    save(pd.DataFrame(orders),'model_changes')
    keep=['spec','month','T','cutoff','id','name','corp_code','sector','rcept_no','end','available_after','adv','cap','book','profit','bm','basket','w','H']+P
    save(df[(df.w>0)&(df.month=='2026-12')][keep],'model_targets')
    z=pd.DataFrame(out)
    save(z,'price_returns')
    print(z.groupby(['spec','H']).agg({'month':'size','P3':'count','unresolved':'sum','err':'max','QD':'mean','QS':'mean','P2':'mean'}))
    print(z[z.unresolved>0][['month','unresolved']])
if __name__=='__main__':diagnose(build())
