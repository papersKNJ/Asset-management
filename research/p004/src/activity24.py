"""Frozen signal cohorts, not transaction-level investor flows."""
from data24 import ROOT,R,D,S,duckdb,read,pd,np,sa,sk,same
import re,hashlib
def utilisation(tickers,ends):
    vals=[];log=[]
    for code in sorted(tickers):
        f=ROOT/'data/raw'/('R001' if code in [sa,sk] else 'R004/naver')/(code+'.txt')
        if not f.exists():continue
        raw=f.read_bytes()
        log.append([code,f.relative_to(ROOT).as_posix(),hashlib.sha256(raw).hexdigest()])
        for day,row in re.findall(r'\["(20\d{6})",([^\]]*)\]',raw.decode('utf8',errors='replace')):
            if day not in ends:continue
            cols=row.split(',')
            if len(cols)!=6 or not cols[-1].strip():continue
            v=float(cols[-1].strip())
            if 0<=v<=100:vals.append([day,code,v])
    pd.DataFrame(log,columns=['ticker','file','sha']).to_csv(R/'source_files.csv',index=False)
    return pd.DataFrame(vals,columns=['day','ticker','util']).pivot(index='day',columns='ticker',values='util')
def main():
    w=read(D/'weights.csv')
    dates=pd.read_csv(S/'R023/cap_weights.csv').date.unique()
    ends=[d.replace('-','') for d in dates if d>='2017-01-01']
    codes=sorted(set(w.ticker))
    f=utilisation(codes,set(ends)).reindex(index=ends,columns=codes)
    z=duckdb.sql(f"""select ticker,strftime(d,'%Y%m%d') as day,amt,case when cap_ok then cap end as cap
                    from '{S.as_posix()}/R004/daily.parquet' where d between '2017-01-01' and '2025-12-31' """).df()
    z['ym']=z.day.str[:6].astype(int)
    a=z.groupby(['ym','ticker']).amt.sum(min_count=1).unstack().reindex(columns=codes)
    cap=z.pivot(index='day',columns='ticker',values='cap').reindex(index=ends,columns=codes)
    f.index=cap.index=[int(v[:6]) for v in ends]
    assert a.index.equals(f.index)
    inputs=pd.concat([x.stack().rename(name) for x,name in [(a,'amt'),(cap,'cap'),(f,'util')]],axis=1)
    inputs.index.names=['ym','ticker']
    inputs.to_csv(D/'activity_input.csv')
    rows=[]
    for ym,g in w.groupby('ym'):
        g=g[~g.ticker.isin([sa,sk])]
        tick=g.ticker
        ix=a.index.get_loc(ym)
        sign=np.where(g.group_id==5,1,np.where(g.group_id==1,-1,0))
        for h in [-1,0,1,3,6,12]:
            if ix+h>=len(a):continue
            j=ix+h
            # h>=1 changes from shock month. h=0 is shock-month change, h=-1 is pre-shock level.
            b=ix if h>0 else ix-1
            row=[ym,h,a.index[j],len(g)]
            for mat,name in [(a,'turn'),(cap,'cap'),(f,'util')]:
                df=mat.iloc[[b,j]][tick].to_numpy(dtype=float,na_value=np.nan)
                ok=np.isfinite(df).all(axis=0)
                n1=(ok&(sign<0)).sum();n5=(ok&(sign>0)).sum()
                assert n1>=20 and n5>=20,(ym,h,name,n1,n5)
                if name=='util':
                    high=df[:,ok&(sign>0)].mean(axis=1)
                    low=df[:,ok&(sign<0)].mean(axis=1)
                else:
                    den=df[:,ok].sum(axis=1)
                    high=100*df[:,ok&(sign>0)].sum(axis=1)/den
                    low=100*df[:,ok&(sign<0)].sum(axis=1)/den
                row.extend([ok.sum(),n1,n5,high[-1],low[-1],high[-1]-low[-1],high[-1]-high[0]-low[-1]+low[0]])
            rows.append(row)
    columns=['ym','h','end','members']+[v+'_'+k for v in ['turn','cap','util'] for k in ['n','n1','n5','q5','q1','gap','change']]
    m=pd.DataFrame(rows,columns=columns)
    m.to_csv(D/'activity.csv',index=False)
    print('stocks',len(codes),'min counts',m.filter(regex='_n[15]$').min().to_dict())
    print(m.query('h==6').filter(regex='_change$').describe().round(3))
if __name__=='__main__':main()
