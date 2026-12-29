from v3krx import *
def get():
    cert=read(OUT/'certificates.csv')
    ex=read(OUT/'exceptions.csv')
    t=ex[ex.RGT_RACD.str.contains('101',na=False)].drop_duplicates(['id','d'])
    for r in t.itertuples():
        dates=cert[cert.ISU_CD.str.startswith(r.id)].LIST_DD.str.replace('/','')
        dates=dates[(dates>r.d)&(dates<=(pd.Timestamp(r.d)+pd.Timedelta(days=90)).strftime('%Y%m%d'))]
        if len(dates)!=1:continue
        d=dates.iloc[0]
        z=request('cert/'+d+'.json','standard/MDCSTAT03301',dict(mktId='ALL',trdDd=d,share='1',money='1',csvxls_isNo='false'))
        print(d,str(z)[:255],flush=True)
if __name__=='__main__':
    op.open(ref,timeout=30).read()
    get()
