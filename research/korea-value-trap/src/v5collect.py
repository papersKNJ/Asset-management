from v5base import *
def jobs():
    for co,day in [('004710','20190524'),('000040','20200213'),('005950','20200624'),('025620','20210621'),('005010','20221020'),('011170','20221214'),('003060','20240513'),('034220','20240125')]:
        yield co,pd.Timestamp(day)-pd.Timedelta(days=39),pd.Timestamp(day)+pd.offsets.MonthEnd(0)
    d=tab('delisting',PRE).query('basis=="unknown"')
    for t in d.itertuples():
        if t.id in ['008000','002250','027390','417310'] or ('존속기간' in t.DELIST_RSN_DSC and not t.id.endswith('0')):
            end=pd.Timestamp(str(t.delisted))
            yield t.id,end-pd.Timedelta(days=96 if t.id.endswith('0') else 27),end
def index():
    rows=[]
    for co,a,b in jobs():
        for d,c,no,t in entries(kindlist('A'+co[:5]+'0',a.strftime('%Y-%m-%d'),b.strftime('%Y-%m-%d'),co[:5]+'0')):
            if re.search('유상증자|발행가|권리락|증권신고서|신주인수권증서|전환|상장폐지|추가상장|합병등종료|주식교환|회사합병|투자설명서|종류주식',t):
                rows.append([co,d,c,no,t])
        print(co,len(rows),flush=True)
        time.sleep(.65)
    put(pd.DataFrame(rows,columns='id date corp kind title'.split()),'disclosures')
if __name__=='__main__':index()
