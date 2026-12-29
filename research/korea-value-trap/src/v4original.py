from v4base import *
import v3first
v3first.INPUT=INPUT
def collect(limit):
    a=tab('candidates',V3,converters={'kind':str})
    ids=tab('legs',V3,converters={'kind':str,'kind_prior':str,'kind_annual':str}).query('not valid')
    used=set(ids.kind)|set(ids.kind_prior)|set(ids.kind_annual)
    a=a[a.kind.isin(used)&~a.kind.isin(tab('versions_linked',V3).kind.astype(str))].copy()
    a['priority']=np.where(a.date.ge('20250101'),0,1)
    a['rank']=a.groupby('priority').cumcount()
    a['seq']=a['rank']*2+a.priority
    for i,no in enumerate(a.sort_values('seq').kind.head(limit)):
        try:
            print(i,no,v3first.report(no),flush=True)
            time.sleep(1)
        except Exception as e:
            print(str(e)[:90],flush=True)
            if getattr(e,'code',0) in (403,429):break
if __name__=='__main__':collect(int(sys.argv[1]))
