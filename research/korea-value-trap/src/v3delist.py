from v3krx import *
def history():
    for y in range(2015,2027):
        a,b=f'{y}0101',f'{y}1231' if y!=2026 else '20261228'
        r=request(f'delist/{y}.json','issue/MDCSTAT23801',dict(mktId='ALL',isuCd='ALL',isuCd2='ALL',strtDd=a,endDd=b,share='1',csvxls_isNo='true'))
        print(y,len(r['output']),r['output'][0] if y==2015 else '',flush=True)
if __name__=='__main__':
    op.open(ref,timeout=35).read()
    history()
