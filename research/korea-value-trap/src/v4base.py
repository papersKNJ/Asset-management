from v3source import *
V3=OUT
VRAW=INPUT
WORK=ROOT/'runs'/'continuation'
OUT=WORK/'tables'
INPUT=WORK/'raw'
for f in (OUT,INPUT):f.mkdir(parents=True,exist_ok=True)
v2fetch.RAW=INPUT
def put(df,name):
    df.to_csv(OUT/(name+'.csv'),index=False,encoding='utf-8-sig')
def tab(name,base=OUT,**kw):return read(base/(name+'.csv'),**kw)
def static(co,key):
    return fetch('kind/'+co+'.htm','https://kind.krx.co.kr/external/'+key+'.htm')
def flat(f):
    return re.sub(r'\s+','',fromstring(f.read_bytes()).text_content())
