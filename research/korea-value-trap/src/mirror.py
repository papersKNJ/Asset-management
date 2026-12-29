"""DartLab (CC BY 4.0) public DART mirror, immutable snapshot. Do not load valuations."""
import sys,json,hashlib,datetime as dt
from urllib.request import urlopen
from fetch import RAW,ROOT
sys.path.insert(0,str(ROOT/'.deps'))
import duckdb
REV='bee51ebeacdd809c8a4cf81f95e71f41020c07c8'
def fetch(rel):
    url='https://huggingface.co/datasets/eddmpython/dartlab-data/resolve/'+REV+'/'+rel
    file='dartlab/'+rel
    path=RAW/file
    if not path.exists():
        path.parent.mkdir(exist_ok=True,parents=True)
        with urlopen(url,timeout=90) as r:b=r.read()
        assert b[:4]==b[-4:]==b'PAR1'
        with path.open('xb') as f:f.write(b)
        with (RAW/'mirror.jsonl').open('a',encoding='utf8') as f:
            f.write(json.dumps(dict(file=file,url=url,utc=dt.datetime.now(dt.timezone.utc).isoformat(),sha256=hashlib.sha256(b).hexdigest()))+'\n')
    return path
if __name__=='__main__':
    for rel in sys.argv[1:]:
        try:
            path=fetch(rel)
            t=duckdb.read_parquet(str(path))
            print(rel,t.count("*").fetchall(),t.columns[:36],str(t.limit(1).fetchall())[:480])
        except Exception as e:print(rel,type(e).__name__,getattr(e,'code',''))
