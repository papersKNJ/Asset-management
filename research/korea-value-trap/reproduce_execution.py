"""Offline from pinned runs. No network calls or modifications to prior runs."""
from pathlib import Path
import sys,os,subprocess,hashlib,csv,json
base=Path(__file__).resolve().parent
os.chdir(base)
w=Path('runs/execution')
log=w/'reproduction.txt'
log.write_text(sys.version+'\n',encoding='utf8')
def record(t):
    print(t,flush=True)
    with log.open('a',encoding='utf8') as f:f.write(t+'\n')
def sha(f):
    with open(f,'rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
for parent,raw in [('','data/raw'),('runs/recovery','runs/recovery/raw'),('runs/extension','runs/extension/raw'),('runs/continuation','runs/continuation/raw')]:
    m=Path(parent)/'data_manifest.csv'
    d=Path(parent or 'runs')/'versions.json'
    v=json.loads(d.read_text('utf8'))
    assert sha(m)==v[m.as_posix()]
    with m.open(encoding='utf-8-sig') as h:rows=list(csv.DictReader(h))
    for r in rows:
        assert not any(token in str(r).lower() for token in ['dataguide','fnguide'])
        path=Path(raw)/r['file']
        assert sha(path)==r['sha256'],path
    for path,value in v.items():
        if path.startswith(('runs/recovery/tables/','runs/extension/tables/','data/processed/','src/','runs/continuation/tables/','runs/continuation/long/')):assert sha(path)==value,path
    record(f'{raw} verified {len(rows)}')
rows=[]
for f in sorted((w/'raw').rglob('*.source')):
    data=json.loads(f.read_text('utf8'))
    path=w/'raw'/data['file']
    assert f.with_suffix('')==path and sha(path)==data['sha256']
    kind=data['file'].split('/')[0]
    purpose={'hf':'DART mirror, same receipt consolidated notes','bench':'lookup only, no validated TR series','cert':'KRX certificate quote search','reports':'KIND event evidence and cross-checks','lists':'KIND index discovery','spin':'KSD distribution terms'}[kind]
    rows.append([data['file'],data['url'],data['sha256'],data['utc'],json.dumps(data['post'],ensure_ascii=False),purpose])
assert not any(s in r[1].lower() for r in rows for s in ['dataguide','fnguide'])
manifest=w/'data_manifest.csv'
with manifest.open('w',encoding='utf-8-sig',newline='') as h:
    c=csv.writer(h);c.writerow(['file','url','sha256','utc','post','purpose']);c.writerows(rows)
record('New data verified '+str(len(rows)))
def run(args):
    p=subprocess.run([sys.executable,'-X','utf8',*args],capture_output=True,encoding='utf8',env={**os.environ,'OPENBLAS_NUM_THREADS':'1'})
    record(' '.join(args)+' exit='+str(p.returncode))
    with log.open('a',encoding='utf8') as f:f.write(p.stdout+p.stderr+'\n')
    if p.returncode:raise RuntimeError((p.stdout+p.stderr)[-850:])
for name in ['marks','interest','execution','review']:run(['src/v5'+name+'.py'])
run(['-m','unittest','discover','-s','tests','-v'])
tables=sorted((w/'tables').glob('*.csv'))
files=[Path('reproduce_execution.py'),*Path('src').glob('*.py'),*Path('tests').glob('*.py'),w/'DESIGN.md',manifest,*tables,*sorted((w/'raw').rglob('*.source'))]
(w/'versions.json').write_text(json.dumps({f.as_posix():sha(f) for f in files},indent=2),encoding='utf8')
record(f'Complete {len(tables)} tables')
