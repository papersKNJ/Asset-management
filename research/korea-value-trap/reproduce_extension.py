"""Offline R001–R021 extension. Requires the preserved 1st and recovery runs."""
from pathlib import Path
import os,sys,json,csv,hashlib,subprocess
base=Path(__file__).resolve().parent
os.chdir(base)
d=Path('runs/extension')
raw=d/'raw'
log=d/'reproduction.txt'
def sha(path):
    with open(path,'rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def record(msg):
    with log.open('a',encoding='utf8') as h:h.write(msg+'\n')
    print(msg,flush=True)
log.write_text(sys.version+'\n',encoding='utf8')
for dirname,manifest,folder in [('runs','data_manifest.csv','data/raw'),('runs/recovery','runs/recovery/data_manifest.csv','runs/recovery/raw')]:
    versions=json.loads((Path(dirname)/'versions.json').read_text('utf8'))
    for name,value in versions.items():
        if name==manifest or name.startswith(('runs/recovery/tables/','data/processed/')):
            assert sha(name)==value,name
    with open(manifest,encoding='utf-8-sig') as h:items=list(csv.DictReader(h))
    for row in items:
        assert sha(Path(folder)/row['file'])==row['sha256'],row['file']
    record(f'{folder} checked {len(items)}')
rows=[]
uses=dict(annual='KIND 정기공시 시각과 정정',viewer='최초 본문 및 탐색',sector='KRX 당시 업종',delist='KRX 상폐일 및 사유',cash='주식교환 대가',cert='증서 시장가격',events='교환 조건',spin='분할 배정',rights='권리 조건',hf='DART 기업행위·배당 교차검증 및 탐색')
for f in sorted(raw.rglob('*.source')):
    row=json.loads(f.read_text('utf8'))
    path=row['file']
    assert f.with_suffix('')==raw/path and sha(raw/path)==row['sha256'],path
    assert not any(k in row['url'].lower() for k in ['dataguide','fnguide'])
    rows.append([path,row['url'],row['utc'],row['sha256'],uses.get(path.split('/')[0],'탐색용'),json.dumps(row['post'],ensure_ascii=False)])
assert len(rows)==sum(f.is_file() and f.suffix!='.source' for f in raw.rglob('*'))
manifest=d/'data_manifest.csv'
with manifest.open('w',encoding='utf-8-sig',newline='') as h:
    c=csv.writer(h)
    c.writerow(['file','url','utc','sha256','use','post'])
    c.writerows(rows)
record(f'Extension verified {len(rows)}')
def run(args):
    p=subprocess.run([sys.executable,'-X','utf8',*args],capture_output=True,encoding='utf8')
    record(' '.join(args)+' exit='+str(p.returncode))
    with log.open('a',encoding='utf8') as h:h.write(p.stdout+p.stderr+'\n')
    if p.returncode:raise RuntimeError((p.stdout+p.stderr)[-900:])
for mod in ['registry','panel','recover','tr','stress','analysis','diagnostics']:run(['src/v3'+mod+'.py'])
run(['-m','unittest','discover','-s','tests','-v'])
tables=sorted((d/'tables').glob('*.csv'))
files=[Path(__file__).relative_to(base),manifest,d/'DESIGN.md',Path('requirements.txt'),*sorted(Path('src').glob('*.py')),*sorted(Path('tests').glob('*.py')),*tables]
(d/'versions.json').write_text(json.dumps({f.as_posix():sha(f) for f in files},indent=2),encoding='utf8')
record(f'Done. Tables {len(tables)}')
