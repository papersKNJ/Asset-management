"""Offline reconstruction from the frozen local study and official supplements."""
from pathlib import Path
import os,sys,hashlib,csv,json,subprocess,platform
base=Path(__file__).resolve().parent
os.chdir(base)
d=base/'runs/recovery'
raw=d/'raw'
tables=d/'tables'
def sha(f):
    with open(f,'rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def write(s):
    print(s,flush=True)
    with open(d/'reproduction.txt','a',encoding='utf8') as h:h.write(s+'\n')
(d/'reproduction.txt').write_text(sys.version+'\n',encoding='utf8')
with open('data_manifest.csv',encoding='utf-8-sig') as f:orig=list(csv.DictReader(f))
assert len(orig)==3564
assert all(sha(base/'data/raw'/r['file'])==r['sha256'] for r in orig)
old=json.loads(Path('runs/versions.json').read_text('utf8'))
for name in ['data_manifest.csv',*['data/processed/'+f for f in ['krx.parquet','signal.csv','macro.csv','filings.csv','panel_price.csv','coverage.csv','price_returns.csv']]]:
    assert sha(name)==old[name],name
write('Original files verified '+str(len(orig)))
rows=[]
for f in sorted(raw.rglob('*.source')):
    x=json.loads(f.read_text('utf8'))
    path=x['file']
    assert (raw/path)==f.with_suffix('') and sha(raw/path)==x['sha256']
    group=path.split('/')[0]
    used='탐색과 교차확인 전용'
    if group=='registry':
        used='공시일과 정정 대조' if path.startswith(('registry/2023_A001','registry/2024_A00','registry/2025_A00','registry/2026_A00')) else '불완전 묶음 제외'
    if group=='stock':used='결산일과 보통주·합계'
    if group=='ksd' and '_10000.xml' in path:used='배당 종목과 금액'
    if group=='schedule':used='권리 일정 대조'
    if group=='bonus' or group=='reverse' and 'Details' in path:used='권리 상세 대조'
    assert not any(k in x['url'].lower() for k in ['dataguide','fnguide'])
    rows.append([path,x['url'],x['utc'],x['sha256'],used,json.dumps(x['post'],ensure_ascii=False)])
assert len(rows)==sum(f.is_file() and f.suffix!='.source' for f in raw.rglob('*'))
manifest=d/'data_manifest.csv'
with manifest.open('w',encoding='utf-8-sig',newline='') as f:
    c=csv.writer(f)
    c.writerow(['file','url','utc','sha256','use','post'])
    c.writerows(rows)
write('Supplement verified '+str(len(rows)))
def run(args):
    proc=subprocess.run([sys.executable,'-X','utf8',*args],capture_output=True,encoding='utf8')
    write(' '.join(args)+' exit='+str(proc.returncode))
    with (d/'reproduction.txt').open('a',encoding='utf8') as log:log.write(proc.stdout+proc.stderr+'\n')
    if proc.returncode:raise RuntimeError((proc.stdout+proc.stderr)[-800:])
for mod in ['v2data','repair','validation_v2','r004','execution_v2','compare_v2','followup_v2']:run(['src/'+mod+'.py'])
run(['-m','unittest','discover','-s','tests','-v'])
files=[Path(__file__),manifest,d/'DESIGN.md',base/'requirements.txt',*sorted((base/'src').glob('*.py')),*sorted((base/'tests').glob('*.py')),*sorted(tables.glob('*.csv'))]
(d/'versions.json').write_text(json.dumps({f.relative_to(base).as_posix():sha(f) for f in files},indent=2),encoding='utf8')
write('Done. Tables '+str(len(list(tables.glob('*.csv')))))
