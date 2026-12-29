"""Rebuild diagnostics using the frozen local public inputs only."""
from pathlib import Path
import sys,os,json,hashlib,subprocess,csv
BASE=Path(__file__).resolve().parent
os.chdir(BASE)
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
with open('data_manifest.csv',encoding='utf-8-sig') as f:
    rows=list(csv.DictReader(f))
assert len(rows)==3564
assert all(sha(BASE/'data/raw'/r['file'])==r['sha256'] for r in rows)
def run(*args):
    out=subprocess.run([sys.executable,'-X','utf8',*args],capture_output=True,encoding='utf8')
    log='python -X utf8 '+' '.join(args)+'\n'+out.stdout+out.stderr
    print(args,out.returncode,flush=True)
    with open('runs/reproduction.txt','a',encoding='utf8') as h:h.write(log+'\n')
    if out.returncode:raise RuntimeError(log[-1000:])
Path('runs/reproduction.txt').write_text(sys.version+'\n',encoding='utf8')
run('src/signals.py')
run('src/prepare.py','market','finance')
for module in ['audit','study','results','robust','outcomes','capacity','chart']:
    run('src/'+module+'.py')
run('-m','unittest','discover','-s','tests','-v')
files=[Path('reproduce.py'),Path('requirements.txt'),Path('data_manifest.csv'),Path('DESIGN.md'),*Path('src').glob('*.py'),*Path('tests').glob('*.py'),*Path('data/processed').glob('*'),Path('reports/policy.png')]
Path('runs/versions.json').write_text(json.dumps({p.as_posix():sha(p) for p in files},indent=2),encoding='utf8')
