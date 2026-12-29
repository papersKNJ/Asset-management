"""Reproduce R009 v2 from P002_VaR. Never replace an existing run."""
import argparse
import runpy
import sys
from pathlib import Path

if __name__ == '__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('chain', type=Path)
    ap.add_argument('out', type=Path)
    args=ap.parse_args()
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    if not args.chain.is_file():
        ap.error('Missing options parquet')
    if args.out.parent.resolve()!=Path('runs').resolve():
        ap.error('Output must be a new direct child of runs')
    lib=args.chain.parents[2]/'.venv/Lib/site-packages'
    if lib.is_dir():
        sys.path.append(str(lib))
    import R009_A, R009_v2, supplement
    R009_A.selftest()
    args.out.mkdir(exist_ok=False)
    R009_v2.run(Path('runs'),args.out/'base')
    R009_v2.run(Path('runs'),args.out/'chain',args.chain)
    supplement.run(args.out/'chain',args.out/'tables')
    sys.argv=['audit.py',str(args.chain),str(args.out)]
    runpy.run_path(str(Path(__file__).with_name('audit.py')),run_name='__main__')
