"""Read-only R004 comparator. Put future strategy outputs in a new directory."""
import argparse
from pathlib import Path
import pandas as pd
from .r001 import sha
from .r002 import save
from .r004 import matched_table, SCENARIOS
from .r004_match import evaluate


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--scenario",choices=SCENARIOS,required=True)
    spec=ap.add_mutually_exclusive_group(required=True)
    spec.add_argument("--down",type=float,help="target downside capture in %")
    spec.add_argument("--candidate",type=Path,help="134-row CSV, decimal net ret, YYYY-MM-DD base/expiry")
    ap.add_argument("--out",type=Path,help="new output directory for candidate results")
    args=ap.parse_args()
    a=pd.read_csv("runs/R004/scenarios.csv")
    panel=a[a.scenario==args.scenario].reset_index(drop=True)
    if args.down is not None:
        print(matched_table(panel,[args.down]).round(6).to_string(index=False))
        return
    if not args.out:
        ap.error("--candidate requires --out")
    candidate=pd.read_csv(args.candidate)
    if "scenario" not in candidate or not candidate.scenario.eq(args.scenario).all():
        ap.error("scenario column must match the static comparator")
    point,ci,history=evaluate(panel,candidate)
    args.out.mkdir(exist_ok=False,parents=True)
    for name,b in [("comparison",point),("paired_intervals",ci),("matched_cycles",history)]:
        b.insert(0,"scenario",args.scenario)
        save(b,args.out,name)
    refs=[args.candidate,Path("runs/R004/scenarios.csv"),Path(__file__),Path(__file__).with_name("r004_match.py")]
    (args.out/"inputs.sha256").write_text("".join(sha(f)+"  "+f.name+"\n" for f in refs),encoding="utf8")
    valid=ci.query("metric=='G_pp' and block==6").iloc[0]
    print(point[["policy_up","policy_down","q_pct","up","G_pp","extra_es_bp","best_up"]].to_string(index=False))
    if not point.q_pct.notna().all() or valid.invalid_pct>5:
        print("Same-D comparison unavailable or unstable. Do not infer superiority.")


if __name__=="__main__":
    main()
