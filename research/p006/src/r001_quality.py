"""R001 post-audit sensitivity only. Does not change the registered screen."""
import argparse
from itertools import combinations
from pathlib import Path
import pandas as pd


def flags(base, day, stage, ks, px):
    for low,high in combinations(range(len(ks)),2):
        debit=px[low]-px[high]
        width=ks[high]-ks[low]
        if debit < -1e-9 or debit > width+1e-9:
            yield dict(base=base,date=day,stage=stage,low=ks[low],high=ks[high],
                       p_low=px[low],p_high=px[high],debit=debit,width=width,
                       flag="inversion" if debit<0 else "over_width")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    out=parser.parse_args().out
    legs=pd.read_csv(out/"legs.csv")
    orders=pd.read_csv(out/"orders.csv")
    events=pd.read_csv(out/"events.csv")
    issues=[]
    for (b,m),g in legs.loc[legs.step.eq(1)].groupby(["base","m"]):
        if g.trade_ok.all():
            g=g.sort_values("k")
            issues.extend(flags(b,g.date.iloc[0],"entry"+str(m),list(g.k),list(g.close)))
    sides=["old1","old2","new1","new2"]
    for _,u in orders[orders.all_ok].iterrows():
        items=sorted((u[s+"_k"],u[s+"_close"]) for s in sides)
        ks,px=zip(*items)
        issues.extend(flags(u.base,u.date,u.stage,ks,px))
    alerts=pd.DataFrame(issues)
    alerts.to_csv(out/"price_flags.csv",index=False,float_format="%.10g")
    out_rows=[]
    clean=orders.all_ok & ~orders.date.isin(alerts.loc[alerts.stage.isin(["E","L"]),"date"])
    for name,take in {
        "daily":orders.all_ok,
        "valid_iv":orders.iv_all,
        "verticals_and_monotone":orders.monotone.eq(True)&orders.bounds.eq(True),
        "all_six_spreads":clean,
        "new_both_otm":orders.all_ok & (orders.new1_otm_pct>0),
        "new_both_itm":orders.all_ok & (orders.new2_otm_pct<0),
        "min100_and_clean":clean & (orders.min_vol>=100)
    }.items():
        g=orders.assign(passed=take).pivot(index="base",columns="stage",values="passed")
        out_rows.append(dict(check=name,N=len(g),E=g.E.sum(),L=g.L.sum(),both=g.all(axis=1).sum()))
    q=pd.DataFrame(out_rows)
    print(q.to_string(index=False))
    q.to_csv(out/"sensitivity.csv",index=False)
    hit=events.dropna(subset=["signal"]).copy()
    hit["group"]=hit.signal.ge("2026-01-01").map({True:"2026",False:"pre2026"})
    hit["classification"]=hit.outcome.fillna(hit.status)
    counts=pd.crosstab(hit.group,hit.classification)
    counts.to_csv(out/"periods.csv")
    print(counts)


if __name__=="__main__":
    main()
