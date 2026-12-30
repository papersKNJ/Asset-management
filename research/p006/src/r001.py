"""P006/R001: availability of fixed monthly KOSPI 200 calls. No fill inference."""
import argparse
import hashlib
from pathlib import Path
import platform

import numpy as np
import pandas as pd
import pyarrow

START = pd.Timestamp("2015-08-01")
END = pd.Timestamp("2026-11-06")
OTMS = (2, 5, 8)
VOLS = (1, 10, 100, 1000)


def sha(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def choose(spot, strikes, m):
    # Strike and spot in 0.01 points. Exact integer comparison on ties.
    scale = 100
    s = round(spot * scale)
    goal = s * (100 + m)
    candidates = [round(k * scale) for k in strikes if k > spot]
    if len(candidates) < 2:
        return [], "few"
    if goal > max(candidates)*100 or goal < min(candidates)*100:
        return [], "outside"
    nearest = sorted(candidates, key=lambda k: (abs(k*100-goal), -k))[:2]
    return [k/scale for k in sorted(nearest)], "selected"


def signal(prices, barrier):
    # No settlement-day trade. The input contains entry through expiry minus one.
    for i, spot in enumerate(prices):
        if spot >= barrier:
            return i
    return None


def timing(i, length):
    if i is None:
        return "no_hit"
    return "on_time" if i+3 < length else "late"


def read_inputs(data, small):
    files = {k: data/(k+".parquet") for k in ("k200_ohlc", "k200_options", "expiry_table")}
    expiry = pd.read_parquet(files["expiry_table"])
    x = expiry.loc[(expiry.kind == "monthly") & expiry.expiry.between(START, END)].sort_values("expiry")
    assert x.expired.all() and (x.last_trade == x.expiry).all()
    dates = pd.DatetimeIndex(x.expiry)
    assert dates.is_unique and (np.diff(dates.to_period("M").asi8) == 1).all()
    if small:
        dates = dates[:2]
    spot = pd.read_parquet(files["k200_ohlc"]).close.loc[dates[0]:dates[-1]]
    assert spot.index.is_unique and spot.index.is_monotonic_increasing and dates.isin(spot.index).all()
    assert (spot > 0).all() and np.isfinite(spot).all()
    cols = "date expiry strike isu_cd isu_nm close volume iv iv_ok iv_flag oi".split()
    chain = pd.read_parquet(files["k200_options"], columns=cols, filters=[
        ("kind", "=", "monthly"), ("cp", "=", "C"), ("date", ">=", dates[0]),
        ("date", "<", dates[-1]), ("expiry", "<=", dates[-1])])
    # Each date belongs to the period starting at the most recent monthly expiration.
    ix = dates.searchsorted(chain.date, side="right")
    chain = chain.loc[chain.expiry == dates[ix]].copy()
    assert chain.isu_nm.str.endswith("(정규)").all()
    assert not chain.duplicated(["date","isu_cd"]).any()
    assert not chain.duplicated(["date","strike"]).any()
    assert chain.groupby(["expiry","isu_cd"]).strike.nunique().eq(1).all()
    assert chain.groupby(["expiry","strike"]).isu_cd.nunique().eq(1).all()
    assert set(chain.date) == set(spot.index[:-1])
    for a in [spot, chain.strike]:
        assert np.all(np.abs(a*100 - (a*100).round()) < 1e-7)
    return files, dates, spot, chain


def valid(x):
    return x.gt(0) & np.isfinite(x)


def audit(dates, spot, chain):
    initial = chain[chain.date.isin(dates)].groupby("date")
    selections, requested = [], []
    for base, end in zip(dates, dates[1:]):
        listed = initial.get_group(base).set_index("strike")
        s = spot.at[base]
        window = spot.loc[base:end].iloc[:-1]
        for m in OTMS:
            pair, reason = choose(s, listed.index, m)
            target = s*(1+m/100)
            row = dict(base=base,expiry=end,entry=window.index[1],m=m,s0=s,
                       target=target,max_k=listed.index.max(),headroom=listed.index.max()-target,
                       listed_otm=(listed.index>s).sum(),reason=reason,selected=bool(pair))
            for j,k in enumerate(pair, 1):
                code = listed.at[k,"isu_cd"]
                row[f"k{j}"] = k
                row[f"code{j}"] = code
                for step, day in enumerate(window.index):
                    requested.append((base, end, m, j, k, code, step, day))
            selections.append(row)
    entries = pd.DataFrame(selections)
    legs = pd.DataFrame(requested, columns="base expiry m leg k isu_cd step date".split())
    legs = legs.merge(chain.drop(columns="isu_nm"), how="left", left_on=["date","expiry","k","isu_cd"],
                      right_on=["date","expiry","strike","isu_cd"], validate="many_to_one")
    legs["spot"] = legs.date.map(spot)
    legs["otm_pct"] = 100*(legs.k/legs.spot-1)
    legs["listed"] = legs.strike.notna()
    legs["price_ok"] = valid(legs.close)
    legs["trade_ok"] = legs.price_ok & valid(legs.volume)
    legs["iv_valid"] = legs.trade_ok & legs.iv_ok.eq(True) & valid(legs.iv)
    keys = ["base","m","date","step"]
    g = legs.groupby(keys)
    assert g.size().eq(2).all()
    daily = g.agg(spot=("spot","first"),k_mean=("k","mean"),listed=("listed","all"),
                  close_ok=("price_ok","all"),trade_ok=("trade_ok","all"),iv_valid=("iv_valid","all"),
                  min_vol=("volume","min"),min_otm=("otm_pct","min"),max_otm=("otm_pct","max")).reset_index()
    daily.loc[~daily.listed,"min_vol"] = np.nan
    for stage, label in [(0,"base"),(1,"entry")]:
        cols = ["trade_ok","iv_valid","min_vol","min_otm","max_otm"]
        obs = daily.loc[daily.step.eq(stage),["base","m"]+cols]
        entries = entries.merge(obs.rename(columns={c:label+"_"+c for c in cols}),
                                how="left",on=["base","m"],validate="one_to_one")
    entries["entered"] = entries.entry_trade_ok.eq(True)
    entries["actual_otm"] = (entries.base_min_otm+entries.base_max_otm)/2
    entries["entry_otm"] = (entries.entry_min_otm+entries.entry_max_otm)/2
    daily = daily.merge(entries[["base","m","entered"]],on=["base","m"],validate="many_to_one")
    return entries, legs, daily


def roll(entries, legs, spot):
    fixed = entries.set_index(["base","m"])
    obs = {(b,t): g.sort_values(["m","leg"]) for (b,t),g in
           legs.loc[legs.m.isin([5,8])].groupby(["base","date"])}
    flow, orders = [], []
    for old in entries.loc[entries.m.eq(5)].itertuples():
        b = old.base
        new = fixed.loc[(b,8)]
        window = spot.loc[old.entry:old.expiry].iloc[:-1]
        barrier = (old.k1+old.k2)/2
        i = signal(window.values,barrier) if old.entered else None
        status = timing(i,len(window)) if old.entered else "no_entry"
        higher = new.selected and new.k1>old.k1 and new.k2>old.k2
        if status=="on_time":
            status = "scheduled" if higher else "no_target"
        event = dict(base=b,expiry=old.expiry,entry=old.entry,entered=old.entered,barrier=barrier,
                     k1=old.k1,k2=old.k2,new1=new.k1,new2=new.k2,higher=higher,
                     status=status,settle_only=old.entered and i is None and spot.at[old.expiry]>=barrier)
        if i is not None:
            t = window.index[i]
            event.update(signal=t,signal_spot=spot.at[t],left=len(window)-1-i)
        if status=="scheduled":
            passed = []
            for label,delay in [("E",1),("L",3)]:
                day = window.index[i+delay]
                z = obs[b,day]
                assert len(z)==4 and t < day < old.expiry
                old_ok,new_ok = z.trade_ok.iloc[:2].all(),z.trade_ok.iloc[2:].all()
                ok = old_ok and new_ok
                order = dict(base=b,expiry=old.expiry,signal=t,stage=label,date=day,
                             spot=spot.at[day],old_ok=old_ok,new_ok=new_ok,all_ok=ok,
                             iv_all=z.iv_valid.all(),min_vol=z.volume.min(skipna=False),
                             distinct=z.isu_cd.nunique())
                for nm,leg in zip(["old1","old2","new1","new2"],z.itertuples()):
                    for field in ["k","isu_cd","close","volume","iv_valid","otm_pct","trade_ok"]:
                        order[nm+"_"+field] = getattr(leg,field)
                if ok:
                    gap = z.close.values[:2]-z.close.values[2:]
                    width = z.k.values[2:]-z.k.values[:2]
                    order.update(monotone=(np.diff(z.sort_values("k").close)<=1e-10).all(),
                                 bounds=((gap>=-1e-10)&(gap<=width+1e-10)).all(),
                                 net_debit_pt=gap.mean())
                orders.append(order)
                event[label+"_date"] = day
                event[label+"_ok"] = ok
                passed.append(ok)
            event["outcome"] = {(True,True):"both",(False,False):"neither",
                                (True,False):"E_only",(False,True):"L_only"}[tuple(passed)]
        flow.append(event)
    return pd.DataFrame(flow), pd.DataFrame(orders)


def summaries(entries, daily, orders):
    results=[]
    for m,g in entries.groupby("m"):
        active=daily[(daily.m==m)&daily.entered&(daily.step>=1)]
        out=dict(m=m,cycles=len(g),selected=g.selected.sum(),base_trade=g.base_trade_ok.eq(True).sum(),
                 entered=g.entered.sum(),iv_entry=g.entry_iv_valid.eq(True).sum(),
                 low=g.actual_otm.min(),median=g.actual_otm.median(),high=g.actual_otm.max(),
                 path_days=len(active),path_trade=active.trade_ok.sum(),path_iv=active.iv_valid.sum(),
                 complete_trade=active.groupby("base").trade_ok.all().sum(),
                 complete_iv=active.groupby("base").iv_valid.all().sum())
        for n in VOLS:
            out[f"vol{n}"]=(g.entered & (g.entry_min_vol>=n)).sum()
        results.append(out)
    vol=[]
    if len(orders):
        for n in VOLS:
            good=orders.assign(ok=orders.all_ok&(orders.min_vol>=n)).pivot(index="base",columns="stage",values="ok")
            vol.append(dict(min_volume=n,total=len(good),E=good.E.sum(),L=good.L.sum(),
                            both=good.all(axis=1).sum(),E_only=(good.E&~good.L).sum(),
                            L_only=(good.L&~good.E).sum(),neither=(~good.any(axis=1)).sum()))
    return pd.DataFrame(results),pd.DataFrame(vol)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--small",action="store_true")
    a=parser.parse_args()
    files,dates,spot,chain=read_inputs(a.root/"data/interim",a.small)
    entries,legs,daily=audit(dates,spot,chain)
    flow,orders=roll(entries,legs,spot)
    summary,depth=summaries(entries,daily,orders)
    print(summary.to_string(index=False),flow.status.value_counts().to_dict(),depth.to_string(index=False),sep="\n")
    if a.small:
        print(entries.to_string(index=False))
        assert entries.query("m==5")[["k1","k2"]].values.tolist()==[[247.5,250.0]]
        assert legs.query("m==5 and step==1").close.tolist()==[0.26,0.12]
        return
    a.out.mkdir(exist_ok=True,parents=True)
    paths={"entries":entries,"legs":legs,"daily":daily,"events":flow,"orders":orders,
           "summary":summary,"volume":depth}
    for name,frame in paths.items():
        frame.to_csv(a.out/(name+".csv"),index=False,encoding="utf-8-sig",float_format="%.12g")
    print(platform.python_version(),pd.__version__,np.__version__,pyarrow.__version__,len(chain))
    with (a.out/"inputs.sha256").open("w", encoding="utf-8") as out:
        for f in files.values():
            print(sha(f), f.relative_to(a.root).as_posix(),file=out)


if __name__=="__main__":
    main()
