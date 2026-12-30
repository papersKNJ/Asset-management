"""Reconstruct the R001 selection, quotes and trading clock from daily source files."""
import argparse
from decimal import Decimal
import hashlib
from pathlib import Path
import re
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .r001 import sha


def num(v):
    if v is None or v in ("","-"):
        return np.nan
    return float(str(v).replace(",", ""))


def raw_table(path, columns, digest):
    digest.update(path.name.encode("ascii"))
    digest.update(bytes.fromhex(sha(path)))
    return pq.ParquetFile(path).read(columns=columns, use_threads=False).to_pydict()


def main():
    args=argparse.ArgumentParser()
    args.add_argument("root",type=Path)
    args.add_argument("out",type=Path)
    a=args.parse_args()
    def read(name):
        return pd.read_csv(a.out/(name+".csv"))
    e,lev,events,orders = map(read, ["entries","legs","events","orders"])
    prev_file=Path("../P002_VaR/runs/R004/rolls.csv")
    prev=pd.read_csv(prev_file).set_index("date")
    ref=e.query("m==5").set_index("base")
    for col in ["k1","k2","expiry"]:
        assert prev.loc[ref.index,col].equals(ref[col])
    # Audit all raw dated files between first roll and last expiry, not a list of successful events.
    start,end=ref.index.min(),ref.expiry.max()
    def files(source):
        return {p.stem:p for p in sorted((a.root/"data/raw"/source).glob("????????.parquet"))
                if start.replace("-","") <= p.stem <= end.replace("-","")}
    idx,drv=files("idx__kospi_dd_trd"),files("drv__opt_bydd_trd")
    empty={dt for dt in idx.keys()-drv.keys() if pq.read_metadata(idx[dt]).num_rows==0}
    print("empty index files outside option days",len(empty),flush=True)
    assert idx.keys()-empty==drv.keys()
    spot={}
    idx_digest,drv_digest=hashlib.sha256(),hashlib.sha256()
    for dt,path in idx.items():
        if dt in empty:
            continue
        x=raw_table(path,["BAS_DD","IDX_NM","CLSPRC_IDX"],idx_digest)
        assert x["IDX_NM"].count("코스피 200")==1
        j=x["IDX_NM"].index("코스피 200")
        assert x["BAS_DD"][j]==dt
        spot[pd.Timestamp(dt).date().isoformat()]=num(x["CLSPRC_IDX"][j])
    cal=list(spot)
    assert set(lev.date)==set(cal[:-1])
    assert np.allclose(lev.spot,lev.date.map(spot),rtol=0,atol=1e-9)
    print("calendar",len(cal),start,end,flush=True)
    pattern=re.compile(r"^코스피200 C (\d{6})\s+([\d,.]+)\s*\(정규\)$")
    fields=["BAS_DD","ISU_NM","ISU_CD","TDD_CLSPRC","ACC_TRDVOL","IMP_VOLT"]
    prices,levels={},{}
    for dt,path in drv.items():
        day=pd.Timestamp(dt).date().isoformat()
        b=raw_table(path,fields,drv_digest)
        lookup={}
        for j,name in enumerate(b["ISU_NM"]):
            hit=pattern.fullmatch(name)
            if not hit:
                continue
            assert b["BAS_DD"][j]==dt
            key=(hit[1],num(hit[2]))
            info=(b["ISU_CD"][j],num(b["TDD_CLSPRC"][j]),num(b["ACC_TRDVOL"][j]),num(b["IMP_VOLT"][j]))
            assert key not in lookup,(day,key)
            lookup[key]=info
        if day==end:
            continue
        target=next(x for x in ref.expiry if x>day)
        month=target.replace("-","")[:6]
        chain={k:v for (m,k),v in lookup.items() if m==month}
        assert chain,day
        levels[day]=chain
        for k,t in chain.items():
            prices[day,k]=t
    print("raw chain",len(prices),flush=True)
    raw=pd.DataFrame([prices.get((z.date,z.k),(None,np.nan,np.nan,np.nan)) for z in lev.itertuples()],
                     columns=["isu_cd","close","volume","iv"])
    assert raw.isu_cd.equals(lev.isu_cd)
    for col in ("close","volume","iv"):
        assert np.isclose(raw[col],lev[col],equal_nan=True,rtol=0,atol=1e-9).all(),col
    ok=(raw.close>0)&(raw.volume>0)
    iv=ok & (raw.iv>3)&(raw.iv<200)&~raw.iv.isin([32,64,128])
    assert ok.equals(lev.trade_ok) and iv.equals(lev.iv_valid)
    nontrade=0
    for z in e.itertuples():
        assert spot[z.base]==z.s0 and cal[cal.index(z.base)+1]==z.entry
        ls=levels[z.base]
        assert max(ls)==z.max_k
        aim=Decimal(str(z.s0))*(100+z.m)/100
        available=[k for k in ls if k>z.s0]
        feasible=len(available)>=2 and min(available)<=aim<=max(available)
        assert z.selected==feasible
        if not feasible:
            assert not z.entered
            continue
        chosen=sorted(sorted(available,key=lambda k:(abs(Decimal(str(k))-aim),-k))[:2])
        assert chosen==[z.k1,z.k2]
        passed=all(prices[z.entry,k][1]>0 and prices[z.entry,k][2]>0 for k in chosen)
        assert passed==z.entered
        nontrade+=int(not passed)
    check_orders=0
    first=[]
    for z in events.itertuples():
        w=cal[cal.index(z.base)+1:cal.index(z.expiry)]
        hit=next((t for t in w if 2*spot[t] >= z.k1+z.k2),None) if z.entered else None
        assert hit==z.signal if hit else pd.isna(z.signal)
        if hit:
            first.append(hit)
            assert all(spot[q]<z.barrier for q in w[:w.index(hit)])
            assert spot[hit]>=z.barrier
        if not z.entered:
            status="no_entry"
        elif hit is None:
            status="no_hit"
        elif len(w)-w.index(hit)<=3:
            status="late"
        else:
            status="scheduled" if z.new1>z.k1 and z.new2>z.k2 else "no_target"
        assert z.status==status
        pair=orders[orders.base==z.base]
        if status!="scheduled":
            assert pair.empty
            continue
        assert len(pair)==2
        for label,lag in [("E",1),("L",3)]:
            u=pair[pair.stage==label].iloc[0]
            assert u.date==cal[cal.index(hit)+lag] and u.date<z.expiry
            ks=[z.k1,z.k2,z.new1,z.new2]
            rows=[prices[u.date,k] for k in ks]
            assert [u[f"{n}_isu_cd"] for n in ("old1","old2","new1","new2")]==[x[0] for x in rows]
            passed=[price>0 and volume>0 for _,price,volume,_ in rows]
            assert (all(passed[:2]),all(passed[2:]),all(passed))==(u.old_ok,u.new_ok,u.all_ok)
            assert min(x[2] for x in rows)==u.min_vol
            assert bool(u.all_ok)==getattr(z,label+"_ok")
            if all(passed):
                c1,c2,c3,c4=[x[1] for x in rows]
                assert (c1>=c2>=c3>=c4)==u.monotone
                assert (0<=c1-c3<=ks[2]-ks[0]+1e-10 and 0<=c2-c4<=ks[3]-ks[1]+1e-10)==u.bounds
            check_orders+=1
    assert len(orders)==check_orders
    print(f"PASS | P002 matches {len(ref)} | targets {len(e)} | zero activity entries {nontrade}")
    print(f"PASS | calendar {len(cal)} | raw monthly contract days {len(prices)} | selected leg records {len(lev)}")
    print(f"PASS | first hits {len(first)} | order dates {check_orders} | four-leg observations {4*check_orders}")
    print("P002/R004/rolls.csv SHA256",sha(prev_file))
    print("ordered hash of filename + binary SHA256 of each daily file")
    print("index",idx_digest.hexdigest(),"options",drv_digest.hexdigest())


if __name__=="__main__":
    main()
