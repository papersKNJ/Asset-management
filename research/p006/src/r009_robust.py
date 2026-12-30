"""R009. Chronological sensitivity refits and paired calendar-block intervals."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from .r002 import save
from .r009 import TOP,BANDS
from .r009_predict import forecast,policy,evaluate

N=5000
SEED=6009


def variants(a,c):
    configs=[("main","base",{})]
    for field,levels in [("warm",[6,10,12]),("depth",[.25,.75]),("upper",[.75,1.25])]:
        for k in levels:
            configs.append((field,str(k),{field:k}))
    for fee in (0,2,5):
        configs.append(("fee",str(fee),{}))
    for date in a[a.ready].expiry:
        configs.append(("omit_date",date,dict(omit=(date,))))
    for year in sorted(a.expiry.str[:4].unique()):
        configs.append(("omit_year",year,dict(omit=a.loc[a.expiry.str[:4]==year,"expiry"].tolist())))
    configs.append(("omit_pair","R007",dict(omit=TOP)))
    results=[]
    group=[]
    f0=forecast(a)
    fee_table=pd.read_csv("runs/R007/scenario_cycles.csv").query("scenario=='fee_bp'")
    for name,key,kwargs in configs:
        d=forecast(a,**kwargs) if kwargs else f0
        stats,_=evaluate(d)
        r=stats[stats.model=="full"].set_index("task")
        item=dict(kind=name,key=key,calendar=len(a),n=d.forecast.sum())
        for task in ["joint","terminal","deep","inside"]:
            item[task+"_gain"]=r.at[task,"brier_gain"]
            item[task+"_hits"]=r.at[task,"hits"]
        for stage,frame in c.groupby("stage"):
            h=frame.sort_values("base").reset_index(drop=True)
            if name=="fee":
                h["y"]=h.y-(int(key)-1)*(h.r_cost-h.b_cost)
                match=fee_table[(fee_table.stage==stage)&(fee_table.key==key)].set_index("base")
                np.testing.assert_allclose(h.y,h.base.map(match.y),rtol=0,atol=1e-8)
            b=policy(d,h)
            item[stage+"_buy_bp"]=b.bp_full.mean()
            item[stage+"_rolls"]=b.call_full.sum()
            for j,lab in enumerate(BANDS):
                mask=b.paired&~b.omitted&(b.label//2==j)
                u=b.loc[mask,"y"]
                item[stage+"_"+lab+"_bp"]=u.mean()
                for depth,m in [("all",mask),("shallow",mask&b.label.mod(2).eq(0)),("deep",mask&b.label.mod(2).eq(1))]:
                    v=b.loc[m,"y"]
                    group.append(dict(kind=name,key=key,stage=stage,band=lab,depth=depth,
                                      n=len(v),wins=v.gt(0).sum(),avg_bp=v.mean(),contrib_bp=v.sum()/134))
        results.append(item)
    return pd.DataFrame(results),pd.DataFrame(group)


def weights(n,block):
    j=np.random.default_rng(SEED).integers(n,size=(N,(n+block-1)//block))
    idx=((j[:,:,None]+np.arange(block))%n).reshape(N,-1)[:,:n]
    w=np.zeros((N,n))
    np.add.at(w,(np.arange(N)[:,None],idx),1.)
    return np.vstack((np.ones(n),w))


def bootstrap(a,c,losses,policies):
    rows=[]
    for block in [3,6,12]:
        w=weights(len(a),block)
        def add(tag,stage,metric,x):
            v=x[1:][np.isfinite(x[1:])]
            lo,hi=np.quantile(v,[.025,.975]) if len(v) else (np.nan,np.nan)
            rows.append(dict(sample=tag,stage=stage,block=block,metric=metric,estimate=x[0],lo=lo,hi=hi,
                             valid=len(v),invalid=N-len(v)))
        def calc(values,mask):
            r=w[:,np.asarray(mask)]
            den=r.sum(axis=1)
            v=np.asarray(values)[np.asarray(mask)]
            return np.divide((r*v).sum(axis=1),den,out=np.full(len(den),np.nan),where=den>0)
        for (sample,task),q in losses.groupby(["sample","task"]):
            for field in ["brier","log_loss","correct"]:
                p=q.pivot(index="base",columns="model",values=field).reindex(a.base).astype(float)
                for starter in ["prior","two"]:
                    diff=(p[starter]-p.full)*(-100 if field=="correct" else 1.)
                    add(sample,"shared",task+"_"+starter+"_"+field,calc(diff,diff.notna()))
        for stage,g in c.groupby("stage"):
            g=g.reset_index(drop=True)
            assert g.base.equals(a.base)
            st={}
            for name in BANDS+["deep","shallow"]:
                mask=g.paired & ((g.band==name) if name in BANDS else (g.depth==name))
                st[name]=calc(g.y,mask)
                add("pairs",stage,name+"_bp",st[name])
            for name in ["nonpositive","above"]:
                add("pairs",stage,"inside_minus_"+name,st["inside"]-st[name])
            p=policies[policies.stage==stage].reset_index(drop=True)
            assert p.base.equals(a.base)
            add("policy",stage,"full_minus_buy",calc(p.bp_full,np.ones(len(p),bool)))
            add("policy",stage,"full_minus_roll",calc(p.bp_full-p.y,np.ones(len(p),bool)))
    return pd.DataFrame(rows)


def main(out):
    def read(k):
        return pd.read_csv(out/(k+".csv"))
    a,c=read("paths"),read("cycles")
    v,gr=variants(a,c)
    boot=bootstrap(a,c,read("losses"),read("policies"))
    save(v,out,"sensitivity")
    save(gr,out,"group_sensitivity")
    save(boot,out,"bootstrap")
    print(boot.query("block==6 and (metric in ['joint_prior_brier','terminal_prior_brier','deep_prior_brier','inside_prior_brier'] or sample=='pairs')").round(4).to_string(index=False))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("out",type=Path)
    main(ap.parse_args().out)
