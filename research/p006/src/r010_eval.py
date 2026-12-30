"""R010 model diagnostics, economic decisions, paired uncertainty and scenario refits."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from .r002 import save
from .r004 import summary
from .r007_eval import auc
from .r010 import walk

TOP=("2022-08-11","2025-10-02")
SEED=6010
N=5000
RULES=("buy","roll","r009","p","ev","no_upper","known_cash","known_terminal","best")


def add_diagnostics(g):
    u=g.copy()
    u["p_star"]=u.loss_out/(u.loss_out+u.conditional_in)
    u["p_gap"]=u.p_in-u.p_star
    u["call_no_upper"]=u.forecast & (u.bp_low+u.bp_in>0)
    u["call_known_cash"]=u.test & (u.cash_bp+u.expected_settle>0)
    u["call_known_terminal"]=u.forecast & (u.pred_at_terminal>0)
    for k in RULES:
        u["bp_"+k+"_policy"]=u.y*u["call_"+k]
    q=u[u.ready]
    assert q.p_star.notna().all() and (q.p_gap.gt(0)==q.ev.gt(0)).all()
    return u


def performance(d):
    rows=[]
    for k in RULES:
        call=d["call_"+k]
        switched=call&d.paired
        s=d[switched]
        ret=np.where(call,d.roll,d.buy)
        diff=1e4*(ret-d.buy)
        np.testing.assert_allclose(diff,d["bp_"+k+"_policy"],atol=1e-8,rtol=0)
        rows.append(dict(stage=d.stage.iat[0],rule=k,orders=call.sum(),fills=len(s),
                      wins=(s.y>0).sum(),missed_wins=(d.test&~call&(d.y>0)).sum(),
                      sum_positive=s.y.clip(lower=0).sum(),sum_negative=s.y.clip(upper=0).sum(),
                      vs_buy_bp=diff.mean(),vs_roll_bp=(diff-d.y).mean(),
                      vs_prob_bp=(diff-d.bp_p_policy).mean(),
                      **summary(d.stock.to_numpy(),ret,d.days.to_numpy())))
    return pd.DataFrame(rows)


def report(d):
    st=d.stage.iat[0]
    rows=[]
    for name,k in (("all",d.ready),("test",d.forecast),("test_ex_jan",d.forecast&(d.expiry!="2026-01-08"))):
        z=d[k]
        b=z[z.paired]
        y=b.y.gt(0).to_numpy()
        n=b.inside.astype(bool)
        finite=b[b.actual_low>0]
        row=dict(stage=st,sample=name,n=len(z),pairs=len(b),inside=z.inside.sum(),inside_pairs=n.sum(),
                 wins=y.sum(),correct=(y==n).sum(),false_pos=(n&~y).sum(),false_neg=(~n&y).sum(),
                 p_in=z.p_in.mean(),real_freq=z.inside.mean(),p_min=z.p_in.min(),p_max=z.p_in.max(),
                 ev=z.ev.mean(),ev_min=z.ev.min(),ev_max=z.ev.max(),p_star=z.p_star.mean(),
                 p_star_min=z.p_star.min(),p_star_max=z.p_star.max(),p_gap_max=z.p_gap.max(),
                 brier_in=((z.inside.astype(int)-z.p_in)**2).mean(),
                 brier_win=((y-b.p_in)**2).mean(),brier_hist=((y-b.historical_p)**2).mean(),
                 p_auc=auc(y,b.p_in.to_numpy()),ev_auc=auc(y,b.ev.to_numpy()),
                 lower_mae=b.lower_err_v.abs().mean(),lower_med=b.lower_err_v.abs().median(),
                 lower_positive_mae=finite.lower_err_v.abs().mean(),zero_floor=len(b)-len(finite),
                 upper_mae=b.upper_err_v.abs().mean(),upper_med=b.upper_err_v.abs().median(),
                 cash_mae=b.cash_error.abs().mean(),cash_med=b.cash_error.abs().median(),
                 raw_cash_mae=(b.cash_bp-b.proxy).abs().mean(),cash_bias=b.cash_error.mean(),
                 settle_bias=b.settle_error.mean(),settle_mae=b.settle_error.abs().mean(),
                 pairs_ev=b.ev.mean(),pairs_y=b.y.mean(),model_mae=(b.y-b.ev).abs().mean())
        for side in ("low","in","high"):
            row[side+"_p"]=z["p_"+side].mean()
            row[side+"_bp"]=z["bp_"+side].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def regions(d):
    out=[]
    for name,mask in (("all",d.ready),("test",d.forecast)):
        for key in ("low","in","high"):
            z=d[mask]
            b=z[z.paired]
            sel=b[b["where"]==key]
            out.append(dict(stage=d.stage.iat[0],sample=name,region=key,n=len(z),paired=len(b),
                forecast_p=z["p_"+key].mean(),real_n=(z["where"]==key).sum(),
                expected_bp=z["bp_"+key].mean(),expected_bp_paired=b["bp_"+key].mean(),
                expected_cond_paired=b["bp_"+key].sum()/b["p_"+key].sum(),
                real_n_paired=len(sel),wins=(sel.y>0).sum(),mean_y=sel.y.mean(),sum_y=sel.y.sum(),
                real_contrib_bp=sel.y.sum()/len(b),pred_at_terminal=sel.pred_at_terminal.mean(),
                error_cash=sel.cash_error.mean()))
    return pd.DataFrame(out)


def bootstrap(g):
    rng_size=len(g)
    assert rng_size==134
    rows=[]
    def diff(x,mask,metric):
        a=np.asarray(x)[mask]
        z=w[:,mask]
        n=z.sum(axis=1)
        sims=(z[n>0]@a)/n[n>0]
        lo,hi=np.quantile(sims,[.025,.975])
        rows.append(dict(stage=g.stage.iat[0],block=block,metric=metric,estimate=a.mean(),lo=lo,
                         hi=hi,valid=len(sims),invalid=N-len(sims),constant=(np.ptp(a)==0)))
    for block in (3,6,12):
        starts=np.random.default_rng(SEED).integers(rng_size,size=(N,(rng_size+block-1)//block))
        ix=((starts[:,:,None]+np.arange(block))%rng_size).reshape(N,-1)[:,:rng_size]
        w=np.zeros((N,rng_size))
        np.add.at(w,(np.arange(N)[:,None],ix),1)
        allrows=np.ones(len(g),bool)
        test=g.test.to_numpy()
        win=g.y.gt(0).astype(int)
        for name in ("buy","p","roll","r009"):
            diff(g.bp_ev_policy-g["bp_"+name+"_policy"],allrows,"ev_minus_"+name)
        diff((g.historical_p-win)**2-(g.p_in-win)**2,test,"win_brier_gain")
        diff(g.y-g.ev,test,"forecast_error")
        diff(g.upper_err_v.abs(),test,"upper_mae")
        diff(g.cash_error.abs(),test,"cash_mae")
    return pd.DataFrame(rows)


def variants(t,obs):
    configs=[("main","base",{}),("dist","iv",dict(kind="iv")),("dist","rv20",dict(kind="rv")),
             ("dist","emp",dict(kind="emp")),("dist","all_hits",dict(pool="hit")),
             ("cash","raw",dict(adjust=False)),("omit","jan26",dict(omit=("2026-01-08",))),
             ("omit","top2",dict(omit=TOP))]
    for tag,values in [("prior",(4,16)),("warm",(0,6,10,12)),("fee",(0,2,5))]:
        for k in values:
            configs.append((tag,str(k),{tag:k}))
    for date in t[t.ready].expiry:
        configs.append(("omit_date",date,dict(omit=(date,))))
    for year in sorted(t.expiry.str[:4].unique()):
        configs.append(("omit_year",year,dict(omit=t.loc[t.expiry.str.startswith(year),"expiry"].tolist())))
    rows=[]
    detail=[]
    for kind,key,kw in configs:
        for st,o in obs.items():
            pred=walk(t,o,st,**kw)
            actual=o.y-(kw.get("fee",1)-1)*(o.r_cost-o.b_cost)
            test=pred.forecast&o.paired
            x=pred.loc[pred.forecast,["stage","base","forecast","n_z","n_pairs","cash_hat","lower","upper",
                      "p_low","p_in","p_high","bp_low","bp_in","bp_high","ev","call_ev","call_p"]].copy()
            x["expiry"]=t.expiry
            x["paired"]=o.paired
            x["y"]=actual
            detail.append(x.assign(kind=kind,key=key))
            item=dict(kind=kind,key=key,stage=st,calendar=len(t),n=pred.forecast.sum(),paired=test.sum(),
                      mean_ev=x.ev.mean(),peak_ev=x.ev.max(),mean_p=x.p_in.mean(),peak_p=x.p_in.max(),
                      brier=((pred.p_in[test]-actual.gt(0).astype(int)[test])**2).mean(),
                      different=(pred.call_ev!=pred.call_p).sum())
            for rule in ["ev","p"]:
                call=pred["call_"+rule]
                v=actual[call&o.paired]
                item.update({rule+"_orders":int(call.sum()),rule+"_fills":len(v),
                    rule+"_wins":int(v.gt(0).sum()),rule+"_vs_buy":(call*actual).mean(),
                    rule+"_dates":"|".join(t.expiry[call])})
            item["ev_vs_p"]=item["ev_vs_buy"]-item["p_vs_buy"]
            rows.append(item)
    return pd.DataFrame(rows),pd.concat(detail,ignore_index=True)


def main(out):
    def read(x):
        return pd.read_csv(out/(x+".csv"))
    t=read("signals")
    obs={st:read("outcomes_"+st) for st in ("E","L")}
    d=add_diagnostics(read("cycles"))
    save(d,out,"decisions")
    a=d[d.ready].sort_values(["expiry","stage"]).copy()
    a["phase"]=np.where(a.forecast,"평가","초기 학습")
    a["choice"]=np.where(a.call_ev,"롤업","부분 환매")
    a["fill"]=np.where(a.paired,"공통 체결","미체결 유지")
    a["stage"]=a.stage.map({"E":"조기","L":"지연"})
    a["realized"]=a.y.where(a.paired)
    a["effect"]=a.bp_ev_policy
    for col in ("p_low","p_in","p_high","p_star"):
        a[col]=100*a[col]
    labels=dict(expiry="만기",signal="신호일",stage="시점",phase="구분",S="신호 지수",
        lower="예상 하한",upper="예상 상한",p_low="하단 미달(%)",p_in="구간 내(%)",
        p_high="상단 초과(%)",p_star="손익분기 확률(%)",conditional_in="구간 내 평균 이득(bp)",
        loss_out="구간 밖 평균 손실(bp)",bp_low="하단 기여(bp)",bp_in="구간 내 기여(bp)",
        bp_high="상단 기여(bp)",ev="예상 차이(bp)",choice="신호일 선택",fill="체결 결과",
        actual_low="사후 하한",actual_high="사후 상한",terminal="만기 지수",
        realized="실제 롤업-환매(bp)",effect="선택-일률 환매(bp)")
    save(a[list(labels)].rename(columns=labels).round(4),out,"by_expiry")
    for name,fn in (("performance",performance),("scores",report),("regions",regions),("bootstrap",bootstrap)):
        table=pd.concat([fn(g) for _,g in d.groupby("stage")],ignore_index=True)
        save(table,out,name)
    s,detail=variants(t,obs)
    save(s,out,"sensitivity")
    save(detail,out,"sensitivity_predictions")
    print(read("performance")[["stage","rule","orders","fills","wins","vs_buy_bp"]].round(3).to_string(index=False))
    print(s[s.kind.isin(["main","dist","prior","cash","warm","fee"])][["kind","key","stage","ev_fills","ev_vs_buy","p_fills","p_vs_buy"]].round(3).to_string(index=False))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("out",type=Path)
    main(ap.parse_args().out)
