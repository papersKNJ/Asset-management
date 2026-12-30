"""Korean decision ledger, threshold diagnostics and matched attribution."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from .r002 import save
from .r017 import SEP,DEC

OCT="2025-10-02"
ST={"E":"조기","L":"지연"}
SCOPE={"base":"전체","sep":"9월 제외 재학습","dec":"12월 제외 재학습","both":"두 월물 제외 재학습",
       "direct_sep":"9월 기여 제거","direct_dec":"12월 기여 제거","direct_both":"두 월물 기여 제거"}
MODEL={"r010":"R010","upper":"R016 상단 보정","prob":"하단 확률 추가","loss":"하단 손실 추가",
       "joint":"하단 확률·손실 추가","orig_upper":"R010 상단에 하단 두 식 추가","level":"절편만",
       "fast":"5일 추세","slow":"60일 추세","rv":"15일 RV 추가","strong":"벌점 0.25","weak":"벌점 4"}
C="#173550"
M="#496476"
G="#D9E4EA"
T="#00786D"
O="#B9471F"


def tables(out):
    s=pd.read_csv(out/"performance.csv")
    titles=s.scenario.map(SCOPE)
    titles.loc[s.scenario.str.startswith("fee")]="전체"
    titles.loc[s.scenario.str.startswith("both_fee")]="두 월물 제외 재학습"
    ks=pd.DataFrame({"표본":titles,"시점":s.stage.map(ST),"편도 비용(bp)":s.fee_bp,"모형":s.model.map(MODEL),
        "월물 수":s.calendar,"평가 신호":s.n,"하단 미달":s.n_low,"구간 안":s.n_inside,"상단 초과":s.n_high,
        "평균 하단 미달 확률(%)":s.p_low*100,"하단 Brier":s.brier,"R016 대비 Brier 감소":s.brier_gain,
        "세 구간 Brier":s.brier3,"하단 로그손실":s.logloss,"하단 AUC":s.auc,"미달 체결 수":s.n_loss,
        "미달 시 평균 예상 손실(bp)":s.mean_loss,"미달 시 평균 실제 손실(bp)":s.actual_loss,"미달 손실 MAE(bp)":s.mae,
        "미달 손실 RMSE(bp)":s.rmse,"결합 하단 손실 MAE(bp)":s.tail_mae,"롤업 주문":s.orders,"체결":s.fills,
        "이익 수":s.wins,"변경 주문 수":s.changed,"환매 대비 월평균(bp)":s.vs_buy_bp,"R016 대비 월평균(bp)":s.vs_upper_bp,
        "상승 참여율(%)":s.up,"하락 참여율(%)":s.down,"ES95 손실(%)":s.es95,"롤업 체결 만기":s.dates})
    assert ks.iloc[:,:4].notna().all().all()
    save(ks.round(8),out,"summary_ko")
    a=pd.read_csv(out/"predictions.csv")
    f=a[a.scenario.isin(["base","sep","dec","both"])]
    keys=["scenario","stage","expiry"]
    t=f[f.model=="joint"].copy()
    other=f[f.model=="upper"][keys+["p_low","ev","call","gain_bp"]]
    t=t.merge(other,on=keys,validate="1:1",suffixes=("","_upper"))
    t["break_even_p"]=((1-t.p_high)*t.G-t.high_cost)/(t.G+t.L)
    t["break_even_loss"]=(t.inside_gain-t.high_cost)/t.p_low
    # Attribution only. Realized loss is never used for the choices.
    t["expost_ev_at_actual_loss"]=t.inside_gain-t.high_cost-t.p_low*t.loss_bp
    t["prob_delta_ev"]=-(t.p_low-t.p_low_upper)*(t.G+t.lo0)
    t["size_delta_ev"]=-t.p_low*(t.L-t.lo0)
    np.testing.assert_allclose(t.ev-t.ev_upper,t.prob_delta_ev+t.size_delta_ev,atol=1e-8)
    assert t.call.eq(t.p_low<t.break_even_p).all()
    ko=pd.DataFrame({"표본":t.scenario.map(SCOPE),"시점":t.stage.map(ST),"만기":t.expiry,"신호일":t.signal,
        "주문 예정일":t.order_date,"과거 신호 수":t.n_prior,"하단 확률 학습 수":t.n_cond,"손실 학습 수":t.n_loss,
        "20일 추세(%)":t.mom20,"60일 RV(%)":t.rv60,"예상 하단":t.lower,"예상 상단":t.upper,
        "R016 하단 확률(%)":100*t.p_low_upper,"하단 확률(%)":100*t.p_low,"구간 안 확률(%)":100*t.p_in,
        "상단 확률(%)":100*t.p_high,"하단 손익분기 확률(%)":100*t.break_even_p,
        "기준 미달 손실(bp)":t.lo0,"미달 손실 추정(bp)":t.L,"구간 내 이익 추정(bp)":t.G,"초과 손실 추정(bp)":t.l0,
        "하단 기대 손실(bp)":t.low_cost,"구간 내 기대 이익(bp)":t.inside_gain,"상단 기대 손실(bp)":t.high_cost,
        "R016 기대차(bp)":t.ev_upper,"하단 확률 보정 효과(bp)":t.prob_delta_ev,"하단 손실 보정 효과(bp)":t.size_delta_ev,
        "R017 기대차(bp)":t.ev,"R016 롤업":t.call_upper,"R017 롤업":t.call,"만기 지수":t.terminal,
        "만기 위치":np.select([t.under,t.high],["하단 미달","상단 초과"],default="구간 안"),
        "공통 체결":t.paired,"롤업과 환매 실제 차이(bp)":t.y,"선택 기여(bp)":t.gain_bp})
    save(ko.round(8),out,"by_expiry")
    save(t,out,"decomposition")
    # Hold the other calls fixed to measure the contribution of October to the refitted policy.
    attr=[]
    for st in ("E","L"):
        b=t[t.stage==st]
        for sc in ("base","sep","dec","both"):
            v=b[b.scenario==sc]
            m=v[v.expiry==OCT].iloc[0]
            full=v.gain_bp.sum()/134
            rest=v.loc[v.expiry!=OCT,"gain_bp"].sum()/134
            assert abs(full-rest-m.gain_bp/134)<1e-10
            attr.append(dict(stage=st,scenario=sc,oct_ev=m.ev,oct_ev_upper=m.ev_upper,oct_call=m.call,
                 oct_call_upper=m.call_upper,oct_bp=m.gain_bp/134,vs_buy_bp=full,fixed_without_oct_bp=rest))
    save(pd.DataFrame(attr),out,"october")
    return s,t


def figure(out,s,t):
    plt.rcParams.update({"font.family":"Malgun Gothic","axes.unicode_minus":False,"font.size":11,
                         "text.color":C,"xtick.color":M,"ytick.color":M,"axes.labelcolor":M})
    f=plt.figure(figsize=(13.8,7.45),facecolor="white")
    f.text(.05,.936,"R017     /     KOSPI 200     /     134개 월물     /     편도 비용 1bp",color=T,size=11,weight="bold")
    f.text(.05,.86,"하단 위험을 반영해도 2024년 9월과 12월의 롤업은 유지됐다",size=21,weight="bold")
    f.text(.05,.807,"신호일에 추정한 롤업 우위 구간과 실제 만기 손익을 비교했다.",color=M,size=12)
    f.text(.05,.717,"01   두 월물의 하단 미달 확률",weight="bold",size=14)
    f.text(.53,.717,"02   부분 환매 대비 월평균 손익",weight="bold",size=14)
    left=f.add_axes([.133,.282,.332,.321])
    right=f.add_axes([.636,.282,.31,.321])
    for ax in (left,right):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=7)
        ax.set_axisbelow(True)
        ax.grid(axis="x",color=G,linewidth=.8)
    sel=t[(t.scenario=="base")&t.expiry.isin([SEP,DEC])].sort_values(["expiry","stage"])
    y=np.arange(4)
    left.hlines(y,sel.p_low*100,sel.break_even_p*100,color=G,lw=4)
    left.scatter(sel.p_low*100,y,color=T,s=80,zorder=4,label="미달 예측")
    left.scatter(sel.break_even_p*100,y,color=O,marker="|",s=220,lw=2.5,zorder=4,label="롤업 손익분기")
    for j,u in enumerate(sel.itertuples()):
        left.text(u.p_low*100-1.3,j,f"{u.p_low*100:.1f}",va="center",ha="right",color=T,weight="bold")
        left.text(u.break_even_p*100+1.2,j,f"{u.break_even_p*100:.1f}",va="center",color=O,weight="bold")
    left.set_ylim(3.55,-.55)
    left.set_xlim(35,77)
    left.set_yticks(y,["9월  조기","9월  지연","12월  조기","12월  지연"])
    left.set_xticks([40,50,60,70])
    left.set_xlabel("미달 예측이 손익분기보다 낮으면 롤업 (%)",labelpad=10)
    names=["base","direct_both","both"]
    x=s[(s.scenario.isin(names))&(s.model=="joint")].set_index(["stage","scenario"])
    for st,col,shift in [("E",C,-.17),("L",T,.17)]:
        vals=[x.loc[(st,tag),"vs_buy_bp"] for tag in names]
        yy=np.arange(3)+shift
        right.barh(yy,vals,height=.255,color=col,label=ST[st],zorder=2)
        for j,v in zip(yy,vals):
            right.text(v+(.018 if v>0 else -.018),j,f"{v:+.3f}",va="center",ha="left" if v>0 else "right",color=col,weight="bold")
    right.axvline(0,color=M,lw=1.)
    right.set_ylim(2.55,-.55)
    right.set_xlim(-.83,.73)
    right.set_xticks([-.6,-.3,0,.3,.6])
    right.set_yticks([0,1,2],["전체","두 건 기여 제거","제외 후 재학습"])
    right.set_xlabel("134개 월물 기준 (bp)",labelpad=10)
    for ax in [left,right]:
        ax.legend(loc="lower center",bbox_to_anchor=(.5,1.02),frameon=False,ncol=2,fontsize=10,handletextpad=.4)
    f.text(.05,.115,"두 월물 모두 만기 지수가 예상 하단에 미달했다.",color=M)
    f.text(.53,.115,"기여 제거 시 다른 주문은 고정하고 두 월물만 환매했다.",color=M)
    f.text(.05,.047,"두 건을 빼고 다시 학습하자 조기와 지연 모두 2025년 10월물에서 롤업을 추가했다.",weight="bold",size=12)
    f.savefig(out/"lower_risk.png",dpi=145)
    plt.close(f)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("out",type=Path)
    folder=ap.parse_args().out
    figure(folder,*tables(folder))
