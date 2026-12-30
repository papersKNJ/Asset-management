"""Korean exports, payoff audit and the R016 diagnostic figure."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import NullLocator
from scipy.spatial import ConvexHull
from .r002 import save

MODEL={"control":"통제식","plus":"하단 추가","down":"하향만 허용","strong":"하단 벌점 0.25","weak":"하단 벌점 4",
       "r010":"R010","r015_asym":"R015 비대칭","r015_strong":"R015 강한 보정"}
SPEC={"main":"20일 추세·60일 RV","trend5":"5일 추세","trend60":"60일 추세","rv_level":"현재 단기 RV 추가",
      "rv_ratio":"20일/60일 RV 추가","time":"달력 시간 추가","lagged":"과거 60일 RV","seeded":"미분류 제외"}
ST={"E":"조기","L":"지연"}
ZONE={"below":"하단 이탈","inside":"범위 안","above":"상단 이탈"}
SCOPE={"base":"전체","oct":"2025년 10월 제외 재학습","direct_oct":"10월 기여만 제거"}
C="#193651"
M="#516778"
G="#D8E4EA"
T="#00766A"
O="#BB4D1C"


def tables(out):
    f=pd.read_csv(out/"performance.csv")
    q=f.copy()
    q["case"]=q.scenario.map(SCOPE)
    q.loc[q.scenario.str.startswith("fee"),"case"]="전체"
    q.loc[q.scenario.str.startswith("oct_fee"),"case"]="2025년 10월 제외 재학습"
    z=pd.DataFrame({"표본":q.case,"시점":q.stage.map(ST),"편도 비용(bp)":q.fee_bp,"RV 기간(일)":q.horizon,
        "통제 설정":q.spec.map(SPEC),"모형":q.model.map(MODEL),"월물 수":q.calendar,"평가 신호":q.n,"초과 건수":q.events,
        "평균 예측(%)":100*q.mean_p,"Brier":q.brier,"통제식 대비 Brier 감소":q.brier_gain,
        "로그 손실":q.logloss,"AUC":q.auc,"주문":q.orders,"체결":q.fills,"이익 건수":q.wins,
        "통제식과 다른 주문":q.changed,"환매 대비 월평균(bp)":q.vs_buy_bp,"통제식 대비 월평균(bp)":q.vs_ctrl_bp,
        "상승 참여율(%)":q.up,"하락 참여율(%)":q.down,"ES95 손실(%)":q.es95,"체결 월물":q.dates})
    assert z.iloc[:,:6].notna().all().all()
    save(z.round(8),out,"summary_ko")
    a=pd.read_csv(out/"predictions.csv")
    m=a.query("model=='plus' and spec=='main' and scenario in ('base','oct')").copy()
    u=pd.DataFrame({"표본":m.scenario.map(SCOPE),"시점":m.stage.map(ST),"RV 기간(일)":m.horizon,
         "만기":m.expiry,"신호일":m.signal,"주문 예정일":m.order_date,"이전 학습 수":m.n_prior,
         "과거 하단 이탈 수":m.n_train_low,"20일 추세(%)":m.mom20,"60일 RV(%)":m.rv60,"단기 RV(%)":m.rv_input,
         "RV 하단(%)":m.lo_rv,"RV 위치":m.direction.map(ZONE),"R010 확률(%)":100*m.p0,
         "통제식(%)":100*m.ctrl,"하단 추가(%)":100*m.p,"확률 변화(%p)":100*m.delta,
         "동일 조건 하단 효과(%p)":100*m.isolated,"하단 계수":m.beta,"예상 상단":m.upper,"만기 지수":m.terminal,
         "상단 초과":m.high,"미초과 기대차(bp)":m.other,"초과 손실(bp)":m.l0,"롤업 기준 확률(%)":m.cutoff*100,
         "예상 손익차(bp)":m.ev,"통제식 롤업":m.ctrl<m.cutoff,"하단 추가 롤업":m.call,"롤업 체결":m.filled,
         "실제 롤업과 환매 차이(bp)":m.y,"선택 기여(bp)":m.gain_bp})
    save(u.round(8),out,"by_expiry")
    # Descriptive attribution only. R010 interval and R007 settlement are never fit targets.
    keys=["stage","base"]
    old=pd.read_csv("runs/R010/predictions.csv")[keys+["lower"]]
    cash=pd.read_csv("runs/R007/cycles.csv")[keys+["cash_bp","settle_bp"]]
    d=m.query("horizon==15 and scenario=='base'").merge(old,on=keys,validate="1:1").merge(cash,on=keys,validate="1:1")
    np.testing.assert_allclose(d.y,d.cash_bp+d.settle_bp,atol=1e-8)
    d["region"]=np.select([d.terminal<d.lower,d.terminal>d.upper],["under","over"],default="in")
    save(d[keys+["expiry","signal","low","ctrl","p","cutoff","call","filled","lower","terminal","upper","region",
                 "paired","cash_bp","settle_bp","y","gain_bp"]],out,"payoff")
    return m.query("horizon==15 and scenario=='base' and stage=='E'").copy()


def plot(out,m):
    plt.rcParams.update({"font.family":"Malgun Gothic","axes.unicode_minus":False,"font.size":11,
                         "text.color":C,"xtick.color":M,"ytick.color":M,"axes.labelcolor":M})
    f=plt.figure(figsize=(13.5,7.3),facecolor="white")
    f.text(.055,.939,"R016    /    KOSPI 200     +     134개 월물     /     15일 실현변동성",color=T,weight="bold",size=11)
    f.text(.055,.861,"하단 이탈에서 초과 확률은 낮아졌지만 주문은 그대로였다",weight="bold",size=22)
    f.text(.055,.81,"조기 주문 기준   ·   신호일에 추세와 변동성을 통제한 뒤 하단 이탈을 추가한 결과",color=M,size=12)
    f.text(.055,.726,"01    비슷한 시장 국면이 드물었다",weight="bold",size=14)
    f.text(.535,.726,"02    하단 이탈 6건의 상단 초과 확률",weight="bold",size=14)
    a=f.add_axes([.093,.266,.36,.365])
    b=f.add_axes([.602,.266,.347,.365])
    for x in (a,b):
        x.spines[:].set_visible(False)
        x.tick_params(length=0,pad=7)
        x.set_axisbelow(True)
        x.grid(axis="x",color=G,linewidth=.7)
    a.grid(axis="y",color=G,linewidth=.7)
    z=m[~m.low]
    hull=ConvexHull(z[["mom20","rv60"]].assign(rv60=np.log(z.rv60)))
    v=z.iloc[hull.vertices]
    a.fill(v.mom20,v.rv60,color="#EAF0F4",edgecolor="#A7BAC9",lw=1.2)
    for mask,color,marker,label in [(m.low,T,"o","하단 이탈"),(~m.low&~m.high,M,"o","그 외 · 미초과"),(m.high,O,"^","그 외 · 초과")]:
        a.scatter(m.mom20[mask],m.rv60[mask],s=78,c=color,marker=marker,edgecolor="white",lw=1.1,zorder=4,label=label)
    a.set_yscale("log")
    a.set_yticks([15,20,30,40,60],["15","20","30","40","60"])
    a.yaxis.set_minor_locator(NullLocator())
    a.set_xticks([-5,0,5,10,15,20])
    a.set_xlim(-7,21)
    a.set_ylim(12,72)
    a.set_xlabel("20거래일 누적 로그수익률 (%)",labelpad=8)
    a.set_ylabel("60일 RV (%, 로그 축)",labelpad=7)
    a.legend(loc="lower center",bbox_to_anchor=(.5,1.015),frameon=False,ncol=3,
             handletextpad=.25,columnspacing=1.25,fontsize=10)
    k=m[m.low].sort_values("expiry")
    ys=np.arange(len(k))
    b.hlines(ys,100*k.p,100*k.ctrl,color="#7FA8AB",lw=3)
    b.scatter(100*k.ctrl,ys,s=80,facecolors="white",edgecolors=C,lw=1.7,zorder=4,label="통제식")
    b.scatter(100*k.p,ys,s=42,color=T,zorder=5,label="하단 추가")
    b.scatter(100*k.cutoff,ys,s=170,marker="|",lw=2,color=O,zorder=3,label="롤업 기준")
    b.set_xlim(-1,50)
    b.set_xticks([0,10,20,30,40,50])
    b.set_yticks(ys,k.expiry.str[:7])
    b.set_ylim(5.55,-.55)
    b.set_xlabel("예측 확률이 주황색 선보다 낮으면 롤업 (%)",labelpad=8)
    b.legend(loc="lower center",bbox_to_anchor=(.5,1.015),frameon=False,ncol=3,handletextpad=.3,columnspacing=1.5,fontsize=10)
    f.text(.055,.111,"음영은 비하단 10건이 차지한 범위다. 하단 6건 중 1건만 그 안에 들었다.",size=10.6,color=M)
    f.text(.535,.111,"두 모형 모두 하단 이탈 중 2023년 6월물만 롤업했다.",size=10.6,color=M)
    bs=((m.ctrl-m.high.astype(float))**2).mean()
    switches=((m.ctrl<m.cutoff)!=m.call).sum()
    f.text(.055,.047,f"전체 {len(m)}건의 Brier    {bs:.4f} → {m.brier.mean():.4f}             주문 변경    {switches}건             부분 환매 대비    월평균 {m.gain_bp.sum()/134:+.3f} bp",size=12,color=C,weight="bold")
    f.savefig(out/"controls.png",dpi=150)
    plt.close(f)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("out",type=Path)
    folder=ap.parse_args().out
    plot(folder,tables(folder))
