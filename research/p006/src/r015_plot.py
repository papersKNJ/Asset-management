"""R015 Korean tables, ordered probability comparisons and decision margins."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from .r002 import save
from .r015 import COMPACT,FIXED

NAME={"r010":"R010 기준","pooled":"이탈 통합","free":"방향별 자유","asym":"비대칭 기본","weak":"약한 보정",
      "strong":"강한 보정","cold":"평가 시작 후 학습","r012":"R012 확률","r012_asym":"R012 확률에 비대칭 보정",
      "low_only":"하단만 하향","high_only":"상단만 상향"}
NAME.update({m:f"오즈 하단 {l:.3g}배·상단 {h:.3g}배" for m,(l,h) in FIXED.items()})
ST={"E":"조기","L":"지연"}
SCOPE={"base":"전체","both":"두 월물 제외 재학습","direct_both":"두 월물 기여만 제거",
       "oct":"2025년 10월 제외 재학습","triple":"세 월물 제외 재학습"}
ZONE={"below":"하단 이탈","inside":"범위 안","above":"상단 이탈"}
INK="#153750"
MUTED="#4E697D"
TEAL="#006F64"
GRID="#D9E4EB"
RUST="#AF4219"


def tables(out):
    q=pd.read_csv(out/"performance.csv")
    t=q[q.scenario.isin(SCOPE)]
    r=pd.DataFrame({"표본":t.scenario.map(SCOPE),"시점":t.stage.map(ST),"RV 기간(일)":t.horizon,
        "모형":t.model.map(NAME),"월물 수":t.calendar,"평가 신호":t.n,"초과 건수":t.events,"실제 비율(%)":100*t.actual,
        "평균 예측(%)":t.mean_p*100,"Brier":t.brier,"R010 대비 Brier 감소":t.gain_r010,
        "통합 대비 Brier 감소":t.gain_pooled,"로그 손실":t.logloss,"AUC":t.auc,
        "롤업 주문":t.orders,"체결":t.fills,"이익 건수":t.wins,"환매 대비 월평균(bp)":t.vs_buy_bp,
        "최대 기여 제거(bp)":t.no_top_bp,"상승 참여율(%)":t.up,"하락 참여율(%)":t.down,
        "ES95 손실(%)":t.es95,"롤업 만기":t.dates})
    assert not r["모형"].isna().any()
    save(r.round(7),out,"summary_ko")
    a=pd.read_csv(out/"predictions.csv")
    u=a[a.scenario.isin(["base","both"])&a.model.isin(COMPACT)]
    v=pd.DataFrame({"표본":u.scenario.map(SCOPE),"만기":u.expiry,"신호일":u.signal,"주문일":u.order_date,
        "시점":u.stage.map(ST),"RV 기간(일)":u.horizon,"모형":u.model.map(NAME),
        "RV(연율 %)":u.rv_input,"학습 RV 최저(%)":u.lo_rv,"학습 RV 최고(%)":u.hi_rv,
        "방향":u.direction.map(ZONE),"범위 산출 건수":u.n_range,"같은 위치 과거 건수":u.same_n,
        "과거 초과 건수":u.same_events,"예상 상단":u.upper,"미초과 기대 차이(bp)":u.other,
        "R010 고정 손실(bp)":u.l0,"기준 확률(%)":u.p0*100,"모형 확률(%)":u.p*100,"손익분기 확률(%)":u.cutoff*100,
        "예상 차이(bp)":u.ev,"선택":np.where(u.call,"롤업","부분 환매"),"공통 체결":np.where(u.paired,"체결","미체결"),
        "만기 지수":u.terminal,"실제 초과":np.where(u.high,"초과","미초과"),"Brier":u.brier,
        "롤업-환매(bp)":u.y,"선택-환매(bp)":u.gain_bp})
    save(v.round(7),out,"by_expiry")
    return a


def chart(out):
    a=tables(out)
    x=a.query("scenario=='base' and horizon==15 and stage=='L' and model=='asym'").sort_values("expiry")
    y=x[x.direction=="below"]
    z=a.query("scenario=='base' and horizon==15 and stage=='L' and model=='strong' and direction=='below'").sort_values("expiry")
    assert z.expiry.tolist()==y.expiry.tolist()
    plt.rcParams.update({"font.family":"Malgun Gothic","axes.unicode_minus":False,"font.size":11,
                         "text.color":INK,"xtick.color":MUTED,"ytick.color":INK})
    fig=plt.figure(figsize=(14.6,8.3),facecolor="white")
    fig.text(.045,.937,"P006    /    R015        KOSPI 200    ·    134개 월물    ·    15일 실현변동성    ·    지연 주문",color=TEAL,weight="bold")
    fig.text(.044,.85,"하단 이탈 때 예측한 초과 확률은 낮아졌지만, 롤업은 없었다",fontsize=21.5,weight="bold")
    fig.text(.046,.791,"조건부 손실은 R010 기준값으로 고정했다. 초과 확률이 월물별 손익분기 확률보다 낮아야 롤업을 선택한다.",fontsize=12.4,color=MUTED)
    fig.text(.045,.703,"학습 범위와 만기 결과",fontsize=15.4,weight="bold")
    fig.text(.046,.65,"왼쪽의 초과 건수는 만기 지수가 예상 상단을 넘긴 횟수다.",fontsize=10.7,color=MUTED)
    l=fig.add_axes([.045,.282,.4,.317])
    l.axis("off")
    l.set(xlim=(0,1),ylim=(3.5,-.54))
    for k,label in enumerate(["RV 위치","초과 건수","기준 확률","비대칭 기본"]):
        l.text([.02,.4,.65,.885][k],-.04,label,va="center",ha="left" if k==0 else "center",color=MUTED,fontsize=11)
    for i,key in enumerate(ZONE,1):
        q=x[x.direction==key]
        for j,label in enumerate([ZONE[key],f"{q.high.sum()} / {len(q)}",f"{q.p0.mean():.2%}",f"{q.p.mean():.2%}"]):
            l.text([.02,.4,.65,.885][j],i,label,va="center",ha="left" if j==0 else "center",
                   color=TEAL if i==1 else INK,weight="bold" if i==1 else "normal",fontsize=12.7)
    for i in range(4):
        l.axhline(i+.46,color=GRID)
    fig.text(.05,.222,"상단 이탈 8건 중 확률을 높인 경우는 0건이었다.",fontsize=11.6,weight="bold",color=TEAL)
    fig.add_artist(plt.Line2D([.466,.466],[.205,.724],color=GRID))
    fig.text(.499,.703,"하단 이탈 6건의 롤업 결정",fontsize=15.4,weight="bold")
    fig.text(.5,.65,"손익분기 확률과의 차이(%p)가 0보다 작으면 롤업이다.",fontsize=10.7,color=MUTED)
    b=fig.add_axes([.578,.251,.354,.302])
    b.set_xlim(-9,25)
    b.set_ylim(5.5,-.5)
    b.axvspan(-9,0,color="#E6F4F1")
    b.axvline(0,color=TEAL,linewidth=1.1)
    yy=np.arange(6)
    moderate=(y.p-y.cutoff).to_numpy()*100
    force=(z.p-z.cutoff).to_numpy()*100
    b.hlines(yy,force,moderate,color="#A6BAC7",lw=1.5,zorder=2)
    b.scatter(moderate,yy,s=65,facecolors=INK,edgecolors="white",linewidth=.6,zorder=4,label="비대칭 기본")
    b.scatter(force,yy,s=112,facecolors="none",edgecolors=RUST,linewidth=1.7,zorder=5,label="강한 보정")
    for i,val in enumerate(moderate):
        b.text(val+1.,i,f"{val:+.2f}",fontsize=9.5,color=INK,va="center")
    b.set(yticks=yy,yticklabels=[d[:7].replace("-",".") for d in y.expiry],xticks=[-5,0,5,10,15,20])
    b.tick_params(length=0,pad=6)
    b.grid(axis="x",lw=.65,color=GRID)
    b.set_axisbelow(True)
    b.spines[:].set_visible(False)
    b.legend(loc="lower left",bbox_to_anchor=(-.015,1.01),borderpad=0,frameon=False,ncol=2,handlelength=1.,fontsize=10)
    fig.add_artist(plt.Line2D([.046,.948],[.163,.163],color=GRID))
    fig.text(.046,.099,"강한 보정은 5건을 롤업해 월평균 +0.304bp를 얻었다. 2025년 10월물을 제외하고 재학습하면 -0.052bp였다.",fontsize=12.1,weight="bold")
    fig.text(.046,.044,"평가 신호 16건    /    실제 초과 5건    /    편도 명목 1bp    /    일률 부분 환매 대비    ·    R015 / direction.csv, predictions.csv, performance.csv",color=MUTED,fontsize=10.1)
    fig.savefig(out/"probability.png",dpi=136)
    plt.close(fig)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("out",type=Path)
    chart(ap.parse_args().out)
