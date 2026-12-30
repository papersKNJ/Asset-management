"""R014 readable exhibits and paired phase maps from the locked tables."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
from .r002 import save
from .r014 import LEVELS,SHORT

INK="#16354C"
TEAL="#076C65"
GRAY="#50687C"
TEXT={"base":"전체","both":"두 월물 제외 재학습","direct_both":"두 월물 기여만 제거",
      "aug":"8월 제외 재학습","may":"5월 제외 재학습"}
TIME={"E":"조기","L":"지연"}
MODEL={"linear":"선형","positive":"양수"}
ZONE={"below":"하단 이탈","above":"상단 이탈","inside":"범위 안"}


def export(out):
    s=pd.read_csv(out/"performance.csv")
    t=s[s.scenario.isin(["base","both","direct_both"])].copy()
    q=pd.DataFrame({"표본":t.scenario.map(TEXT),"시점":t.stage.map(TIME),"RV 기간(일)":t.horizon,
          "출발식":t.source.map(MODEL),"하단 기준값 비중(%)":t.low_pct,"상단 기준값 비중(%)":t.high_pct,
          "월물 수":t.calendar,"평가 신호":t.eligible,"주문":t.orders,"체결":t.fills,"이익 건수":t.wins,
          "환매 대비(bp)":t.mean_bp,"미보정 대비(bp)":t.vs_original_bp,
          "최대 이익 제외(bp)":t.no_top_bp,"손실 평가 수":t.scored,"손실 MAE(bp)":t.mae,
          "손실 RMSE(bp)":t.rmse,"상승 참여율(%)":t.up,"하락 참여율(%)":t.down,"ES95 손실(%)":t.es95,
          "8월 월평균 기여(bp)":t.aug_bp,"5월 월평균 기여(bp)":t.may_bp,"롤업 체결 만기":t.dates})
    save(q.round(6),out,"summary_ko")
    a=pd.read_csv(out/"predictions.csv")
    short=pd.MultiIndex.from_frame(a[["low_pct","high_pct"]]).isin(SHORT)
    x=a[a.scenario.isin(["base","both"])&short].copy()
    rows=pd.DataFrame({"표본":x.scenario.map(TEXT),"만기":x.expiry,"신호일":x.signal,"주문일":x.order_date,
              "시점":x.stage.map(TIME),"RV 기간(일)":x.horizon,"출발식":x.source.map(MODEL),
              "하단 기준값 비중(%)":x.low_pct,"상단 기준값 비중(%)":x.high_pct,
              "훈련 건수":x.n_severe,"훈련 최저(%)":x.lo_rv,"훈련 최고(%)":x.hi_rv,
              "연율 RV(%)":x.rv_input,"이탈 방향":x.direction.map(ZONE),"적용 기준값 비중(%)":x.weight*100,
              "상단 초과 확률(%)":x.p*100,"보정 전 손실(bp)":x.start,"R010 손실(bp)":x.l0,
              "적용 손실(bp)":x.estimate,"손익분기 손실(bp)":x.break_even_loss,"예상 차이(bp)":x.ev,
              "선택":np.where(x.call,"롤업","부분 환매"),"공통 체결":np.where(x.paired,"체결","미체결"),
              "예상 상단":x.upper,"만기 지수":x.terminal,"실제 초과 손실(bp)":x.loss,
              "절대오차(bp)":x.mae_component,"롤업-환매(bp)":x.y,"선택-환매(bp)":x.gain_bp})
    save(rows.round(6),out,"by_expiry")
    return s


def chart(out):
    s=export(out)
    q=s.query("horizon==15 and stage=='L' and source=='linear'")
    plt.rcParams.update({"font.family":"Malgun Gothic","axes.unicode_minus":False,"font.size":11,
                         "text.color":INK,"xtick.color":GRAY,"ytick.color":INK})
    fig=plt.figure(figsize=(14.4,8.15),facecolor="white")
    fig.text(.046,.94,"P006    /    R014        KOSPI 200    ·    134개 월물    ·    15일 실현변동성    ·    지연 주문",weight="bold",color=TEAL)
    fig.text(.045,.853,"두 월물을 빼면 비대칭 보정의 추가 이익은 사라졌다",weight="bold",fontsize=22)
    fig.text(.046,.79,"각 칸은 일률 부분 환매 대비 월평균 손익 차이(bp)다. 행과 열은 실현변동성이 학습 범위를 벗어났을 때의 R010 기준값 비중이다.",
             fontsize=11.8,color=GRAY)
    for n,(scenario,title,sub) in enumerate([
            ("base","전체  ·  평가 신호 16건","상단만 50% 보정하면 5월물 손실을 피하고 8월물 이익은 남았다."),
            ("both","두 월물 제외 재학습  ·  평가 신호 14건","하단을 보정하지 않으면 2024년 7월물 한 건만 남았다.")]):
        dx=.475*n
        fig.text(.046+dx,.692,title,fontsize=15.2,weight="bold")
        fig.text(.046+dx,.644,sub,fontsize=10.8,color=GRAY)
        a=fig.add_axes([.112+dx,.214,.347,.338])
        vals=q[q.scenario==scenario].pivot(index="low_pct",columns="high_pct",values="mean_bp")
        a.set_xlim(-.5,5.5)
        a.set_ylim(5.5,-.5)
        for i,y in enumerate(LEVELS):
            for j,x in enumerate(LEVELS):
                value=vals.at[y,x]
                color,txt=("#077169","white") if value>.3 else (("#ADE2D5","#075447") if value>0 else
                          (("#F6D6CA","#8E3817") if value<0 else ("#EFF3F6","#687E8F")))
                a.add_patch(Rectangle((j-.49,i-.482),.98,.964,facecolor=color,edgecolor="none"))
                a.text(j,i,"0" if abs(value)<1e-10 else f"{value:+.3f}",fontsize=11.2,
                       color=txt,weight="bold" if value>0 else "normal",va="center",ha="center")
        a.set_xticks(range(6),[str(k)+"%" for k in LEVELS])
        a.set_yticks(range(6),[str(k)+"%" for k in LEVELS])
        a.xaxis.tick_top()
        a.xaxis.set_label_position("top")
        a.set_xlabel("상단 이탈 시 비중",labelpad=9,color=INK,weight="bold")
        a.set_ylabel("하단 이탈 시 비중",labelpad=9,color=INK,weight="bold")
        a.tick_params(length=0,pad=5)
        a.spines[:].set_visible(False)
    fig.add_artist(plt.Line2D([.046,.942],[.168,.168],color="#DAE4EA"))
    fig.text(.046,.106,"재학습 후 +0.110bp는 미보정식과 같은 결과다. 하단에도 10%를 적용하면 마지막 롤업이 사라진다.",
             fontsize=12.5,weight="bold")
    fig.text(.046,.049,"선형 손실식  ·  범위 안은 미보정  ·  편도 1bp  ·  2022년 8월과 2026년 5월은 제외 분석에서 환매로 유지    |    R014 / performance.csv",fontsize=10.1,color=GRAY)
    fig.savefig(out/"asymmetry.png",dpi=135)
    plt.close(fig)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("out",type=Path)
    chart(ap.parse_args().out)
