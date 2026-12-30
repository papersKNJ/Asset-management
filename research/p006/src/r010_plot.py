"""R010. Signal-time estimates with realized outcomes shown separately."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK="#152F48"
GREY="#50657A"
TEAL="#00786C"
BLUE="#2B579A"
RUST="#B14B1B"
GRID="#DFE7EF"


def main(out):
    plt.rcParams.update({"font.family":"Malgun Gothic","axes.unicode_minus":False,"font.size":11,
                         "text.color":INK,"xtick.color":GREY,"ytick.color":INK,
                         "axes.titlecolor":INK,"axes.labelcolor":GREY})
    a=pd.read_csv(out/"decisions.csv").query("forecast")
    e=a[a.stage=="E"].reset_index(drop=True)
    l=a[a.stage=="L"].reset_index(drop=True)
    assert e.base.equals(l.base)
    y=np.arange(len(e))
    fig,(left,mid,right)=plt.subplots(1,3,figsize=(15.7,9.25),gridspec_kw={"width_ratios":[1.25,1.,.88]})
    fig.subplots_adjust(left=.097,right=.96,top=.719,bottom=.172,wspace=.145)
    fig.text(.049,.949,"P006     /     R010       ·       KOSPI 200       /       134개 월물",color=TEAL,fontsize=11,weight="bold")
    fig.text(.048,.881,"우위 구간을 추정했지만, 롤업의 기대손익은 16건 모두 음수였다",weight="bold",fontsize=22)
    fig.text(.049,.831,"신호일 정보로 구간과 확률을 추정한 뒤, 만기 지수를 사후에 대조했다. 손익은 부분 환매 대비 월초 자본 기준이다.",
             fontsize=12,color=GREY)
    for ax in (left,mid,right):
        ax.spines[:].set_visible(False)
        ax.set_ylim(len(e)-.4,-.6)
        ax.set_yticks(y,[])
        ax.grid(axis="y",color=GRID,lw=.75)
        ax.grid(axis="x",color=GRID,lw=.75,ls=":")
        ax.tick_params(length=0,pad=6)
        ax.set_axisbelow(True)
    left.set_title("조기   |   예상 우위 구간과 실제 만기",loc="left",fontsize=14,pad=38,weight="bold")
    left.set_yticks(y,[x[:7].replace("-",".") for x in e.expiry])
    left.axvline(0,color=GREY,alpha=.55,lw=.9)
    left.hlines(y,e.lower_z,e.upper_z,lw=8,color="#A9DDD1",zorder=2,label="예상 구간")
    for sign,label,color in (("low","하단 미달",RUST),("in","구간 내",TEAL),("high","상단 초과",BLUE)):
        m=e["where"].eq(sign)
        left.scatter(e.z_end[m],y[m],s=65,color=color,edgecolors="white",lw=1.1,zorder=4,label=label)
    left.set(xlim=(-2,2.9),xticks=np.arange(-2,3),xlabel="신호일 대비 만기 수익률  /  IV√T")
    mid.set_title("조기   |   구간 진입 확률과 손익분기 확률",loc="left",fontsize=13.6,pad=38,weight="bold")
    mid.hlines(y,e.p_in*100,e.p_star*100,color="#95AAB8",lw=1.7)
    mid.scatter(100*e.p_in,y,color=TEAL,s=48,label="예상 진입 확률",zorder=4)
    mid.scatter(100*e.p_star,y,facecolors="white",marker="D",s=39,edgecolors=RUST,
                lw=1.6,label="손익분기 확률",zorder=4)
    mid.set(xlim=(30,71),xticks=[30,40,50,60,70],xlabel="확률  (%)")
    right.set_title("두 시점의 예상 손익 차이",loc="left",fontsize=14,pad=38,weight="bold")
    right.hlines(y,e.ev,l.ev,color="#9BB0C3",lw=1.5)
    right.scatter(e.ev,y,s=45,color=BLUE,label="조기  t+1",zorder=4)
    right.scatter(l.ev,y,s=52,marker="^",facecolors="white",edgecolors=INK,lw=1.5,label="지연  t+3",zorder=4)
    right.axvline(0,color=INK,lw=1)
    right.set(xlim=(-42,2),xticks=[-40,-30,-20,-10,0],xlabel="롤업 - 부분 환매  (bp)")
    for ax in (left,mid,right):
        ax.legend(loc="lower left",bbox_to_anchor=(-.018,1.012),frameon=False,ncol=4 if ax is left else 2,
                  handlelength=1.1,handletextpad=.5,columnspacing=1.35,borderaxespad=0,fontsize=10)
        ax.xaxis.labelpad=9
    fig.add_artist(plt.Line2D([.049,.96],[.094,.094],color=GRID,lw=1.1,transform=fig.transFigure))
    fig.text(.05,.054,"손익분기 확률은 구간 안의 평균 이득과 밖의 평균 손실로 계산했다. 조기와 지연 모두 예상 진입 확률이 이 기준에 미달했다.",fontsize=11)
    fig.text(.05,.021,"기존 24개 신호 중 첫 8건은 학습에 사용했다. 2026년 5월물의 조기 주문은 미체결로 처리하고 지수 경로는 평가에 남겼다.",fontsize=10.6,color=GREY)
    fig.savefig(out/"windows.png",dpi=175,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("out",type=Path)
    main(ap.parse_args().out)
