"""Descriptive figure. Colors and x positions use ex post outcomes only."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

INK="#102E46"
MUTED="#486279"
GRID="#DDE6EB"
COLORS={"nonpositive":"#B64721","inside":"#00806F","above":"#365EAB"}


def main(out):
    plt.rcParams.update({"font.family":"Malgun Gothic","axes.unicode_minus":False,"font.size":11,
                         "text.color":INK,"axes.labelcolor":MUTED,"xtick.color":MUTED,
                         "ytick.color":MUTED,"axes.titleweight":"bold","axes.titlecolor":INK})
    a=pd.read_csv(out/"paths.csv").query("ready")
    d=pd.read_csv(out/"spot_daily.csv")
    c=pd.read_csv(out/"payoff.csv")
    fig,(left,right)=plt.subplots(1,2,figsize=(14.6,8.1))
    fig.subplots_adjust(left=.067,right=.966,top=.706,bottom=.212,wspace=.22)
    fig.text(.055,.941,"P006    /    R009      ·      KOSPI 200      /      134개 월물",fontsize=11,
             weight="bold",color=COLORS["inside"])
    fig.text(.054,.872,"신호일 대비 IV√T 이내로 오른 7건에서 조기 롤업이 모두 앞섰다",fontsize=22,weight="bold")
    fig.text(.055,.819,"신호일 종가에서 출발한 단순수익률을 당시 잔존 변동폭으로 나눴다. 색은 사후에 확인한 만기 상승폭을 뜻한다.",
             color=MUTED,fontsize=12)
    for ax in [left,right]:
        ax.spines[:].set_visible(False)
        ax.grid(axis="y",color=GRID,lw=.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0,pad=6)
        ax.axhline(0,color=MUTED,lw=1.1)
    left.set_title("신호일부터 만기까지의 종가 경로  ·  24건",loc="left",pad=17,fontsize=14)
    left.axhspan(0,1,color="#E8F6F1",zorder=-3)
    left.axhline(1,color=COLORS["inside"],lw=.95,ls="--")
    for v in a.itertuples():
        g=d[d.base==v.base]
        x=100*g.from_signal/v.n_post
        color=COLORS[v.band]
        left.plot(x,g.z,lw=1.35,alpha=.74,color=color)
        left.scatter([100],[v.z_end],s=29,color=color,edgecolor="white",lw=.6,zorder=4)
    left.set(ylim=(-2.2,3.1),xlim=(-1,102),yticks=np.arange(-2,4))
    left.set_xticks([0,25,50,75,100],["신호일","25%","50%","75%","만기"])
    left.set_xlabel("잔여 거래일 중 경과한 비율",labelpad=9)
    left.set_ylabel("신호일 대비 지수 수익률  /  IV√T",labelpad=9)
    leg=[Line2D([],[],lw=2.8,color=u,label=s) for u,s in zip(COLORS.values(),["0 이하  6건","0 초과~1배  7건","1배 초과  11건"])]
    left.legend(handles=leg,loc="upper left",borderaxespad=.25,frameon=False,ncol=1,fontsize=10)
    right.set_title("만기 손익 차이  ·  조기 23건, 지연 24건",loc="left",pad=17,fontsize=14)
    right.axvspan(0,1,color="#E8F6F1",zorder=-3)
    right.axvline(1,color=COLORS["inside"],lw=.95,ls="--")
    right.axvline(0,color=MUTED,lw=.9,ls=":")
    right.set(ylim=(-393,112),xlim=(-2.08,3.05),xticks=np.arange(-2,4),yticks=np.arange(-350,101,50))
    right.set_xlabel("만기 지수 수익률  /  신호일 IV√T",labelpad=9)
    right.set_ylabel("롤업 - 부분 환매  (bp)",labelpad=8)
    for _,g in c.groupby("base"):
        right.plot(g.z_end,g.y,c="#9BAFBF",lw=1.6,zorder=2)
    for st,marker in [("L","^"),("E","o")]:
        g=c[c.stage==st]
        col=g.band.map(COLORS)
        right.scatter(g.z_end,g.y,marker=marker,s=56 if st=="E" else 78,
                      facecolors=col if st=="E" else "white",
                      edgecolors="white" if st=="E" else col,lw=1.1 if st=="E" else 1.6,zorder=4)
    for exp,where,txt in [("2026-01-08",(1.65,82),"2026년 1월  지연"),("2026-05-14",(.88,-338),"2026년 5월  지연만 체결")]:
        r=c.query("stage=='L' and expiry==@exp").iloc[0]
        right.annotate(txt,(r.z_end,r.y),xytext=where,color=MUTED,fontsize=9.5,
                       arrowprops={"arrowstyle":"-","color":MUTED,"lw":.9,"shrinkB":6})
    right.legend(handles=[Line2D([],[],marker=m,color=INK,mfc=f,ms=7,lw=0,label=l) for m,f,l in
                 [("o",INK,"조기  t+1"),("^","white","지연  t+3")]],frameon=False,loc="upper left",fontsize=10)
    fig.add_artist(Line2D([.054,.962],[.115,.115],color=GRID,lw=1.1,transform=fig.transFigure))
    fig.text(.055,.071,"양수는 롤업 우위, 음수는 부분 환매 우위다. 같은 월물의 두 결과를 선으로 이었다. 거래비용은 각 매매 명목의 1bp다.",fontsize=10.8)
    fig.text(.055,.031,"사전 예측  |  만기 상승폭과 되돌림을 함께 맞힌 경우는 16건 중 모형 2건, 과거 빈도 3건이었다.",color=MUTED,fontsize=10.8)
    fig.savefig(out/"paths.png",dpi=175,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    main(parser.parse_args().out)
