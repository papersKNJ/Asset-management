"""R011. Show chronological probability and severity errors for the delayed policy."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

INK="#16344D"
MUTE="#47627A"
GRID="#DEE7EF"
TEAL="#007A71"
RUST="#B3431C"
BLUE="#355D9F"


def main(out):
    plt.rcParams.update({"font.family":"Malgun Gothic","axes.unicode_minus":False,"font.size":11,
                         "text.color":INK,"xtick.color":MUTE,"ytick.color":INK,
                         "axes.titlecolor":INK,"axes.labelcolor":MUTE})
    g=pd.read_csv(out/"cycles.csv").query("stage=='L' and forecast")
    a=g[g.high].copy()
    fig,(left,right)=plt.subplots(1,2,figsize=(14.7,8.6),gridspec_kw={"width_ratios":[1.16,1]})
    fig.subplots_adjust(left=.103,right=.965,top=.712,bottom=.201,wspace=.278)
    fig.text(.048,.942,"P006    /    R011       ·       KOSPI 200       /       지연 주문  t+3",color=TEAL,fontsize=11,weight="bold")
    fig.text(.047,.874,"세 변수를 더한 뒤 상단 초과 확률과 손실의 예측 오차가 커졌다",fontsize=21,weight="bold")
    fig.text(.048,.821,"신호일에 추정한 롤업 우위 구간의 상단을 기준으로 삼았다. 확률은 16건, 초과 시 손실은 두 대안이 모두 체결된 5건으로 평가했다.",
             fontsize=11.8,color=MUTE)
    for ax,h in [(left,g),(right,a)]:
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=6)
        ax.grid(axis="x",color=GRID,lw=.9)
        ax.grid(axis="y",color=GRID,lw=.6,ls=":")
        ax.set_axisbelow(True)
        ax.set_yticks(range(len(h)),[v[:7].replace("-",".") for v in h.expiry])
        ax.set_ylim(len(h)-.45,-.55)
        ax.xaxis.labelpad=8
    left.set_title("상단 초과 확률    |    Brier  0.208 → 0.227",loc="left",fontsize=14,pad=40,weight="bold")
    right.set_title("초과 시 평균 절대오차    |    73.3 → 117.0bp",loc="left",fontsize=14,pad=40,weight="bold")
    y=np.arange(len(g))
    for j in y[g.high]:
        left.axhspan(j-.45,j+.45,color="#FCEDE4",zorder=-3)
        left.text(56,j,"초과",va="center",ha="center",color=RUST,fontsize=9.5)
    left.hlines(y,100*g.p0,100*g.p_full,color="#9EB1BE",lw=1.8)
    left.scatter(100*g.p0,y,s=46,facecolors="white",edgecolors=BLUE,lw=1.7,zorder=4)
    left.scatter(100*g.p_full,y,s=43,color=TEAL,zorder=5)
    left.set(xlim=(10,59),xticks=[10,20,30,40,50],xlabel="신호일 예상 확률  (%)")
    y=np.arange(len(a))
    right.hlines(y,np.minimum(a.loss,np.minimum(a.l0,a.L_full)),np.maximum(a.loss,np.maximum(a.l0,a.L_full)),color="#ACBCCA",lw=1.8)
    right.scatter(a.l0,y,s=63,facecolors="white",edgecolors=BLUE,lw=1.7,zorder=3)
    right.scatter(a.L_full,y,s=61,color=TEAL,zorder=4)
    right.scatter(a.loss,y,s=70,marker="D",color=RUST,edgecolors="white",lw=.9,zorder=5)
    for j,val in enumerate(a.loss):
        right.text(val,j-.19,f"{val:.1f}",ha="center",va="bottom",color=RUST,fontsize=10.5,weight="bold")
    right.set(xlim=(-14,398),xticks=[0,100,200,300],xlabel="부분 환매 대비 롤업 손실  (bp)")
    handles=[Line2D([],[],marker="o",mfc="white",mec=BLUE,mew=1.5,lw=0,ms=7,label="R010 기준"),
             Line2D([],[],marker="o",color=TEAL,lw=0,ms=7,label="세 변수 보정"),
             Line2D([],[],marker="D",color=RUST,lw=0,ms=7,label="실제 손실")]
    for ax,items in [(left,handles[:2]),(right,handles)]:
        ax.legend(handles=items,ncol=len(items),loc="lower left",bbox_to_anchor=(-.01,1.015),fontsize=10.5,
                  handlelength=1.1,columnspacing=1.6,handletextpad=.5,frameon=False,borderaxespad=0)
    fig.add_artist(Line2D([.047,.96],[.111,.111],color=GRID,lw=1,transform=fig.transFigure))
    fig.text(.048,.069,"왼쪽의 주황색 행은 만기 지수가 상단을 넘은 월물이다. 오른쪽은 해당 월물에서 롤업이 부분 환매에 뒤진 금액을 표시한다.",fontsize=10.8)
    fig.text(.048,.029,"2026년 1월물은 롤업이 25.65bp 앞서 손실을 0으로 기록했다. 비용 후 선택 성과에는 실제 이익을 반영했다.",fontsize=10.8,color=MUTE)
    fig.savefig(out/"upper.png",dpi=175,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("out",type=Path)
    main(ap.parse_args().out)
