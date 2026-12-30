"""R012 figure from locked output tables."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd
import numpy as np

INK="#15324A"
MUTE="#49657A"
TEAL="#087467"
RUST="#AE4016"
GRID="#D8E4ED"


def main(out):
    plt.rcParams.update({"font.family":"Malgun Gothic","axes.unicode_minus":False,"font.size":11,
                         "text.color":INK,"xtick.color":MUTE,"ytick.color":INK,
                         "axes.titlecolor":INK,"axes.labelcolor":MUTE})
    d=pd.read_csv(out/"performance.csv").query("scope=='base'").set_index(["stage","horizon","method"])
    a=pd.read_csv(out/"august.csv").query("horizon==10 and method=='linear'").set_index("stage")
    fig=plt.figure(figsize=(14.2,8.15))
    fig.text(.053,.94,"P006    /    R012       ·       KOSPI 200       /       134개 월물",color=TEAL,fontsize=11,weight="bold")
    fig.text(.052,.856,"10일 모형의 이득은 손실 추정식을 바꾸자 사라졌다",fontsize=23,weight="bold")
    fig.text(.054,.801,"부분 환매 대비 월평균 손익 차이(bp)와 롤업 체결 건수다. 신호일의 콜 IV 스큐와 5일 모멘텀은 고정했다.",
             fontsize=12.5,color=MUTE)
    ax=fig.add_axes([.052,.276,.545,.435])
    ax.axis("off")
    ax.set_xlim(0,4.86)
    ax.set_ylim(4.12,-1.15)
    for col,k in [(1.86,"기존 선형 모형"),(3.86,"양수 보정 모형")]:
        ax.text(col,-.85,k,ha="center",va="center",weight="bold",fontsize=13.5)
    for i,k in enumerate(["기간","조기","지연","조기","지연"]):
        ax.text(.43 if not i else i+.36,-.28,k,ha="center",va="center",color=MUTE)
    for row,n in enumerate([5,10,15,20]):
        ax.text(.43,row+.48,f"{n}일",ha="center",va="center",fontsize=13,weight="bold")
        for j,(method,st) in enumerate([("linear","E"),("linear","L"),("positive","E"),("positive","L")]):
            v=d.loc[(st,n,method)]
            x=.86+j
            value=v.vs_buy_bp
            face="#F0F4F7" if not value else ("#D7F0E9" if value>0 else "#FDE4D8")
            color=MUTE if not value else (TEAL if value>0 else RUST)
            ax.add_patch(plt.Rectangle((x+.015,row+.02),.97,.95,facecolor=face,ec="none"))
            ax.text(x+.5,row+.37,f"{value:+.3f}" if value else "0.000",ha="center",va="center",color=color,
                     weight="bold",fontsize=13.2)
            ax.text(x+.5,row+.71,f"{int(v.fills)}건",ha="center",va="center",color=MUTE,fontsize=9.7)
    ax.axvline(2.86,lw=1,color=GRID)
    bx=fig.add_axes([.687,.29,.269,.344])
    fig.text(.645,.69,"10일 모형에서 2022년 8월물의 영향",fontsize=13.2,weight="bold")
    for sp in bx.spines.values():
        sp.set_visible(False)
    bx.set_axisbelow(True)
    bx.grid(axis="y",color=GRID,linewidth=.8)
    bx.tick_params(length=0,pad=6)
    bx.set_ylim(0,.71)
    bx.set_xlim(-.42,2.44)
    bx.set_xticks([0,1,2],["기존 성과","직접 기여 제외","제외 후 재학습"])
    bx.set_yticks([0,.2,.4,.6])
    bx.set_ylabel("월평균 차이  (bp)",labelpad=5)
    for st,dx,col,lab in [("E",-.175,TEAL,"조기"),("L",.175,"#356198","지연")]:
        vals=a.loc[st,["full_bp","direct_bp","refit_bp"]].to_numpy(float)
        x=np.arange(3)+dx
        bx.bar(x,vals,width=.28,color=col,label=lab)
        for z,v in zip(x,vals):
            bx.text(z,v+.019,f"{v:.3f}",fontsize=9.8,color=col,ha="center",weight="bold")
    bx.legend(frameon=False,ncol=2,loc="upper right",bbox_to_anchor=(1.02,1.08),fontsize=10,handlelength=1.15)
    fig.add_artist(Line2D([.052,.96],[.187,.187],color=GRID,lw=1.2,transform=fig.transFigure))
    fig.text(.054,.135,"2022년 8월물",fontsize=11.5,weight="bold",color=TEAL)
    fig.text(.182,.135,"기존 10일 이득 중 조기 90.5%, 지연 91.7%를 차지했다. 당시 기존 식은 초과 손실을 0으로 추정했다.",fontsize=11.5)
    fig.text(.054,.082,"2026년 5월물",fontsize=11.5,weight="bold",color=RUST)
    fig.text(.182,.082,"지연 15일 모형이 10일보다 한 건 더 롤업한 달이다. 이 한 건에서 부분 환매보다 368.40bp 뒤처졌다.",fontsize=11.5)
    fig.text(.054,.026,"조기와 지연은 신호일로부터 각각 1·3거래일 후에 주문한다. 모든 월물의 명목 매매비용은 편도 1bp다.",fontsize=10.2,color=MUTE)
    fig.savefig(out/"stability.png",dpi=175,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("out",type=Path)
    main(ap.parse_args().out)
