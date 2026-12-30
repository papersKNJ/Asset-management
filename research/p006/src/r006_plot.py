"""Korean two-panel scientific figure for the t+1 matched sample."""
from pathlib import Path
import argparse
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

NAVY="#162E45"
GRAY="#50667B"
ROLL="#AF491C"
BUY="#006D72"


def main(out):
    plt.rcParams.update({"font.family":"Malgun Gothic","axes.unicode_minus":False,
                         "font.size":11,"text.color":NAVY,"axes.labelcolor":GRAY,
                         "xtick.color":GRAY,"ytick.color":GRAY,"axes.titleweight":"bold"})
    row=pd.read_csv(out/"exposure_summary.csv").query("stage=='E' and when=='order_date'").iloc[0]
    t=pd.read_csv(out/"terminal.csv").query("stage=='E' and move_pct<=6")
    g=t.groupby("move_pct").gap_bp
    y=g.mean()
    x=y.index.to_numpy()
    fig,ax=plt.subplots(1,2,figsize=(13.2,6.4))
    fig.subplots_adjust(left=.068,right=.974,bottom=.245,top=.704,wspace=.195)
    fig.text(.045,.931,f"P006    /    R006       조기 주문  t+1     ·     순델타 일치  {row.n}건",color=GRAY,fontsize=11)
    fig.text(.044,.853,"순델타를 맞춘 뒤, 지수가 더 오르면 두 전략은 어떻게 달라질까?",fontsize=21,weight="bold")
    for a in ax:
        a.grid(axis="y",color="#DBE4EB",linewidth=.85)
        a.set_axisbelow(True)
        for sp in a.spines.values():
            sp.set_visible(False)
        a.tick_params(length=0,pad=7)
        a.xaxis.set_major_formatter(FuncFormatter(lambda v,pos:f"{v:+.0f}%" if v else "0%"))
    a=ax[0]
    a.set_title("주문 직후 지수 충격에 따른 순델타  (%)",loc="left",fontsize=14,pad=19)
    a.set(xlim=(-2.22,2.95),ylim=(50,94),xticks=np.arange(-2,3),yticks=[50,60,70,80,90])
    a.axvline(0,color="#ADBCCA",lw=1,ls="--")
    for name,label,color,m in [("buy","부분 환매",BUY,"s"),("roll","롤업",ROLL,"o")]:
        d=[row[f"{name}_{k}E"] for k in ["dn2_","dn1_","","up1_","up2_"]]
        a.plot(np.arange(-2,3),d,lw=2.6,marker=m,ms=6.5,color=color)
        a.text(2.13,d[-1],f"{label}\n{d[-1]:.2f}%",weight="bold",color=color,va="center")
    a.scatter([0],[row.roll_E],c=NAVY,s=59,zorder=5,edgecolors="white")
    a.annotate(f"공통 {row.roll_E:.2f}%",(0,row.roll_E),xytext=(5,19),textcoords="offset points",weight="bold")
    a.set_xlabel("주문일 지수의 즉시 변동률",labelpad=11)
    a=ax[1]
    a.set_title("만기 지수별 손익 차이  (롤업 − 부분 환매, bp)".replace("−","-"),loc="left",fontsize=14,pad=19)
    a.set(xlim=(-4.22,6.32),ylim=(-180,122),xticks=[-4,-2,0,2,4,6],yticks=[-150,-100,-50,0,50,100])
    a.axhline(0,color=GRAY,lw=1)
    a.fill_between(x,g.quantile(.25).to_numpy(),g.quantile(.75).to_numpy(),color="#DCE6F0",zorder=0)
    a.plot(x,y.to_numpy(),color=NAVY,lw=2.6)
    for i,offset in [(-2,(0,-25)),(2,(0,13)),(6,(-24,-22))]:
        color=ROLL if y[i]>0 else BUY
        a.scatter(i,y[i],s=54,color=color,edgecolor="white",zorder=4)
        a.annotate(f"{y[i]:+.1f} bp",(i,y[i]),xytext=offset,ha="center",textcoords="offset points",color=color,weight="bold")
    a.text(-4,65,"롤업 우위",color=ROLL,weight="bold")
    a.text(-4,-119,"부분 환매 우위",color=BUY,weight="bold")
    a.set_xlabel("주문일부터 만기까지의 가정 수익률  (가격지수)",labelpad=11)
    fig.add_artist(plt.Line2D([.045,.97],[.125,.125],transform=fig.transFigure,color="#D4DFE8",lw=.9))
    fig.text(.046,.072,"왼쪽은 IV와 잔존일을 고정한 모형 평균이다. 오른쪽은 22건 모두에 같은 등락률을 적용한 뒤 월초 자본 대비 손익 차이를 계산했다.",color=GRAY,fontsize=10.5)
    fig.text(.046,.027,"오른쪽 실선은 평균, 음영은 월물별 25~75백분위다. 거래 명목당 편도 1bp와 현금 이자를 반영했다. 두 그림 모두 가상 시나리오다.",color=GRAY,fontsize=10.5)
    fig.savefig(out/"risk.png",dpi=180,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("out",type=Path)
    main(ap.parse_args().out)
