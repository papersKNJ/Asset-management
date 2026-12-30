"""Publication figure for the R004 same-D comparator and tail definitions."""
import argparse
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter

ink="#172f42"
muted="#4a6176"
green="#00766b"
amber="#b45120"
purple="#5458a6"
grid="#dce5ec"
plt.rcParams.update({"font.family":"Malgun Gothic","axes.unicode_minus":False,"font.size":11,
                     "text.color":ink,"axes.labelcolor":muted,"xtick.color":muted,"ytick.color":muted})


def style(ax,label):
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y",color=grid,lw=.85)
    ax.tick_params(length=0,pad=7)
    ax.set_title(label,loc="left",fontsize=13,weight="bold",pad=14,color=ink)


def label(ax,x,y,s,dx,dy,color=ink):
    ax.annotate(s,(x,y),xytext=(dx,dy),textcoords="offset points",
                fontsize=10.5,color=color,weight="bold",va="center")


def main(p):
    a=pd.read_csv(p/"grid.csv")
    goals=pd.read_csv(p/"targets.csv").query('scenario=="base"')
    goal=goals.query('target_down==90 and m==5').iloc[0]
    fig=plt.figure(figsize=(13,6.75),facecolor="white")
    fig.text(.055,.917,"매도 비율을 줄이면 상승과 하락에 모두 더 참여한다",fontsize=21,weight="bold")
    fig.text(.055,.853,"KOSPI 200  ·  134개 완결 월물  ·  고정 행사가, 다음 거래일 매도, 편도 명목 1bp  ·  2015년 8월 ~ 2026년 10월",color=muted,fontsize=11.4)
    left=fig.add_axes([.092,.233,.39,.49])
    style(left,"상승 참여율 U  (%)")
    left.set(xlim=(69,101.8),ylim=(54,104),xticks=[70,75,80,85,90,95,100],yticks=[60,70,80,90,100])
    left.set_xlabel("하락 참여율 D  (%)",labelpad=10)
    for m,color,ls in [(2,amber,"--"),(8,purple,"-."),(5,green,"-")]:
        row=goals[(goals.m==m)&goals.feasible].sort_values("down").iloc[0]
        left.plot([row.down,100],[row.up,100],color=color,lw=2.8 if m==5 else 1.9,ls=ls)
        left.scatter(row.down,row.up,color=color,s=44,zorder=4)
        if m==2:
            label(left,row.down,row.up,"2% 전량",7,-2,color)
        if m==8:
            label(left,row.down,row.up,"8% 전량",-36,-15,color)
        if m==5:
            label(left,row.down,row.up,"5% 전량",-42,13,color)
    left.plot([90,90],[54,goal.up],color=muted,alpha=.65,ls=":",lw=1.1)
    left.plot([69,90],[goal.up,goal.up],color=muted,alpha=.65,ls=":",lw=1.1)
    left.scatter([90,100],[goal.up,100],s=70,zorder=5,facecolors=[green,ink],edgecolors="white",lw=1.1)
    left.annotate("5% 콜 47.53% 매도\nD 90%   /   U 86.65%",(90,goal.up),
                  xytext=(72.3,94.7),textcoords="data",va="center",fontsize=11,color=green,weight="bold",
                  arrowprops=dict(arrowstyle="-",color=green,connectionstyle="arc3,rad=0.16",lw=1.05))
    label(left,100,100,"현물",-37,2)
    right=fig.add_axes([.564,.233,.4,.49])
    style(right,"5% OTM의 월물 손실 평균  (%)")
    right.set(xlim=(-2,104),ylim=(9,10.85),xticks=[0,25,50,75,100],yticks=[9,9.5,10,10.5])
    right.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    right.set_xlabel("명목 매도 비율  (%)",labelpad=10)
    for key,color,ls in [("es95",green,"-"),("stock_tail_loss",amber,"--")]:
        right.plot(a.q_pct,a[key],lw=2.6,c=color,ls=ls)
        b=a[a.q_pct%25==0]
        right.scatter(b.q_pct,b[key],s=45,c=color,edgecolors="white",linewidths=1,zorder=3)
    label(right,0,a.es95.iat[0],"10.74",8,1)
    label(right,100,a.es95.iat[-1],"10.06",-30,14,green)
    label(right,100,a.stock_tail_loss.iat[-1],"9.10",-17,16,amber)
    label(right,41,a.es95.iat[41],"전략별 최악 5%  (ES95)",0,17,green)
    label(right,22,9.88,"현물 최악 5% 고정",-38,0,amber)
    right.plot([25,25],[9.96,a.stock_tail_loss.iat[25]-.04],lw=.8,c=amber)
    fig.text(.055,.058,"왼쪽은 목표 외가격도별 전량 매도와 현물을 잇는 선입니다. 오른쪽은 각 비율의 손실 순위를 다시 정한 경우와 현물의 손실 순위를 고정한 경우입니다.",color=muted,fontsize=10.3)
    fig.savefig(p/"baseline.png",dpi=165)
    plt.close(fig)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("out",type=Path)
    main(ap.parse_args().out)
