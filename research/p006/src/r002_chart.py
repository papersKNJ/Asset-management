"""Chart from the saved R002 outputs. Run from P006."""
from pathlib import Path
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import StrMethodFormatter
import numpy as np
import pandas as pd


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    p=parser.parse_args().out
    plt.rcParams.update({"font.family":"Malgun Gothic","axes.unicode_minus":False,"font.size":11})
    ink="#122e42"
    muted="#486475"
    colors={0:ink,2:"#b7632d",5:"#00776b",8:"#545fc0"}
    labels={0:"현물 TR",2:"2% OTM",5:"5% OTM",8:"8% OTM"}
    def text(x,y,s,size=12,c=ink,b=False):
        fig.text(x,y,s,color=c,fontsize=size,va="center",weight="bold" if b else "normal")
    def tidy(ax):
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(colors=muted,length=0,pad=8)
        ax.grid(axis="y",color="#e0e7ed",zorder=0)
        ax.set_axisbelow(True)
    x=pd.read_csv(p/"cycles.csv",parse_dates=["base","expiry"])
    f=pd.concat([pd.read_csv(p/k) for k in ["performance.csv","extra_scenarios.csv"]]).set_index(["scenario","m"])
    fig=plt.figure(figsize=(12,10.8),facecolor="white")
    text(.065,.962,"P006   /   R002       KOSPI 200     |     2015.08.13 – 2026.10.08     |     134개 월물",11,colors[5],True)
    text(.065,.91,"5% OTM의 수익률 우위는 매도한 월물에 따라 달라졌다",20,ink,True)
    text(.065,.865,"01    월물 만기별 순자산     ·     최초 1,000, 매도 비율 100%, 편도 비용 1bp",12,muted,True)
    ax=fig.add_axes([.105,.554,.74,.267])
    tidy(ax)
    for m in [0,8,5,2]:
        g=x[x.m==m]
        ax.plot([g.base.iloc[0],*g.expiry],[1000,*g.nav_end],lw=2.2,c=colors[m])
        ax.annotate(f"{labels[m]}   {g.nav_end.iloc[-1]:,.0f}",(g.expiry.iloc[-1],g.nav_end.iloc[-1]),
                    xytext=(8,0),textcoords="offset points",color=colors[m],weight="bold",va="center")
    ax.set_xlim(x.base.min(),x.expiry.max())
    ax.set_ylim(500,x.nav_end.max()*1.04)
    ax.xaxis.set_major_locator(mdates.YearLocator(1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    text(.065,.477,"02    연복리수익률 비교     ·     모든 경우에 같은 134개 월물 유지",12,muted,True)
    ax=fig.add_axes([.25,.18,.676,.25])
    tidy(ax)
    ax.grid(False,axis="y")
    ax.grid(True,axis="x",color="#e0e7ed")
    modes=["base","neighbor","common","common_clean"]
    names=["기본 모의","경고 종가만 주변가로 대체","공통 진입 129개만 매도","공통 진입 중 경고 없는\n127개만 매도"]
    for j,m in enumerate([2,5,8]):
        vals=[f.at[(s,m),"cagr"] for s in modes]
        y=np.arange(4)*1.3+j*.30
        ax.barh(y,vals,.24,color=colors[m])
        for yy,value in zip(y,vals):
            ax.text(value+.12,yy,f"{value:.2f}%",color=colors[m],fontsize=10,va="center",weight="bold")
    ax.set_yticks(np.arange(4)*1.3+.30,names)
    ax.set_xlim(0,14)
    ax.set_xticks(np.arange(0,15,2),[f"{i}%" for i in range(0,15,2)])
    ax.invert_yaxis()
    text(.065,.106,"8%가 진입하지 못한 5개 월물에서 5%의 옵션 손익은 모두 양수였다. 같은 월물에만 콜을 팔면 8%가 앞선다.",11.8,ink,True)
    text(.065,.068,"공통 진입 조건을 충족하지 못하면 현물만 보유한다. 주변가 대체와 공통 진입은 사후 민감도 점검이다.",10.5,muted)
    text(.065,.038,"자료   P006/R002    cycles.csv, performance.csv, extra_scenarios.csv      |      세전 지수 모의, 실체결 미확인",9.5,muted)
    fig.savefig(p/"performance.png",dpi=160)
    plt.close(fig)


if __name__=="__main__":
    main()
