"""R008 paired scientific plot, using only frozen output tables."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

BLUE="#1A476B"
TEAL="#007A72"
RUST="#B54C19"
INK="#162D43"
GREY="#496177"
GRID="#DFE6ED"


def main(out):
    plt.rcParams.update({"font.family":"Malgun Gothic","axes.unicode_minus":False,
                         "font.size":11,"text.color":INK,"axes.labelcolor":GREY,
                         "xtick.color":GREY,"ytick.color":GREY,"axes.titleweight":"bold"})
    d=pd.read_csv(out/"decisions.csv")
    # Both clocks refer to the same t. Plot the 16 different inputs only once.
    a=d[(d.stage=="E")&d.forecast]
    b=pd.read_csv(out/"bootstrap.csv").query("block==6 and metric=='brier'")
    assert len(a)==16
    fig=plt.figure(figsize=(14,7.35))
    fig.text(.048,.936,"P006    /    R008       신호일 정보의 추가 예측력",fontsize=12,color=GREY)
    fig.text(.046,.854,"두 변수로 근사한 순감마와 실제 순감마가 같은 6개 월물을 골랐다",fontsize=21,weight="bold")
    x=fig.add_axes([.083,.259,.294,.548])
    x.set_aspect("equal",adjustable="box")
    x.set(xlim=(1,21.5),ylim=(1,21.5),xticks=[5,10,15,20],yticks=[5,10,15,20])
    x.set_xlabel("IV√T와 순델타로 근사한 순감마 절댓값",labelpad=9)
    x.set_ylabel("기존 두 콜의 순감마 절댓값",labelpad=9)
    x.plot([1,21.5],[1,21.5],ls="--",color="#8196A8",lw=1.2,zorder=1)
    for gate,colour,marker,txt in [(True,TEAL,"s","롤업 6개"),(False,BLUE,"o","부분 환매 10개")]:
        g=a[a.raw_gate==gate]
        assert g.proxy_gate.eq(gate).all()
        x.scatter(-g.proxy,-g.gamma,color=colour,marker=marker,s=62,edgecolors="white",lw=.7,zorder=4,label=txt)
    x.legend(loc="upper left",frameon=False,borderpad=.2,handletextpad=.25,fontsize=10.8)
    x.text(20.6,2.1,"신호일 16개  ·  중앙값 규칙",ha="right",color=GREY,fontsize=10.5)
    y=fig.add_axes([.554,.259,.389,.548])
    y.axvline(0,color="#7A8E9E",lw=1.35,ls="--",zorder=1)
    y.set(ylim=(-.62,2.72),xlim=(-.098,.042),xticks=[-.09,-.06,-.03,0,.03],
          yticks=[2,1,0],yticklabels=["순감마 추가\n전체 평가","순감마 추가\n두 월물 빼고 재학습","근사식 통제 후\n잔여 감마 추가"])
    y.set_xticklabels(["-0.09","-0.06","-0.03","0","+0.03"])
    y.set_xlabel("승률 예측오차 감소량  (양수일수록 개선)",labelpad=10)
    for idx,(pair,scenario) in enumerate([("B_G","base"),("B_G","both_refit"),("P_N","base")]):
        for h,stage,clr,mark,label in [(.125,"E",TEAL,"o","조기"),(-.125,"L",RUST,"s","지연")]:
            e=b.query("pair==@pair and scenario==@scenario and stage==@stage").iloc[0]
            h0=2-idx+h
            y.plot([e.lo,e.hi],[h0,h0],color=clr,lw=2.4,solid_capstyle="round")
            y.scatter(e.estimate,h0,color=clr,s=66,marker=mark,zorder=5,edgecolor="white",lw=.75,
                      label=label if idx==0 else None)
    for offset in [.5,1.5]:
        y.axhline(offset,color=GRID,lw=.8)
    y.legend(loc="upper left",frameon=False,ncols=2,columnspacing=.9,handletextpad=.1,fontsize=10.7)
    for ax in [x,y]:
        ax.tick_params(length=0,pad=7)
        ax.grid(axis="both" if ax==x else "x",color=GRID,linewidth=.8)
        ax.set_axisbelow(True)
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.add_artist(Line2D([.046,.954],[.135,.135],transform=fig.transFigure,color=GRID))
    fig.text(.048,.086,"왼쪽은 신호일의 순감마를 과거 중앙값과 비교한 R007의 탐색 규칙이다. 오른쪽은 두 모형의 Brier 점수 차이와 6개월 블록 95% 구간이다.",color=GREY,fontsize=10.8)
    fig.text(.048,.041,"134개 월물 중 초기 학습 뒤 조기 15건과 지연 16건을 채점했다. 두 월물은 2022년 8월물과 2025년 10월물이다. 재학습 때도 전체 기간은 유지했다.",color=GREY,fontsize=10.6)
    fig.savefig(out/"gamma.png",dpi=170,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("out",type=Path)
    main(ap.parse_args().out)
