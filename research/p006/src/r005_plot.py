"""R005 uncertainty at matched downside and realized differences by eligible month."""
from pathlib import Path
import argparse
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ink,muted,grey="#162e42","#486076","#dce5eb"
early,late,highlight="#00776d","#505bb0","#b7501c"
plt.rcParams.update({"font.family":"Malgun Gothic","axes.unicode_minus":False,"font.size":11,
                     "text.color":ink,"axes.labelcolor":muted,"xtick.color":muted,"ytick.color":muted})


def style(ax,title,axis):
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis=axis,color=grey,lw=.85)
    ax.tick_params(length=0,pad=7)
    ax.set_title(title,loc="left",fontsize=13,fontweight="bold",pad=12,color=ink)


def main(p):
    iv=pd.read_csv(p/"paired_intervals.csv")
    a=pd.read_csv(p/"attribution.csv")
    a=a.loc[a.status=="scheduled"].reset_index(drop=True)
    fig=plt.figure(figsize=(13.4,8.1),facecolor="white")
    fig.text(.05,.933,"두 롤업 모두 상승 참여율이 높았지만, 추정 구간은 0을 포함했다",fontsize=20,weight="bold")
    fig.text(.05,.881,"같은 하락 참여율의 5% 부분 매도 대비 차이  |  134개 월물  ·  편도 1bp  ·  점은 표본값, 가로선은 6개월 블록 재표집 95% 구간",
             fontsize=11,color=muted)
    for j,(metric,title,limits,ticks) in enumerate([
            ("G_pp","상승 참여율 차이  (%p)     ·     클수록 유리",(-2.1,7.0),[-2,0,2,4,6]),
            ("extra_es_bp","월물 손실 ES95 차이  (bp)     ·     작을수록 유리",(-9.1,1),[-8,-6,-4,-2,0])]):
        ax=fig.add_axes([.088+.482*j,.606,.382,.187])
        style(ax,title,"x")
        ax.set(xlim=limits,xticks=ticks,ylim=(-.4,1.69),yticks=[1,0],yticklabels=["조기","지연"])
        ax.axvline(0,color="#768c9e",lw=1.3)
        for k,(stage,color) in enumerate([("E",early),("L",late)]):
            b=iv.query("metric==@metric and stage==@stage and block==6").iloc[0]
            y=1-k
            ax.plot([b.lo,b.hi],[y,y],color=color,lw=2.4,solid_capstyle="round")
            ax.vlines([b.lo,b.hi],y-.08,y+.08,color=color,lw=1.5)
            ax.scatter(b.point,y,s=77,color=color,zorder=3,edgecolors="white",linewidths=1.1)
            ax.text(b.point,y+.18,f"{b.point:+.2f}",va="bottom",ha="center",weight="bold",fontsize=12,color=color)
    ax=fig.add_axes([.089,.173,.865,.283])
    style(ax,"주문을 예약한 25개 월물별 수익률 차이  ·  조기 - 지연 (bp)","y")
    ax.axhline(0,color=muted,lw=.9)
    x=np.arange(len(a))
    ax.bar(x,a.EL_bp,width=.66,color=[highlight if t=="L_only" else (early if y>=0 else late) for t,y in zip(a.group,a.EL_bp)])
    ax.set(xticks=x,xticklabels=[s[2:7].replace("-",".") for s in a.expiry],ylim=(-135,120),
           yticks=[-100,-50,0,50,100],xlim=(-.66,len(a)-.34))
    ax.tick_params(axis="x",labelsize=9,rotation=42)
    i=a.index[a.group=="L_only"].item()
    ax.annotate("지연만 체결  "+f"{a.EL_bp.iat[i]:.2f}bp",xy=(i-.4,a.EL_bp.iat[i]),xytext=(i-1.5,-109),
                ha="right",va="center",fontsize=11,color=highlight,weight="bold",arrowprops=dict(arrowstyle="-",color=highlight))
    ax.text(0,101,"조기 우위",color=early,weight="bold",fontsize=10,va="center")
    ax.text(0,-100,"지연 우위",color=late,weight="bold",fontsize=10,va="center")
    ax.text(len(a)-1,-9,"0",color=muted,ha="center",va="top",fontsize=10)
    fig.text(.05,.041,"아래 축은 만기 연월입니다. 두 시점 모두 체결된 23개에서는 차이가 평균 -0.19bp였고, 26.07에는 두 시점 모두 교체하지 못했습니다.",fontsize=10.6,color=muted)
    fig.savefig(p/"rollup.png",dpi=160)
    plt.close(fig)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("out",type=Path)
    main(ap.parse_args().out)
