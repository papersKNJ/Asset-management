"""R013 exhibits from the exported decisions. Thresholds are descriptive, not selected parameters."""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from .r002 import save

NAMES=dict(original="원식",mix25="기준 25%",mix50="기준 50%",mix75="기준 75%",anchor="기준 100%",
           outside="범위 밖 대체",rv_only="RV 이탈만 대체",combined="범위 안 50%·밖 100%",r010="확률도 R010")
TIMES={"E":"조기","L":"지연"}
MODEL={"linear":"선형","positive":"양수"}
INK="#18354B"
TEAL="#007667"
CLAY="#B44A26"
GRAY="#566F82"
GRID="#DCE5EB"


def export(out):
    s=pd.read_csv(out/"comparison.csv").query("scenario=='base'").copy()
    k=pd.DataFrame({"시점":s.stage.map(TIMES),"RV 기간(일)":s.horizon,"출발식":s.source.map(MODEL),
                    "규칙":s.rule.map(NAMES),"월물 수":s.calendar,"평가 신호":s.eligible,"범위 밖":s.outside,
                    "손실 평가 수":s.scored,"MAE(bp)":s.mae,"MAE 감소(bp)":s.mae_gain,"RMSE(bp)":s.rmse,
                    "전체 체결 pL 오차(bp)":s.tail_mae,"롤업 주문":s.orders,"롤업 체결":s.fills,"롤업 우위(건)":s.wins,
                    "환매 대비 월평균(bp)":s.mean_bp,"원식 대비 월평균(bp)":s.mean_vs_start,
                    "상승 참여율(%)":s.up,"하락 참여율(%)":s.down,"ES95 손실(%)":s.es95,"롤업 체결 만기":s.dates})
    save(k.round(6),out,"summary_ko")
    p=pd.read_csv(out/"predictions.csv").query("scenario=='base'")
    orig=p[p.rule=="original"].reset_index(drop=True)
    assert p[p.rule=="anchor"].ev.max()<0
    th=orig.loc[orig.call].copy()
    assert (th.out_rv==1).all() and th.lambda_cross.between(0,1).all()
    np.testing.assert_allclose((1-th.lambda_cross)*th.start+th.lambda_cross*th.l0,th.threshold,atol=1e-8)
    switches=pd.DataFrame({"시점":th.stage.map(TIMES),"RV 기간(일)":th.horizon,"출발식":th.source.map(MODEL),
                "만기":th.expiry,"원식 손실(bp)":th.start,"기준 손실(bp)":th.l0,"손익분기 손실(bp)":th.threshold,
                "환매 전환 기준값 비중(%)":100*th.lambda_cross,"이탈 변수 수":th.out_n,
                "실제 롤업-환매(bp)":th.y,"134개 월평균 기여(bp)":th.gain_bp/134})
    save(switches.round(6),out,"switches")
    return s,th


def chart(out):
    s,th=export(out)
    plt.rcParams.update({"font.family":"Malgun Gothic","axes.unicode_minus":False,"font.size":11,
                         "text.color":INK,"xtick.color":GRAY,"ytick.color":INK})
    fig=plt.figure(figsize=(14.9,8.0),facecolor="white")
    fig.text(.048,.94,"P006    /    R013        KOSPI 200    ·    134개 월물    ·    2015.08 – 2026.10",color=TEAL,weight="bold")
    fig.text(.047,.852,"손실 오차는 줄었지만, 이익을 낸 롤업까지 사라졌다",fontsize=23,weight="bold")
    fig.text(.049,.795,"기준값은 R010의 신호일 조건부 손실이다. 선형 모형에서 기준값을 50% 섞거나 범위 밖을 대체하면 네 기간 모두 롤업은 0건이었다.",
             fontsize=12,color=GRAY)
    fig.text(.048,.686,"10일 모형  |  초과 손실 평균절대오차",fontsize=15,weight="bold")
    fig.text(.049,.639,"조기 4건과 지연 5건을 각각 평가했다. 단위는 bp다.",color=GRAY)
    a=fig.add_axes([.143,.226,.302,.338])
    methods=["original","mix50","outside","anchor"]
    vals=s[(s.source=="linear")&(s.horizon==10)].set_index(["rule","stage"]).mae
    for j,(st,color) in enumerate([("E",TEAL),("L",INK)]):
        xx=[vals.loc[(m,st)] for m in methods]
        yy=np.arange(4)+(j-.5)*.30
        a.barh(yy,xx,height=.24,color=color,zorder=3,label=TIMES[st])
        for x,y in zip(xx,yy):
            a.text(x+2.4,y,f"{x:.2f}",va="center",fontsize=10,color=color,weight="bold")
    a.set(yticks=range(4),yticklabels=["기존식","50% 축소","범위 밖 대체","기준값 100%"],xlim=(0,143),
          xticks=[0,30,60,90,120],ylim=(3.5,-.55))
    a.legend(loc="lower left",bbox_to_anchor=(-.02,1.005),frameon=False,ncol=2,handlelength=1.25,borderpad=0)
    fig.add_artist(plt.Line2D([.475,.475],[.19,.712],color=GRID,linewidth=1.1))
    fig.text(.509,.686,"15일 지연 모형  |  롤업을 포기하는 지점",fontsize=15,weight="bold")
    fig.text(.51,.639,"기준값 비중이 각 점에 도달하면 부분 환매로 바뀐다.",color=GRAY)
    b=fig.add_axes([.589,.226,.262,.338])
    q=th.query("source=='linear' and horizon==15 and stage=='L'").sort_values("lambda_cross")
    assert len(q)==5
    b.axvline(25,color="#8B9EAB",linestyle="--",zorder=1)
    b.text(25,-.85,"25%",color=GRAY,ha="center",va="center",fontsize=10)
    for y,row in enumerate(q.itertuples()):
        x=row.lambda_cross*100
        color=TEAL if row.y>0 else CLAY
        b.hlines(y,0,x,lw=5,color=color,zorder=2)
        b.scatter([x],[y],s=62,zorder=3,color=color,edgecolors="white")
        b.text(x+1.35,y,f"{x:.2f}%",color=color,va="center",weight="bold",fontsize=10,bbox=dict(fc="white",ec="none",pad=0.7))
        b.text(1.25,y,f"{row.y:+.2f}",color=color,va="center",ha="right",weight="bold",
               transform=b.get_yaxis_transform())
    b.text(1.25,-.85,"롤업 - 환매(bp)",color=GRAY,ha="right",va="center",transform=b.get_yaxis_transform(),fontsize=10)
    b.set(yticks=range(5),yticklabels=[d[:7].replace("-",".") for d in q.expiry],
          xticks=np.arange(0,51,10),xticklabels=[f"{i}%" for i in range(0,51,10)],xlim=(0,50),ylim=(4.5,-.55))
    for ax in [a,b]:
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=7)
        ax.grid(axis="x",color=GRID,lw=.8,zorder=0)
        ax.set_axisbelow(True)
    fig.add_artist(plt.Line2D([.048,.947],[.15,.15],color=GRID))
    fig.text(.049,.092,"15일 지연에서 25%만 섞으면 2026년 5월물 한 건만 남는다. 39.22% 부근에서 마지막 롤업도 사라진다.",
             fontsize=12,weight="bold",color=INK)
    fig.text(.049,.042,"같은 비용·미체결 조건을 적용한 표본 내 비교다. 오른쪽은 기존 롤업 5건의 선택 경계다.   |   R013  ·  comparison.csv  /  switches.csv",fontsize=10,color=GRAY)
    fig.savefig(out/"shrinkage.png",dpi=156)
    plt.close(fig)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("out",type=Path)
    chart(ap.parse_args().out)
