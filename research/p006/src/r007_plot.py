"""Display the 16 actual sequential decisions and the joint uncertainty of the secondary splits."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

INK="#112D45"
MUTED="#506580"
GOLD="#9B480B"
TEAL="#006D70"
PALE="#EAF2F7"


def main(out):
    plt.rcParams.update({"font.family":"Malgun Gothic","axes.unicode_minus":False,
                         "font.size":11,"text.color":INK,"axes.labelcolor":MUTED})
    z=pd.read_csv(out/"decisions.csv").query("forecast")
    e,l=[z[z.stage==s].set_index("expiry") for s in ["E","L"]]
    assert e.index.equals(l.index)
    fig=plt.figure(figsize=(13.8,9.8))
    ax=fig.add_axes([0,0,1,1])
    ax.set(xlim=(0,1),ylim=(0,1))
    ax.axis("off")
    def txt(x,y,s,size=11,color=INK,bold=False,ha="left"):
        ax.text(x,y,s,fontsize=size,color=color,weight="bold" if bold else "normal",ha=ha,va="center")
    txt(.046,.961,"P006    /    R007      순차 예측  16개 월물     ·     초기 8건 학습 후",11,MUTED)
    txt(.044,.904,"네 변수를 함께 쓴 모형은 2026년 1월물에서만 롤업을 골랐다",21,INK,True)
    txt(.045,.853,"막대는 롤업에서 부분 환매를 뺀 만기 손익이다. 오른쪽은 롤업, 왼쪽은 부분 환매가 유리했던 월물이다.",12,MUTED)
    for x,s in [(.048,"만기"),(.148,"모형 선택"),(.287,"기존 순감마"),(.52,"조기  t+1    (bp)"),(.819,"지연  t+3    (bp)")]:
        txt(x,.79,s,12,INK,True,"center" if x>.2 else "left")
    ax.plot([.045,.96],[.764,.764],color="#AFBFCA",lw=1.2)
    ax.plot([.045,.96],[.155,.155],color="#AFBFCA",lw=1.2)
    for xx in [.354,.658]:
        ax.plot([xx,xx],[.155,.764],color="#D1DFE7",lw=.9)
    for zero in [.554,.86]:
        ax.plot([zero,zero],[.155,.764],color="#91A7B9",lw=1.2)
    for i,date in enumerate(e.index):
        y=.742-i*.0377
        a=e.loc[date]
        assert l.loc[date].action==a.action
        roll=a.action=="roll"
        if roll:
            ax.add_patch(Rectangle((.045,y-.0187),.915,.0374,facecolor="#FFF0D9",edgecolor="none",zorder=-2))
        elif i%2==1:
            ax.add_patch(Rectangle((.045,y-.0187),.915,.0374,facecolor="#F4F8FB",edgecolor="none",zorder=-2))
        txt(.048,y,date[:7].replace("-","."),11,INK,roll)
        txt(.15,y,"롤업" if roll else "부분 환매",11,GOLD if roll else MUTED,roll)
        if a.gamma<=a.med_gamma:
            ax.scatter(.248,y,c="#6650A1",s=34,zorder=5)
        txt(.32,y,f"{a.gamma:.2f}",11,INK,False,"right")
        for zero,row in [(.554,a),(.86,l.loc[date])]:
            if not row.test:
                txt(zero-.01,y,"미체결",10,MUTED,False,"right")
                continue
            v=row.y
            c=GOLD if v>0 else TEAL
            stop=zero+v*.00038
            ax.add_patch(Rectangle((min(zero,stop),y-.0085),abs(stop-zero),.017,
                                   facecolor=c,edgecolor="none",zorder=3))
            txt(stop+(.007 if v>0 else -.007),y,f"{v:+.1f}",10.5,c,roll,"left" if v>0 else "right")
    ax.scatter(.052,.114,s=34,c="#6650A1")
    txt(.064,.114,"기존 순감마가 그때까지의 중앙값 이하였던 6개 월물이다. 이 표시는 사후 분석용이며 모형의 선택 기준과 구분한다.",10.7,MUTED)
    txt(.045,.076,"신호일의 IV·잔존일·순델타·순감마로 비용 후 차이를 예측했다. 월초 자본 기준 1bp는 0.01%p다. 편도 거래비용은 명목의 1bp다.",10.7,MUTED)
    txt(.045,.039,"2026년 1월물의 지연 주문 종가에는 행사가별 가격 역전이 있다. 5월물의 조기 주문은 거래 기록이 부족해 기존 콜을 유지했다.",10.7,MUTED)
    fig.savefig(out/"choices.png",dpi=165,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("out",type=Path)
    main(ap.parse_args().out)
