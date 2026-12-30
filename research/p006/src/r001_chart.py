"""R001 daily volume exhibit, one row per decision shared by E and L."""
from pathlib import Path
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.font_manager import FontProperties
import pandas as pd


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    out=args.out
    x=pd.read_csv(out/"orders.csv")
    font=FontProperties(family="Malgun Gothic")
    plt.rcParams["font.family"]=font.get_name()
    fig=plt.figure(figsize=(11,12.6),facecolor="white")
    ax=fig.add_axes([0,0,1,1])
    ax.set_xlim(0,1100)
    ax.set_ylim(1260,0)
    ax.axis("off")
    navy="#122e42"
    muted="#476173"
    def label(px,py,t,size=10,c=navy,bold=False,align="left"):
        ax.text(px,py,t,fontsize=size,color=c,fontweight="bold" if bold else "normal",
                va="center",ha=align)
    def line(y):
        ax.plot([38,1061],[y,y],color="#cedbe0",linewidth=.9)
    label(38,38,"P006    /    R001      KOSPI 200  월물 콜옵션",10,"#14796e",True)
    label(38,82,"롤업 주문일의 네 종목별 거래량",21,navy,True)
    total=x.base.nunique()
    both=x.groupby("base").all_ok.all().sum()
    label(38,124,f"주문을 예약한 {total}개 월물 중 {both}개에서 두 날짜 모두 네 종목의 정규장 거래 기록을 확인했다.",11)
    palette=["#9b3433","#ffd9a1","#faeccc","#d3e9e6","#94cabc"]
    for i,(color,s) in enumerate(zip(palette,["0계약","1~9","10~99","100~999","1,000 이상"])):
        xpos=38+i*145
        ax.add_patch(Rectangle((xpos,155),18,15,color=color,linewidth=0))
        label(xpos+26,162,s,9)
    label(1061,162,"단위   계약 / 일",9,muted,align="right")
    line(188)
    label(87,242,"최초 신호일",10,navy,True,"center")
    for left,stage,title in [(155,"E","조기  ·  t+1"),(620,"L","지연  ·  t+3")]:
        count=x.loc[x.stage==stage,"all_ok"].sum()
        label(left+224,212,f"{title}     {count} / {total}",12,navy,True,"center")
        label(left+44,243,"주문일",9,muted,align="center")
        for j,name in enumerate(["기존 ①","기존 ②","신규 ①","신규 ②"]):
            label(left+137+j*87,243,name,9,muted,align="center")
    line(262)
    for i,(signal,g) in enumerate(x.groupby("signal")):
        y=283+i*33
        label(87,y,signal,9,navy,False,"center")
        for left,stage in [(155,"E"),(620,"L")]:
            row=g[g.stage==stage].iloc[0]
            warn=row.all_ok and (not row.monotone or row.old1_close-row.old2_close > row.old2_k-row.old1_k+1e-9)
            label(left+44,y,row.date[5:]+("*" if warn else ""),9,
                  "#9b3433" if warn else muted,warn,"center")
            for j,leg in enumerate(["old1","old2","new1","new2"]):
                v=int(row[leg+"_volume"])
                color=palette[sum(v>=u for u in [1,10,100,1000])]
                px=left+137+j*87
                ax.add_patch(Rectangle((px-42,y-15),84,30,facecolor=color,linewidth=0))
                label(px,y,f"{v:,}",8.5,"white" if v==0 else navy,v<10,"center")
        if i and signal[:4]!=prev:
            line(y-16.5)
        prev=signal[:4]
    line(1100)
    label(38,1129,"①은 각 묶음의 낮은 행사가, ②는 높은 행사가다. 기존 2종목은 환매하고 신규 2종목은 매도하는 조건이다.",9.5)
    label(38,1158,"* 네 종목에 거래가 있어도 2021-01-06은 기존 콜 종가 차가 행사가 간격을 넘고, 2026-01-07은 종가 순서가 역전됐다.",9.5)
    label(38,1187,"거래량은 정규장 전체의 누계다. 같은 시각의 매수·매도 호가, 잔량, 실제 체결 여부는 확인할 수 없다.",9.5)
    label(38,1225,"자료    P006/R001  orders.csv     |     2015-08-13 ~ 2026-10-08 완결 월물     |     기준일에 고정한 5% → 8% 행사가",8.5,muted)
    fig.savefig(out/"roll_volume.png",dpi=160)
    plt.close(fig)


if __name__=="__main__":
    main()
