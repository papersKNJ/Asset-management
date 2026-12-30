"""Figures corresponding to P006 R003 tables. Run from the project directory."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, ScalarFormatter
from .r003 import call

INK, SUB, GRID = '#142e42', '#486177', '#dae3eb'
PAL = {2:'#b95420',5:'#00766d',8:'#505bb0'}
plt.rcParams.update({'font.family':'Malgun Gothic','axes.unicode_minus':False,'font.size':11,
                     'text.color':INK,'axes.labelcolor':SUB,'xtick.color':SUB,'ytick.color':SUB})


def style(ax,title):
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color=GRID,lw=.9)
    ax.tick_params(length=0,pad=7)
    ax.set_title(title,loc='left',fontsize=13,color=INK,fontweight='bold',pad=13)


def figure(title,subtitle):
    fig=plt.figure(figsize=(12.6,6.2),facecolor='white')
    fig.text(.06,.917,title,fontsize=21,weight='bold')
    fig.text(.06,.848,subtitle,color=SUB,fontsize=11.5)
    return fig


def path(out):
    x=pd.read_csv(out/'matched_event.csv')
    n=x.n.unique().item()
    fig=figure('5% 콜의 평균 행사가에 도달하면 순델타가 얼마나 낮아질까?',
               f'도달일 전후 7거래일 동안 세 전략의 노출을 모두 계산할 수 있는 {n}개 월물의 평균  |  교체 없이 보유')
    for j,(metric,label,y,ticks) in enumerate([
            ('avg_E','현물 대비 순델타  (%)',(0,100),np.arange(0,101,20)),
            ('avg_G','표준화 순감마  (지수 +1%당 순델타 변화, %p)',(-13,0),[-12,-10,-8,-6,-4,-2,0])]):
        ax=fig.add_axes([.084+.482*j,.225,.394,.483])
        style(ax,label)
        ax.set(ylim=y,yticks=ticks,xlim=(-3.25,3.25),xticks=range(-3,4),
               xticklabels=['-3','-2','-1','도달일','+1','+2','+3'])
        ax.axvspan(-.22,.22,color='#e4f2ef',zorder=0)
        if not j:
            ax.axhline(50,color='#889aaa',ls='--',lw=1.1)
        for k,g in x.groupby('m'):
            ax.plot(g.event_time,g[metric],color=PAL[k],lw=2.5,marker='o',ms=6.5,
                    mec='white',mew=.9,label=f'{k}% OTM')
        if not j:
            ax.legend(frameon=False,ncol=3,loc='lower left',bbox_to_anchor=(-.035,-.39),handlelength=2)
    fig.text(.565,.074,'0일은 5% 두 콜의 평균 행사가 이상으로 마감한 첫날입니다.',color=SUB,fontsize=10)
    fig.savefig(out/'event.png',dpi=165)
    plt.close(fig)


def entry(out):
    a=pd.read_csv(out/'entry5.csv').query("valid")
    fig=figure('같은 5% OTM에서도 진입 순델타는 달라진다',
               '왼쪽은 두 콜의 진입일 관측 IV로 계산한 노출입니다. 오른쪽은 실제 외가격도를 정확히 5%로 고정한 모형값입니다.')
    ax=fig.add_axes([.075,.22,.405,.485])
    style(ax,'진입 순델타  (%)   ·   133개 월물')
    ax.set_xscale('log')
    ax.xaxis.set_major_locator(FixedLocator([8,10,15,20,30,40,60,90]))
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.minorticks_off()
    ax.set(xlim=(7,100),ylim=(35,102),yticks=[40,50,60,70,80,90,100])
    for ok,color,marker,label in [
          (~a.flag&~a.otm.between(4,6),'#91a4b8','o','그 외'),
          (~a.flag&a.otm.between(4,6),PAL[5],'o','외가격도 4~6%'),
          (a.flag,PAL[2],'D','종가 경고')]:
        b=a[ok]
        ax.scatter(b.iv_pct,100*b.E,c=color,marker=marker,s=46,alpha=.88,linewidths=.7,edgecolors='white',label=label)
    ax.set_xlabel('두 콜의 평균 진입 IV  (%, 로그 눈금)',labelpad=10)
    ax.legend(loc='lower left',frameon=False,fontsize=10)
    v=np.linspace(8,40,350)
    for j,(title,y,ticks) in enumerate([('순델타  (%)',(60,102),[60,80,100]),
                                       ('지수 1% 변동 시 감마 손실  (bp)',(.6,2.8),[1,1.5,2,2.5])]):
        ax=fig.add_axes([.563,.535-j*.315,.392,.17])
        style(ax,title)
        for d,color,ls in [(27,PAL[5],'-'),(34,PAL[8],'--')]:
            _,delta,gamma=call(100.,105.,v/100,d/365,0.,1.)
            ax.plot(v,50*gamma if j else (1-delta)*100,color=color,lw=2.5,ls=ls,label=f'{d}일')
        ax.set(ylim=y,yticks=ticks,xlim=(8,40),xticks=range(10,41,5))
        if not j:
            ax.legend(frameon=False,loc='upper right',ncol=2,fontsize=10)
            ax.tick_params(labelbottom=False)
        else:
            ax.set_xlabel('표준화한 콜의 IV  (%)',labelpad=10)
    fig.text(.06,.035,'진입 종가 경고 3건은 주황색으로 구분했습니다. 표준화 모형은 현물 100, 행사가 105, 선도 100, 금리 0%, 전량 매도를 가정합니다.',fontsize=10,color=SUB)
    fig.savefig(out/'entry.png',dpi=165)
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    out=parser.parse_args().out
    path(out)
    entry(out)
