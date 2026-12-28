from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,pandas as pd
out=Path('runs/R020')
ink='#142e48'
teal='#087d77'
amber='#b25b23'
mpl.rcParams.update({'font.family':'Malgun Gothic','font.size':11,'axes.unicode_minus':False,
                     'text.color':ink,'xtick.color':ink,'ytick.color':ink,'axes.labelcolor':ink})
fig=plt.figure(figsize=(13,6.5),facecolor='#f5f8fb')
fig.text(.05,.91,'국면별 IV 차이와 거래량의 예측력',fontsize=22,weight='bold')
fig.text(.05,.85,'P001    /    R020       2015.08 – 2026.10       ·       선은 개별 95% 신뢰구간을 표시합니다.',color='#52708a')
a=fig.add_axes([.08,.22,.37,.50])
b=fig.add_axes([.66,.22,.30,.50])
for ax in [a,b]:
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=8)
for x,title in [(.055,'진입 후 IV 변화 차이  ·  순환 - 추세'),(.52,'거래량 위축의 다음 날 IV 계수')]:
    fig.text(x,.76,title,fontsize=14,weight='bold')
q=pd.read_csv(out/'roll_lp.csv').query("sample=='all' and y=='delta'")
a.axhline(0,color=ink,lw=1)
a.grid(axis='y',color='#dce6ed')
a.set_xticks(range(5),[str(x)+'일' for x in q.h])
a.set_ylim(-2.35,2.1)
a.set_ylabel('IV 변화 차이 (%p)')
for j,r in enumerate(q.itertuples()):
    a.errorbar(j,r.est,yerr=r.se*1.96,capsize=5,fmt='o',color=teal if j!=1 else amber,lw=2)
    a.text(j+.10,r.est+(.10 if j<4 else -.22),f'{r.est:+.2f}',fontsize=10)
a.set_xlim(-.45,4.7)
t=pd.read_csv(out/'stress.csv').query("series=='iv30'").set_index('spec')
b.axvline(0,color=ink,lw=1)
b.grid(axis='x',color='#dce6ed')
b.set_yticks([3,2,1,0],['기본 VAR(2)','달력 통제','2026년 제외','달력 통제 및\n2026년 제외'])
for j,spec in enumerate(['original','calendar','raw_no2026','no2026']):
    r=t.loc[spec]
    b.errorbar(r.b1,3-j,xerr=r.se1*1.96,fmt='o',capsize=5,color=teal if j==0 else amber,lw=2)
    b.text(r.b1,3-j+.20,f'{r.b1:+.3f}',ha='center')
b.set_ylim(-.5,3.65)
b.set_xlim(-.35,.47)
b.set_xlabel('위축 지표 1단위당 IV 변화 (%p)')
fig.text(.05,.065,'왼쪽은 실제 매도 계약의 통제 후 차이입니다. 오른쪽은 30일 고정 IV의 1시차 계수로, 두 시차 공동검정과 구분합니다.',fontsize=11,color='#52708a')
fig.savefig(out/'summary.png',dpi=135)
