"""Plot R027 risk attribution and Fama-MacBeth comparisons."""
from pc27 import dest,pd,np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def read(k):return pd.read_csv(dest/(k+'.csv'))
ink='#142e47';green='#00736c';rust='#af472e';gray='#52677d';rule='#dbe4ec'
plt.rcParams.update({'font.family':'Malgun Gothic','font.size':10,'text.color':ink,'xtick.color':gray,'ytick.color':ink,'axes.unicode_minus':False})
fig=plt.figure(figsize=(14,8.6),facecolor='white')
def tx(x,y,s,sz=10,c=gray,b=False):
    fig.text(x,y,s,fontsize=sz,color=c,fontweight='bold' if b else 'normal',va='center')
def forest(rect,labels,data,limits,ticks,colors):
    ax=fig.add_axes(rect)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=7)
    ax.set_axisbelow(True)
    ax.grid(axis='x',color=rule,lw=.7)
    ax.axvline(0,color=gray,lw=1)
    ax.set(xlim=limits,ylim=(len(labels)-.5,-.5),xticks=ticks)
    ax.set_yticks(range(len(labels)),labels)
    for j,((b,l,h),col) in enumerate(zip(data,colors)):
        ax.hlines(j,l,h,color=col,lw=2)
        ax.scatter(b,j,s=49,color=col,zorder=4)
        ax.text(1.02,j,f'{b:+.2f}',transform=ax.get_yaxis_transform(),va='center',fontweight='bold',color=col)
def triple(d,m=100):
    return d[['coef','lo','hi']].values[0]*m
tx(.045,.946,'P002    /    R027                 KOSPI    ·    2017.05 – 2026.11',10,green,True)
tx(.045,.885,'위험요인을 통제한 뒤에도 Deep의 반등 신호가 남았나',21,ink,True)
tx(.045,.804,'동적 배분의 비용 후 초과성과',14,ink,True)
tx(.045,.76,'고정 50/50 대비 연 %p  ·  51개월  ·  가로선은 95% 구간')
d=read('alpha').query("universe=='base' and sample=='all' and target=='level_add_term'")
forest([.155,.505,.268,.211],['조정 전','CAPM','FF3','FF5','FF5 + 모멘텀'],[triple(d[d.model==k],1200) for k in ['mean','CAPM','FF3','FF5','FF5M']],(-1.6,4),[-1,0,1,2,3,4],[ink]*4+[green])
tx(.54,.804,'6개월 상대성과의 설명변수',14,ink,True)
tx(.54,.76,'D - S 변화폭  ·  %p  ·  비대칭 주성분과 두 변수를 함께 통제')
d=read('macro').query("lag==12 and h==6 and target=='compound' and sample=='all' and universe=='base'")
forest([.68,.505,.233,.211],['금리차 중간 구간','6요인 추가 후','평가 격차 확대','6요인 추가 후'],[triple(d[(d.term==j)&(d.model==k)]) for j in ['term_mid','G'] for k in ['macro','plus6']],(-5,24),[0,5,10,15,20],[gray,ink,gray,green])
tx(.046,.389,'기업별 6개월 수익 회귀',14,ink,True)
tx(.046,.343,'업종·규모·레버리지·모멘텀 통제 후 D - S  ·  %p  ·  97개월')
d=read('fmb').query("model=='held' and target=='tr6' and lag==12")
forest([.155,.139,.268,.159],['수익성 상위','수익성 하위','하위 - 상위'],[triple(d[d.variable==k]) for k in ['strong_DS','weak_DS','dw']],(-10,9),[-8,-4,0,4,8],[ink,rust,gray])
tx(.54,.389,'할인 폭이 더 커졌을 때',14,ink,True)
tx(.54,.343,'B/M 배율 10.5% 증가당 수익성 하위의 6개월 D - S 변화  ·  %p')
d=read('gap_checks').query("term=='G' and controls=='macro' and variable=='weak_DS' and gap==model or term=='G' and controls=='macro' and variable=='weak_DS' and model=='held'")
forest([.68,.139,.233,.159],['기본','2025년까지','전기·전자 제외'],[triple(d[(d.model==j)&(d['sample']==k)]) for j,k in [('held','all'),('held','before2026'),('ex_electronics','all')]],(-1,11),[0,2,4,6,8,10],[green,ink,ink])
tx(.045,.047,'구간은 HAC 12시차 기준이며 다중검정 보정 전이다. 오른쪽 아래는 사후 탐색으로, 전기·전자 제외 시 격차도 다시 계산했다.',10)
fig.savefig(dest/'pc27.png',dpi=135)
