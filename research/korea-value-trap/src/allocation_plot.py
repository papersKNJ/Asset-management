"""Read the frozen R022 tables and plot the allocation and timing evidence."""
from allocation import dest,np,pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
plt.rcParams.update({'font.family':'Malgun Gothic','axes.unicode_minus':False,'font.size':10,'text.color':'#172c40','axes.labelcolor':'#172c40','xtick.color':'#44586b','ytick.color':'#44586b'})
def read(k):return pd.read_csv(dest/(k+'.csv'))
g=read('monthly');q=read('quartiles').query("sample=='all'")
s=read('alternatives').query("policy=='smooth' and reference=='smoothM'")
ink='#173856';teal='#007f78';rust='#b44524'
fig=plt.figure(figsize=(12.6,8.3),facecolor='white')
gs=fig.add_gridspec(2,2,left=.075,right=.955,bottom=.145,top=.826,hspace=.64,wspace=.37,height_ratios=[.9,1.12])
ax=fig.add_subplot(gs[0,:]);l=fig.add_subplot(gs[1,0]);r=fig.add_subplot(gs[1,1])
fig.text(.072,.942,'P002     /     R022                                  2017.05 – 2026.11',fontsize=10,color=teal,weight='bold')
fig.text(.072,.89,'PCA 신호가 가장 높을 때 Deep을 줄이는 전략은 왜 부진했나',weight='bold',fontsize=19)
def clean(a,axis):
    for side in a.spines.values():side.set_visible(False)
    a.grid(axis=axis,color='#e3e9ec',lw=.85);a.set_axisbelow(True);a.tick_params(length=0,pad=6)
clean(ax,'y');clean(l,'y');clean(r,'x')
ix=np.arange(len(g))
ax.axvspan(35.5,46.5,color='#f8e4d9',lw=0)
ax.plot(ix,100*g.smooth_D,color=teal,lw=1.7,label='연속 배분')
ax.step(ix,100*g.P1_D,where='mid',color=ink,lw=2.6,label='75분위 초과 시 축소')
ax.text(41,53,'2020.05 – 2021.03',ha='center',color=rust,fontsize=9)
ax.text(-1,53,'Deep 목표 비중 (%)',weight='bold',ha='left')
ax.set_xlim(-1,len(g));ax.set_ylim(22,57);ax.set_yticks([25,30,35,40,45,50])
ticks=np.arange(0,len(g),12);ax.set_xticks(ticks,g.month.iloc[ticks].str[:4])
ax.legend(ncol=2,loc='upper right',frameon=False,bbox_to_anchor=(1,1.08))
l.set_title('PC1 백분위별 Deep - Shallow',loc='left',fontsize=13,fontweight='bold',pad=25)
l.text(0,1.05,'비용 비교 가능 월의 평균 총수익률 차이 (%p)',transform=l.transAxes,fontsize=9)
l.axhline(0,color='#657787',lw=1)
for j,t in enumerate(q.itertuples()):
    h=100*t.DS
    l.bar(j,h,width=.57,color=teal if h>0 else rust)
    l.text(j,h+(.11 if h>0 else -.13),f'{h:+.2f}',ha='center',va='bottom' if h>0 else 'top',weight='bold')
l.set_xticks(range(4),[f'{j*25}–{(j+1)*25}\n{n}개월' for j,n in enumerate(q.n)])
l.set_ylim(-2.6,2.4);l.set_yticks(range(-2,3))
r.set_title('연속 배분의 시점 선택 효과',loc='left',fontsize=13,fontweight='bold',pad=25)
r.text(0,1.05,'평균 비중 일치 전략 대비 연환산 순격차와 95% 구간 (%p)',transform=r.transAxes,fontsize=9)
labels=['전체','2026년 제외','전기·전자 제외','업종 동일 가중']
r.axvline(0,color='#657787',lw=1)
for j,(m,p) in enumerate([('original','all'),('original','before2026'),('exclude_electronics','all'),('equal_sector','all')]):
    v=s[(s.method==m)&(s['sample']==p)].iloc[0]
    r.plot([100*v.lo,100*v.hi],[j,j],lw=3,color='#85beb9',solid_capstyle='round')
    r.scatter(100*v.annual,j,color=ink,s=34,zorder=3)
    r.text(100*v.annual,j-.18,f'{v.annual*100:+.2f}',ha='center',fontweight='bold',fontsize=10)
r.set_yticks(range(4),labels);r.set_xlim(-.75,2.5);r.set_ylim(3.55,-.55)
fig.text(.072,.052,'목표 비중 115개월  ·  순성과 103개월  ·  매수·매도 각각 10bp 가정  ·  달력 기준 Newey–West 12시차  ·  연속 배분과 업종 변경은 탐색 검정',fontsize=9,color='#485e6e')
fig.savefig(dest/'allocation.png',dpi=125)
