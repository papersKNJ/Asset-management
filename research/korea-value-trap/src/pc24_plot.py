"""Korean figure for standalone, joint and expanding PC tests."""
from pc24 import pd,np,dest,pcs
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def read(k):return pd.read_csv(dest/(k+'.csv'))
navy='#17334D';teal='#008176';red='#AC432D';gray='#50677A'
plt.rcParams.update({'font.family':'Malgun Gothic','axes.unicode_minus':False,'font.size':10,'text.color':navy,'xtick.color':gray,'ytick.color':navy})
fig=plt.figure(figsize=(13.3,8),facecolor='white')
def label(x,y,s,sz=10,c=gray,b=False):
    fig.text(x,y,s,fontsize=sz,color=c,fontweight='bold' if b else 'normal',va='center')
def clean(ax):
    ax.spines[:].set_visible(False);ax.grid(axis='x',color='#e0e6ec',lw=.7)
    ax.axvline(0,color='#8a9bac',lw=1);ax.tick_params(length=0,pad=7)
label(.045,.954,'P002     /     R024                2017.05 – 2026.11',10,teal,True)
label(.045,.892,'거시 주성분은 Deep과 Shallow의 수익률 차이를 예측했나',21,navy,True)
label(.045,.804,'각각 넣은 회귀와 함께 넣은 회귀',14,navy,True)
label(.045,.755,'점수 1단위당 월간 Deep - Shallow 변화와 95% 구간 (%p)  ·  109개월',9)
label(.54,.804,'실제 순서로 다시 추정한 배분 성과',14,navy,True)
label(.54,.755,'50/50 대비 연환산 순차이와 95% 구간 (%p)  ·  68개월',9)
s=read('key_slopes').query("target=='DS'")
ax=fig.add_axes([.143,.437,.315,.274])
clean(ax)
for j,pc in enumerate(pcs):
    for i,k in enumerate([pc.lower(),'pc123']):
        r=s[(s.model==k)&(s.term==pc)].iloc[0]
        color=teal if i==0 else navy
        y=j+(i-.5)*.30
        ax.plot([r.lo*100,r.hi*100],[y,y],lw=2,color=color,alpha=.65)
        ax.plot(r.beta*100,y,'o' if i==0 else 's',color=color,ms=6)
        ax.text(3.02,y,f'{r.beta*100:+.2f}',ha='right',va='center',fontsize=9,color=color,fontweight='bold')
ax.set_yticks([0,1,2],['PC1   실물경기','PC2   신용·물가','PC3   금리차·통화'])
ax.set_ylim(2.52,-.52);ax.set_xlim(-2.2,3.1);ax.set_xticks([-2,-1,0,1,2])
label(.147,.358,'●  단독 회귀',10,teal,True);label(.246,.358,'■  동시 회귀',10,navy,True)
ax=fig.add_axes([.642,.437,.305,.274])
clean(ax)
c=read('comparisons').query("universe=='base' and ref=='fixed' and lag==12 and bp==10 and sample=='all'").set_index('model')
for j,k in enumerate(['pc1','pc2','pc3','pc123']):
    r=c.loc[k];y=j;color=teal if j<3 else navy
    ax.plot([r.lo*100,r.hi*100],[y,y],lw=2.7,color=color,alpha=.65)
    ax.plot(r.annual*100,y,'o' if j<3 else 's',color=color,ms=6)
    ax.text(.84,y,f'{r.annual*100:+.2f}',ha='right',va='center',fontsize=9,color=color,fontweight='bold')
ax.set_yticks(range(4),['PC1 단독','PC2 단독','PC3 단독','PC1~3 동시'])
ax.set_ylim(3.5,-.5);ax.set_xlim(-1.2,.87);ax.set_xticks([-1,-.5,0,.5])
label(.54,.358,'세 주성분 동시 회귀의 순차 예측 R²는 과거 평균 대비 -13.36%',10,navy,True)
label(.045,.282,'동시 회귀가 정한 Deep 목표 비중 (%)',13,navy,True)
label(.584,.282,'2026년 4~6월에는 Deep을 늘린 세 달 모두 Shallow가 우세했다.',9,red,True)
g=read('ledger_base').dropna(subset=['pc123_deep']).reset_index(drop=True)
ax=fig.add_axes([.081,.119,.855,.12]);t=np.arange(len(g))
ax.spines[:].set_visible(False);ax.tick_params(length=0,pad=6)
ax.axhline(50,color=gray,lw=.9,ls='--')
idx=g.index[g.month.between('2026-04','2026-06')]
ax.axvspan(idx.min()-.5,idx.max()+.5,color='#fee6d8')
ax.plot(t,100*g.pc123_deep,color=navy,lw=1.8)
ax.scatter(idx,g.pc123_deep[idx]*100,color=red,s=17,zorder=5)
ax.set_ylim(22,78);ax.set_yticks([25,50,75]);ax.set_xlim(0,len(t)-1)
m=g.month[g.month.str.endswith('01')]
ax.set_xticks([0,*m.index,len(t)-1],['2020.07',*m.str[:4],'2026.11'])
label(.045,.033,'ECOS 15개 변수  ·  월별 과거 자료로 재추정  ·  목표 비중 77개월, 총수익 확인 73개월, 순성과 비교 68개월  ·  매수·매도 각각 10bp  ·  Newey–West 12시차',9)
fig.savefig(dest/'pc24.png',dpi=110)
