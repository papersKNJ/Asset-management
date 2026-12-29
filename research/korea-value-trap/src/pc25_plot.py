"""R025 comparison and sensitivity, rendered from the saved results."""
from pc25 import dest,np,pd,readfile,primary,H
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
dark='#172f48';teal='#007b72';gray='#50677c';rust='#af472e'
plt.rcParams.update({'font.family':'Malgun Gothic','axes.unicode_minus':False,'font.size':10,'text.color':dark,'xtick.color':gray,'ytick.color':dark})
fig=plt.figure(figsize=(13.6,8.1),facecolor='white')
def text(x,y,s,size=10,c=gray,b=False):
    fig.text(x,y,s,fontsize=size,color=c,fontweight='bold' if b else 'normal',va='center')
text(.043,.955,'P002    /    R025                          2017.05 – 2026.11',10,teal,True)
text(.043,.894,'6개월 상대수익의 비대칭은 비중 조절에 도움이 됐나',21,dark,True)
text(.043,.815,'추가 항의 공동검정',14,dark,True)
text(.043,.77,'중첩을 반영한 모의 p값  ·  다중검정 보정 전',10)
p=readfile('primary').pivot(index='model',columns='h',values='p_wild').loc[primary]
ax=fig.add_axes([.168,.444,.292,.232])
ax.set(xlim=(0,4),ylim=(5,0))
ax.set_xticks(np.arange(4)+.5,[f'{h}개월' for h in H]);ax.xaxis.tick_top()
ax.set_yticks(np.arange(5)+.5,['두 축 교호작용','제곱항','수준 비대칭','변화 방향 비대칭','세 축 교호작용'])
ax.spines[:].set_visible(False);ax.tick_params(length=0,pad=8)
ax.get_yticklabels()[2].set_fontweight('bold')
for i,k in enumerate(primary):
    for j,h in enumerate(H):
        val=p.loc[k,h]
        col=teal if val<.01 else '#b5e3d9' if val<.05 else '#e1f1ee' if val<.10 else '#eff3f7'
        ax.add_patch(Rectangle((j,i),1,1,fc=col,ec='white',lw=2.5))
        ax.text(j+.5,i+.5,f'{val:.4f}',ha='center',va='center',color='white' if val<.01 else dark,fontweight='bold' if val<.01 else 'normal')
text(.043,.4,'6개월 수준 비대칭의 Holm 보정 p값은 0.092입니다.',10,teal,True)
text(.53,.815,'6개월 비대칭 모형의 순성과',14,dark,True)
text(.53,.77,'고정 50/50 대비 연환산 차이와 95% 구간 (%p)',10)
ax=fig.add_axes([.683,.444,.26,.242])
c=readfile('policies').query("h==6 and train==36 and kind=='cohorts' and bp==10 and ref=='fixed' and model=='level' and sample=='all'").set_index('universe')
omit=readfile('exclusions').query("h==6 and omit=='feb26'").iloc[0]
ax.axvline(0,c='#8494a1',lw=1)
for i,k in enumerate(['base','feb26','lag1','ex_electronics','equal_sector']):
    row=omit if k=='feb26' else c.loc[k]
    col=teal if i==0 else rust if i==1 else gray
    ax.plot([row.lo*100,row.hi*100],[i,i],color=col,alpha=.61,lw=3)
    ax.plot(row.annual*100,i,'o',ms=7,c=col)
    ax.text(4.38,i,f'{row.annual*100:+.2f}',ha='right',va='center',color=col,fontweight='bold')
ax.spines[:].set_visible(False);ax.set_xlim(-3.65,4.46);ax.set_ylim(4.55,-.55)
ax.set_yticks(range(5),['전체 51개월','2026년 2월 제외','신호 한 달 추가 지연','전기·전자 제외','업종 동일 가중'])
ax.set_xticks([-3,-2,-1,0,1,2,3]);ax.tick_params(length=0,pad=6,labelsize=9)
ax.grid(axis='x',color='#e1e7eb',lw=.7)
text(.043,.322,'6개월 예측을 반영한 월별 Deep 목표 비중 (%)',13,dark,True)
text(.57,.322,'2026년 2월에는 Deep 63.0%로 50/50 대비 월 +3.92%p를 기록했습니다.',9,rust,True)
v=readfile('ledger').query("h==6 and train==36 and kind=='cohorts' and model=='level'").reset_index(drop=True)
ax=fig.add_axes([.082,.135,.852,.143])
ax.axhline(50,lw=.9,c=gray,ls='--')
y=v.deep*100
ax.fill_between(v.index,y,50,color='#ddefec')
ax.plot(v.index,y,color=teal,lw=2)
j=v.index[v.month.eq('2026-02')][0]
ax.scatter(j,y[j],s=53,c=rust,zorder=5)
ax.set_xlim(0,len(v)-1);ax.set_ylim(23,68);ax.set_yticks([25,35,50,65])
m=v.month[v.month.str.endswith('01')]
ax.set_xticks([0,*m.index,len(v)-1],['2022.03',*m.str[:4],'2026.11'])
ax.tick_params(length=0,pad=6,labelsize=9);ax.spines[:].set_visible(False)
text(.043,.049,'ECOS 15개 지표  ·  최소 36개 성숙 수익으로 매월 재추정  ·  6개월 예측 평가 38개, 비중첩 최대 8개  ·  매수와 매도 각각 10bp  ·  구간은 Newey–West 12시차',9)
fig.savefig(dest/'pc25.png',dpi=110)
