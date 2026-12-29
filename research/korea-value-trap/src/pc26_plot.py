"""Plot saved R026 estimates. No fitting or selection of cutoffs."""
from pc26 import dest,pd,np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def read(k):return pd.read_csv(dest/(k+'.csv'))
navy='#173149';teal='#00786f';gray='#52687d';rust='#b44e31';light='#dce6ef'
plt.rcParams.update({'font.family':'Malgun Gothic','axes.unicode_minus':False,'font.size':10,'text.color':navy,'xtick.color':gray,'ytick.color':navy})
fig=plt.figure(figsize=(13.8,8.5),facecolor='white')
def text(x,y,s,size=10,c=gray,b=False):
    fig.text(x,y,s,fontsize=size,color=c,fontweight='bold' if b else 'normal',va='center')
def panel(rect,d='y'):
    ax=fig.add_axes(rect)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=7)
    ax.set_axisbelow(True)
    ax.grid(axis=d,color=light,lw=.7)
    return ax
text(.048,.949,'P002    /    R026                   2017.05 – 2026.11',10,teal,True)
text(.048,.889,'장단기 금리차가 중간일 때 Deep의 6개월 상대수익이 높았다',21,navy,True)
text(.048,.803,'금리차 구간별 Deep - Shallow',14,navy,True)
text(.048,.76,'6개월 복리 총수익 차이 평균  ·  %p  ·  과거 분포의 3분위 기준')
ax=panel([.081,.485,.36,.225])
ax.set(ylim=(-13,16),yticks=[-10,-5,0,5,10,15])
ax.axhline(0,color=gray,lw=.85)
b=read('bands').query("h==6 and boundaries=='side'")
for x,k,col in [(-.18,'term',teal),(.18,'credit','#7892ac')]:
    v=100*b.loc[b.variable==k,'mean'].values
    for j,n in enumerate(v):
        ax.bar(j+x,n,.32,color=col)
        ax.text(j+x,n+np.sign(n)*1.55,f'{n:+.2f}',ha='center',va='center',color=col,fontweight='bold')
ax.set_xticks([0,1,2],['하단','중간','상단'])
text(.089,.414,'■  국고채 10년 - 1년',10,teal,True)
text(.259,.414,'■  AA- 회사채 - 국고채 3년',10,'#67819b',True)
text(.048,.337,'실물경기 둔화 신호의 시차',14,navy,True)
text(.048,.292,'PC1 한 단위당 해당 월 상대수익 변화  ·  %p  ·  95% 구간')
v=read('local').query("sample=='available' and term=='PC1'")
ax=panel([.081,.108,.36,.14])
ax.axhline(0,color=gray,lw=.8)
ax.vlines(v.step,v.lo*100,v.hi*100,color='#8da4b6',lw=1.7)
ax.scatter(v.step,v.beta*100,color=[rust if j==6 else navy for j in v.step],s=34,zorder=4)
ax.set_xticks(range(1,13));ax.set_yticks([-1,0,1,2])
text(.082,.043,'보유 시작 후 월 순서  ·  6번째 달의 계수는 +0.87%p')
text(.523,.803,'50/50 대비 동적 배분의 비용 후 성과',14,navy,True)
text(.523,.76,'6개월 예측 사용  ·  연 %p  ·  가로선은 95% 구간')
p=read('policies').query("train==36 and h==6 and bp==10 and ref=='fixed'")
names=['비대칭','비대칭 + 격차','비대칭 + 격차 + 격차 × PC','비대칭 + 격차 + 금리차 구간*','* 2026년 2월 제외','* 전기·전자 제외','* 업종 동일 가중']
rows=[('level','base','all'),('level_add','base','all'),('level_interaction','base','all')]+[('level_add_term',k,s) for k,s in [('base','all'),('base','no_feb26'),('ex_electronics','all'),('equal_sector','all')]]
ax=panel([.674,.303,.251,.405],'x')
ax.axvline(0,color=gray,lw=1)
ax.axhline(3.5,color=light,lw=1)
ax.set(xlim=(-3.0,4.1),ylim=(6.5,-.5),xticks=[-2,-1,0,1,2,3,4])
ax.set_yticks(range(7),names)
for i,(k,u,s) in enumerate(rows):
    r=p.query("model==@k and universe==@u and sample==@s").iloc[0]
    col=teal if i==3 else rust if i in [4,5] else navy
    ax.hlines(i,r.lo*100,r.hi*100,color=col,lw=2)
    ax.scatter(r.annual*100,i,s=56,color=col,zorder=4)
    ax.text(4.28,i,f'{r.annual*100:+.2f}',color=col,va='center',fontweight='bold')
text(.523,.213,'* 비대칭과 격차에 장단기 금리차 구간을 더한 사후 분석',10,teal,True)
text(.523,.165,'2022.03 – 2026.11 중 51개월, 매수·매도 각각 10bp 적용')
text(.523,.118,'2026년 2월의 순초과성과는 +4.13%p, KEC의 비용 전 기여는 +3.68%p다.')
text(.523,.061,'6개월 예측 38개 중 기간이 겹치지 않는 예측은 최대 8개다.',10,navy,True)
fig.savefig(dest/'pc26.png',dpi=155)
