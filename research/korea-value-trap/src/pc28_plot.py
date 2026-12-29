"""Render R028 and R029 from the saved estimates."""
from pc28 import d28,d29,pd,np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ink='#172d45';accent='#00786a';red='#ae432d';blue='#47698a';line='#d4dee8'
plt.rcParams.update({'font.family':'Malgun Gothic','axes.unicode_minus':False,'font.size':10,'text.color':ink,'xtick.color':blue,'ytick.color':ink})
def read(folder,k):return pd.read_csv(folder/(k+'.csv'))
fig=plt.figure(figsize=(14,8.5),facecolor='white')
def txt(x,y,s,n=10,col=blue,b=False):
    fig.text(x,y,s,va='center',fontsize=n,color=col,fontweight='bold' if b else 'normal')
def bars(pos,names,r,limits,ticks,colors):
    ax=fig.add_axes(pos)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=6)
    ax.set(ylim=(len(r)-.5,-.5),xlim=limits,xticks=ticks)
    ax.set_axisbelow(True);ax.grid(axis='x',color=line,lw=.7)
    ax.axvline(0,color=blue,lw=.9)
    ax.set_yticks(range(len(r)),names)
    for i,v in enumerate(r):
        ax.barh(i,v,.52,color=colors[i])
        ax.text(1.02,i,f'{v:+.2f}',transform=ax.get_yaxis_transform(),va='center',color=colors[i],fontweight='bold')
txt(.045,.95,'P002     /     R028 · R029                    2022.03 – 2026.11 중 51개월',10,accent,True)
txt(.045,.884,'격차와 금리차를 추가한 효과는 Deep이 뒤처진 달에 집중됐다',21,ink,True)
txt(.045,.797,'비중을 일정하게 줄였을 때와 비교',14,ink,True)
txt(.045,.75,'고정 50/50 대비 비용 후 연 차이  ·  %p')
p=read(d28,'policy')
v=p.query("universe=='base'").set_index('model')
bars([.16,.48,.26,.225],['A × 0.25','A × 0.50','A × 0.75','기존 모형 A','A + 격차 B','B + 금리차 C'],v.loc[['A25','A50','A75','A','B','C'],'excess']*100,(-.06,1.8),[0,.5,1,1.5],[blue]*3+[ink,ink,accent])
txt(.54,.797,'C가 A보다 앞선 연 1.12%p의 구성',14,ink,True)
txt(.54,.75,'직전 3개월 성과 확인 여부와 해당 월 D - S에 따른 기여  ·  %p')
u=read(d28,'paths').query("universe=='base' and model=='C' and ref=='A'").set_index('state')
bars([.666,.48,.245,.225],['Deep 열위 22개월','Deep 반등 6개월','그 외 우위 17개월','이력 부족 6개월'],u.loc[['lagging','rebound','other_lead','unknown'],'net']*100,(-.42,1.65),[0,.5,1,1.5],[accent,red,red,blue])
txt(.045,.383,'종목 상한을 적용하면 성과 차이가 줄었다',14,ink,True)
txt(.045,.337,'상한별로 다시 학습한 C와 해당 50/50의 비용 후 연 차이  ·  %p')
txt(.54,.383,'세 가지 상한 모두 예측 오차가 커졌다',14,ink,True)
txt(.54,.337,'과거 평균 예측 대비 C의 6개월 표본외 R²  ·  %  ·  38개 예측')
idx=['base','cap20','cap15','cap10']
names=['상한 없음','20%','15%','10%']
bars([.16,.135,.26,.16],names,p.query("model=='C'").set_index('universe').loc[idx,'excess']*100,(-.06,1.8),[0,.5,1,1.5],[accent]+[blue]*3)
bars([.666,.135,.245,.16],names,read(d29,'forecasts').query("model=='C'").set_index('universe').loc[idx,'r2']*100,(-8.5,8.5),[-8,-4,0,4,8],[accent]+[red]*3)
txt(.045,.049,'A × λ는 50%에서 벗어난 비중에만 λ를 곱한다. C와 A의 연 차이 중 2026년 1~11월의 기여는 +1.05%p였다. 각 비교는 매수·매도에 각각 10bp를 적용했다.',10)
fig.savefig(d28/'pc28.png',dpi=125)
