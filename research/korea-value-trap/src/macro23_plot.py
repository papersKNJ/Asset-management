"""Create the Korean R023 comparison figure from the signed monthly estimates."""
from macro23 import dest,pd,np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
def read(k):return pd.read_csv(dest/(k+'.csv'))
dark='#162f48';teal='#007c73';red='#b34f30';gray='#526982'
plt.rcParams.update({'font.family':'Malgun Gothic','axes.unicode_minus':False,'font.size':10,'text.color':dark,'xtick.color':gray,'ytick.color':dark,'axes.labelcolor':gray})
fig=plt.figure(figsize=(13.6,8.1),facecolor='white')
def label(x,y,s,sz=10,c=gray,b=False):
    fig.text(x,y,s,fontsize=sz,color=c,fontweight='bold' if b else 'normal',va='center')
label(.045,.955,'P002     /     R023                            2017.05 – 2026.11',10,teal,True)
label(.045,.892,'15개 거시 지표에서 장단기 금리차는 어디에 나타났나',21,dark,True)
L=read('loadings')
p=read('pca')
z=L.groupby('key')[['w1','w2','w3']].mean().loc[read('dictionary').key].values
label(.045,.809,'세 주성분의 평균 가중치',13,dark,True)
label(.045,.765,'청록은 양수, 주황은 음수  ·  괄호는 평균 설명분산',9)
ax=fig.add_axes([.191,.122,.246,.575])
pal=LinearSegmentedColormap.from_list('weights',[red,'#fffefe',teal])
ax.imshow(z,vmin=-.5,vmax=.5,cmap=pal,aspect='auto')
ax.set_xticks(range(3),[f'PC{i} ({p["var"+str(i)].mean():.1%})' for i in range(1,4)])
ax.set_yticks(range(15),['국고채 10년 - 1년','AA- 회사채 - 국고채','CP - CD 91일','광의통화 M2','은행대출 증가율 변화','소비자물가','실질 소매판매','설비투자','소비자심리지수','광공업생산','제조업 평균가동률','제조업 재고율','원/달러','수출물량','순상품교역조건'])
ax.xaxis.tick_top();ax.tick_params(length=0,pad=7,labelsize=9)
ax.get_yticklabels()[0].set_fontweight('bold')
for i in range(15):
    if i and i%3==0:ax.axhline(i-.5,color='white',lw=3)
    for j in range(3):
        v=z[i,j];ax.text(j,i,f'{v:+.2f}' if abs(v)>=.005 else '0.00',va='center',ha='center',color='white' if abs(v)>.28 else dark,fontweight='bold' if i==0 else 'normal')
ax.spines[:].set_visible(False)
label(.492,.809,'PC1이 과거 75분위수를 넘은 시기',13,dark,True)
label(.492,.765,'이때 Deep 비중을 50%에서 25%로 축소  ·  보유월 기준',9)
ax=fig.add_axes([.528,.52,.42,.173])
t=np.arange(len(p))
for i in t[p.pc1_H.astype(bool)]:ax.axvspan(i-.5,i+.5,color='#ffeadb',lw=0)
ax.plot(t,p.pc1_rank*100,color=teal,lw=1.9)
ax.axhline(75,color=red,lw=1,ls='--')
m=p.month[p.month.str.endswith('01')]
ax.set_xticks(m.index,m.str[:4]);ax.set_yticks([0,25,50,75,100]);ax.set_ylim(-1,101);ax.set_xlim(-.5,len(t)-.5)
ax.grid(axis='y',color='#dfe8ec',lw=.5);ax.spines[:].set_visible(False);ax.tick_params(length=0,pad=5,labelsize=9)
label(.492,.421,'평균 비중을 맞춘 고정 배분 대비 연간 순성과',13,dark,True)
label(.492,.38,'Deep 축소 규칙  ·  연환산 차이와 95% 구간 (%p)',9)
ax=fig.add_axes([.661,.12,.287,.206])
c=read('comparisons').query("universe=='base' and ref=='mean' and mode=='binary' and bp==10 and sample=='all' and lag==12").set_index('model')
order=['legacy','same_start','wide','term_10_3','reduced13','delay']
ax.axvline(0,lw=1,color='#8c9baa')
for j,k in enumerate(order):
    v=c.loc[k];color=teal if k=='wide' else gray
    ax.plot([v.lo*100,v.hi*100],[j,j],color=color,lw=2.5,alpha=.63,solid_capstyle='round')
    ax.plot(v.annual*100,j,'o',ms=6,color=color)
    ax.text(2.35,j,f'{v.annual*100:+.2f}',ha='right',va='center',color=color,fontweight='bold',fontsize=9)
ax.set_yticks(range(6),['기존 금리 4개','금리 4개 · 학습 시작일 통일','거시 15개 · 10년 - 1년','거시 15개 · 10년 - 3년','중복 축소 13개','거시 15개 · 한 달 지연'])
ax.get_yticklabels()[2].set_fontweight('bold')
ax.set_ylim(5.55,-.55);ax.set_xlim(-2.15,2.38);ax.set_xticks([-2,-1,0,1,2]);ax.grid(axis='x',lw=.5,color='#dfe8ec')
ax.spines[:].set_visible(False);ax.tick_params(length=0,labelsize=9,pad=5)
label(.045,.041,'한국은행 ECOS  ·  과거 자료로 매월 PCA 재추정  ·  목표 비중 115개월, 비용 비교 103개월  ·  매수·매도 각각 10bp  ·  Newey–West 12시차',9)
fig.savefig(dest/'macro23.png',dpi=115)
