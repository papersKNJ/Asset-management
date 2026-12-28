"""Render the paper figures from published summary tables. Run from any directory."""
from pathlib import Path
import os, csv
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt, font_manager
root = Path(__file__).resolve().parent
out = root / 'figures'
out.mkdir(exist_ok=True)
fonts = {f.name for f in font_manager.fontManager.ttflist}
font = os.getenv("P004_FONT") or next((x for x in ("Malgun Gothic","AppleGothic","Noto Sans CJK KR","NanumGothic") if x in fonts),None)
if not font:
    raise RuntimeError("한글 글꼴 설치 후 P004_FONT 환경변수에 글꼴 이름을 설정하세요.")
mpl.rcParams.update({'font.family':font,'axes.unicode_minus':False,'font.size':12,'text.color':'#142c45'})
def get(file,**filters):
    with (root/'runs'/file).open(encoding='utf-8-sig') as f:
        rows=[row for row in csv.DictReader(f) if all(row[k]==v for k,v in filters.items())]
    assert len(rows)==1
    return rows[0]
def forest(name,title,subtitle,labels,points,limits,ticks,foot,highlight):
    fig=plt.figure(figsize=(12.6,6.3))
    fig.text(.035,.895,title,weight='bold',fontsize=20)
    fig.text(.036,.823,subtitle,color='#435d73',fontsize=12)
    ax=fig.add_axes([.262,.195,.472,.547])
    ax.set_xlim(limits)
    n=len(labels)
    ax.set_ylim(-.5,n-.5)
    ax.set_xticks(ticks)
    ax.set_yticks([])
    ax.tick_params(axis='x',length=0,labelcolor='#486379',labelsize=10,pad=9)
    ax.spines[:].set_visible(False)
    ax.grid(axis='x',color='#e2e9ed',lw=.8)
    ax.axvline(0,color='#536b7f',lw=1.2)
    fig.text(.966,.752,'추정치   [개별 95% 구간]',ha='right',fontsize=11,color='#435d73')
    for i,(label,(v,l,h)) in enumerate(zip(labels,points)):
        y=n-i-1
        col='#006c64' if i in highlight else '#385e8b'
        ax.plot([l,h],[y,y],lw=3,c=col,solid_capstyle='round')
        ax.scatter([v],[y],color=col,s=105,edgecolor='white',zorder=5)
        for x,msg,align in [(-.48,label,'left'),(1.49,f'{v:+.2f}   [{l:+.2f}, {h:+.2f}]','right')]:
            ax.text(x,y,msg,transform=ax.get_yaxis_transform(),ha=align,va='center',fontsize=11.3,
                    color=col,weight='bold' if i in highlight else 'normal')
    fig.text(.036,.045,foot,color='#435d73',fontsize=10.5)
    fig.savefig(out/(name+'.png'),dpi=185,facecolor='white')
    plt.close(fig)
def interval(r,key):
    return [float(r[c]) for c in (key,'low','high')]
def pnl(hedge,state):
    x=interval(get(('R021' if hedge=='hedged' else 'R022')+'/tests.csv',sample='expanded',block='6',metric=hedge+'_'+state+'_bp'),'estimate')
    return [-x[0],-x[2],-x[1]] if state=='crash_loss' else x
forest('01_insurance','급락일 손실은 시장 노출을 줄이자 0에 가까워졌다',
       'Q5 매수·Q1 매도   /   일평균 손익, bp   /   평시 2,077일 · 급락 109일',
       [s+'  ·  '+h for s in ['평시','급락'] for h in ['헤지 전','종목별 베타 헤지','직접 추정 헤지']],
       [pnl(h,s) for s in ['normal','crash_loss'] for h in ['raw','hedged','controlled']],
       (-180,110),[-150,-100,-50,0,50,100],
       'P004  R021·R022   |   2017.02~2025.12 진입분, 비용 전. 급락은 시장 일수익률 하위 5%. 6개월 블록 재표집.',[2,5])
forest('02_concentration','집중도 상승 이후의 손익은 산업 구성을 맞추면 불확실하다',
       '집중도 산출 범위  /  보유 범위       ·       일반 베타 헤지 후 향후 6개월 누적 손익 차이, bp',
       ['전체  /  전체','전체  /  양사 제외','양사 제외  /  전체','양사 제외  /  양사 제외','양사 제외  /  업종 확인','양사 제외  /  산업 중립'],
       [interval(get('R024/lp.csv',universe=u,portfolio=p,metric='hhi',dep='controlled',spec='base',h='6'),'effect')
        for u,p in [('all','all'),('all','both'),('both','all'),('both','both'),('both','common'),('both','neutral')]],
       (-150,620),[-100,0,100,200,300,400,500,600],
       'P004  R024   |   양사는 삼성전자와 SK하이닉스. 각 HHI 변화 1표준편차 기준. 국소투영 99개 중첩 관측창, HAC 구간.',[5])

