from pathlib import Path
import sys
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
from matplotlib import font_manager
from matplotlib.dates import YearLocator,DateFormatter

def chart(out):
    plt.rcParams.update({'font.family':font_manager.FontProperties(fname='C:/Windows/Fonts/malgun.ttf').get_name(),
                         'axes.unicode_minus':False,'font.size':11,'text.color':'#182e45',
                         'axes.labelcolor':'#182e45','xtick.color':'#50657a','ytick.color':'#50657a'})
    d=pd.read_csv(out/'daily.csv',index_col=0,parse_dates=[0])
    m=pd.read_csv(out/'cycles.csv',parse_dates=['end'])
    m=m[m.closed & (m.id=='P1')]
    fig,(a,b)=plt.subplots(2,1,figsize=(12,7.5),gridspec_kw={'height_ratios':[1.7,1]})
    fig.subplots_adjust(left=.085,right=.95,top=.84,bottom=.12,hspace=.45)
    fig.text(.085,.93,'같은 변동성에서 현물·현금 조합이 전액 커버드콜보다 앞섰다',weight='bold',fontsize=19)
    for k,name,color in zip(['P0','P3','P2','P1'],['현물','현물·현금','50% 매도','100% 매도'],
                             ['#193854','#008275','#9561af','#d55b31']):
        s=d[k]
        a.plot(s,lw=1.6,label=f'{k}  {name}   {s.iloc[-1]:,.0f}',color=color)
    a.legend(frameon=False,ncol=4,loc='lower left',bbox_to_anchor=(-.015,1.01),fontsize=10)
    a.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
    b.set_title('전액 커버드콜의 월물별 콜 매도 순손익  ·  월초 자본 대비 %'.replace('월초','진입 시'),loc='left',pad=10,fontsize=13,weight='bold')
    b.bar(m.end,m.option_pct,width=22,color=['#008275' if x>0 else '#d55b31' for x in m.option_pct])
    b.axhline(0,color='#72859a',lw=.6)
    b.text(pd.Timestamp('2026-02-01'),-34,'2026년 5월 만기   -34.88%',ha='right',color='#a04620')
    for ax in (a,b):
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#dee6ed',lw=.7)
        ax.tick_params(length=0,pad=7)
        ax.set_xlim(d.index[0],pd.Timestamp('2026-12-25'))
        ax.xaxis.set_major_locator(YearLocator())
        ax.xaxis.set_major_formatter(DateFormatter('%Y'))
    fig.text(.085,.025,'KOSPI 200 / R008     2015.08.13 – 2026.11.06    |    초기 1,000 · 배당 재투자 · 비용 제외 · P3 사후 비중    |    하단은 완결 월물 134개, 이자 제외',fontsize=9)
    fig.savefig(out/'performance.png',dpi=155)
if __name__=='__main__':
    chart(Path(sys.argv[1]))
