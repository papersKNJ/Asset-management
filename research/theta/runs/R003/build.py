import pathlib

import nbformat as nb
from nbclient import NotebookClient

book = nb.v4.new_notebook(
    metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}
)


def md(s):
    book.cells.append(nb.v4.new_markdown_cell(s.strip()))


def code(s):
    book.cells.append(nb.v4.new_code_cell(s.strip()))


def part(i, title, loc, q, why, h, test, src):
    md(f"""## H{i:03d} · {title}

**① 원문 | {loc}**  
> {q}

**② 경제적 예측과 경쟁 설명**  
{why}

**③ 가설**  
{h}

**④ 식별 대상과 방법**  
{test}

**⑤ 구현 및 실행 · ⑥ 결과와 그림**""")
    code(src)
    md("**⑦ 해석과 한계**  \n" + notes.get(i, "검토 중"))


notes = {
    2: "평균 절대 델타 0.035는 작지만 27%는 기준을 넘고 평균도 양수다. IV−RV 0.14%p의 구간은 양쪽 부호를 포함한다. 최악 7건을 빼면 평균이 −22.03에서 +51.57bp로 바뀐다. 이를 장기 보상으로 외삽할 수 없다. 동일 만기 전 행사가 호가와 선도·배당으로 위험중립 분산을 합성하고 실현분산 및 델타헤지 손익과 대조해야 한다.",
    3: "A·B에서 수취액과 지급액이 함께 상승했다. B 이탈률 차이는 Holm 보정 후에도 남는다. 순액 구간은 두 모형 모두 ±10bp보다 넓다. 가격 효율성이나 헤지 수요 충격은 식별되지 않는다. 주체별 순매수·호가, 외생적인 헤지 의무 변경 전후의 영향군과 비교군, 평행추세 확인이 필요하다.",
    4: "일별 고상태 67.1%와 롤 차단 69.2%는 분모가 다르다. 선행 11건의 평균 IV는 3.89%p 상승했고 절대변동은 전후 1.10%에서 0.74%로 낮아졌다. 모든 증분이 음수지만 환매 6건은 CD 초과다. 신호일을 포함하는 과거 창과 짧은 사후 창의 비대칭, 평균회귀 및 세타 미도달 선택이 남는다. 동일 충격·잔존만기의 미전환일과 비교해야 후행성 자체를 구별할 수 있다.",
    5: "41건 중 27건은 세타 환매, 그중 8건만 이후 만기 전 A 전환이 있었다. 보유일 13.02%와 CD 하회 2건이 큰 비율의 배경이다. 일별 MDD는 −3.81%다. 초기 200집합의 베가 차이가 0.61 표준편차여서 결과 확인 뒤 교환 매칭을 추가했다. 평균 균형은 좋아졌지만 실제 A와 평균 26.9건을 공유한다. 7%라는 대조 비율은 독립 p값이 아니다. 호가로 계산한 사전 민감도와 예상 보유일 모형을 봉인해 재검정해야 한다.",
    6: "전환 횟수는 B가 가장 많지만 공통 충격 기회 9건에서는 A가 더 자주 전환했다. 원문 SL-b 0.372는 손절에만 거래량 유보를 적용하면 재현된다. 양쪽 모두 유보하지 않으면 0.360이다. 둘 다 유보하면 B의 평균 우위가 음수로 바뀐다. 2026년 4월 급등에서 SL-b도 손실을 줄였고 2025년 10월에는 B가 놓쳤다. 상위 세 건과 체결 가정에 민감하므로 독자적 예측력은 유보한다.",
    7: "차단이 없었을 때 재전환 22건이 국면 환매 증분의 95.5%를 차지한다. 다만 최초 수취액은 같은 차단군의 나머지보다 작다. 같은 월물의 환매 증분에서는 진입 프리미엄이 정확히 소거된다. 세 사건 제외 시 교차차가 −2.85bp에 그친다. 무지급군의 세타 비용도 사후로 정한 집단에서 관찰한 값이다.",
    8: "IV 통제 후 20.74%p 차이가 남지만 Holm p=0.226이다. 복귀 비율은 17/64 대 20/53이다. 전체 발동 89건 중 74건은 첫 2% 이탈 전에 발생했고 정의한 복귀 경로는 3건뿐이다. 이 정의에서 되돌림이 발동의 주된 선행 사건이라는 해석은 성립하지 않는다. 장중 미세한 복귀는 종가로 볼 수 없다. 일중 지수·IV와 거래 가능한 양방향 호가로 최초 사건 순서를 추적해야 한다.",
    9: "모든 모형의 평균 상호작용 추정치가 음수이나 구간은 넓다. C 병용의 표본 우위는 2025년 10월 제외 시에만 역전한다. 해당 충격을 빼는 것은 민감도 점검이다. 전환 속도의 인과효과를 분리하려면 252일과 단기 창의 경보 빈도를 학습 구간에서 맞춘 뒤 같은 평가 구간에서 비교해야 한다.",
    10: "평가 시점의 프리미엄 회수율 중앙값은 25.2%이고 신호는 롤 다음 거래일에 집중된다. 환매 시 9건이 목표에 미달하고 5건은 현금보다 불리하다. 시간 외 잔차가 크며 익일 변화가 평균 11.26bp를 깎는다. 상위 개선 3건을 빼면 증분 평균이 −21.48bp다. 5일 전 감마는 진입 IV를 고정한 모형 대용치다. 실제 감마·베가 기여를 분리하려면 동시각 변동성 곡면과 선물 헤지 체결가로 일중 재평가하고 점프 잔차를 남겨야 한다.",
    11: "실제 12쌍의 MDD가 모두 개선됐지만 동일 차단 횟수에서도 더 나빠진 배열이 있다. 132회 중 15회는 12쌍이 동시에 개선됐다. B와 C의 필터 효과 차이는 이 표본의 짝지은 비교에서 관측되지만 어느 경제 경로가 원인인지는 드러나지 않는다. 회전은 시장 구조가 바뀌어도 모든 시점이 교환 가능하다는 강한 가정에 의존한다.",
    12: "A와 B의 2틱 CAGR 감소는 0.09와 0.27%p다. 대체 가격을 사용한 세 월물을 공통 제외하면 B−SL 평균은 −10.40bp다. 임계치와 3일 확인 결과는 tab_rg_12의 기존 집계 인수값이다. 동일 종가 행은 실현 가능성 판정에서 제외한다. 실제 계좌 검증에는 동시호가 시각·잔량, 승수 이력, 증거금·마진콜·수수료와 미체결 처리 자료가 필요하다. 관측 후 주문 가능한 최초 매수·매도 호가로 원화 계좌를 재생해야 한다.",
}
md("""# P001　경제적 메커니즘 검증
**R003　|　연구보고서 v3.0　|　2015.08.17 – 2026.10.08　|　완결 월물 133개**

같은 성과를 설명하는 경로 중 무엇이 관측 자료와 맞는가? 초록, 본문 1~6장, 사례 상자, 표 1~13과 부록 A를 검토했다. 아래 인용은 핵심 문장 또는 연속 발췌다. 반복 주장은 같은 번호로 통합했다. 2장의 다른 시장 선행연구는 국내 자료로 재검정할 대상에서 제외했다.

|구분|검증 범위|
|---|---|
|항등식·규칙|§3.1–3.3에서 초과손익은 (수취액 − 지급 또는 환매액)/풋 행사가다. 필터 증분은 차단 월물의 기존 초과손익에 음수를 곱한 값이다. 단순합은 복리 차이가 아니다. 환매 뒤 포지션 민감도는 0이다.|
|모형 조건부 명제|§1.1의 그릭 전개는 국소 근사다. 실제 시가의 델타 중립, 시간가치 실현, 감마 손실 귀속은 별도 문제다.|
|관측 사실|§4.1·표 4~11의 경로별 수치와 부록의 재현 주장은 자료 점검에 사용한다. 손실 빈도와 시점은 원인에 대한 증거와 구별한다.|
|경제 가설|§1~2·5.2의 가격과 위험, §4.2~4.4의 모형별 경로, §4.5·5.1의 공통 준칙과 비용, §6·표 13의 대안을 순서대로 검토한다.|

### 설계와 판정 규칙
보고서와 기존 결과를 본 뒤 정한 **동일 표본 사후 분석**이다. 월물은 시간순으로 짝지었다. 2026년 8월 무거래·10월 미완결 롤은 원 설계대로 제외한다. 숫자 세 자리는 진입 제한・국면 환매・세타 환매 순서다. O는 적용, X는 미적용이다. 월물당 각 1단위, 원금 전액 CD, 비용 0을 기본으로 하며 계약승수는 비율에서 소거된다. 지수 시가로 선택한 두 종목의 시가 동시 거래는 가정이다. 전일 상태로 차단하고 종가 신호 다음 거래일 시가에 한 번 환매한다. 재진입은 없다.

시가 IV는 시가를 관측한 뒤 추정한 사후 통제값이다. 원장 세타는 기존 연구의 진입일 IV 및 결측 시 역산값에 의존하므로 해당 공시 시각을 확인하기 전에는 시가에 알려진 신호로 취급하지 않는다. 표본의 최악 7개 월물 평균은 약 5% 하위 꼬리의 요약치다. 표와 해석은 기록된 입력 버전에 한정한다.\n\n주검정은 아래 **검정표에 이름을 등록한 대비 전체**다. H₀는 각 차이 또는 계수 0, H₁은 양측 비영이며 본문에 기대 방향을 명시한다. 월물 순환 이동블록 길이 3, 일별은 중첩 21일보다 긴 63일로 3,999회 공동 재추출한다. 6개월·126일 구간도 병기한다. 양측 p는 중심화한 재표집 편차의 절댓값 기준이며 95% 구간은 백분위수다. 마지막에 Holm 가족오류율 5%를 적용한다. 원문 표 3의 기준선 비교와 질문이 다르다. 나머지 분해·제외·대조군 순위는 탐색적이다. 구조 변화, 긴 국면, 소수 위기에서는 구간도 불안정하다. 보정으로 과거 후보 탐색을 없앨 수 없다.

경제적 크기는 전체 주기 평균 bp, 확률·CAGR·MDD 차이 %p와 비용 후 CD 초과 여부로 읽는다. **지지**는 명시한 표본 명제의 직접 확인 또는 보정 후 견고한 예측, **조건부 지지**는 일부 경로나 가정에 한정된 방향 일치, **기각**은 직접 반례 또는 견고한 역방향, **판단 유보**는 식별·정밀도 부족이다. 비유의성은 동등성의 증거가 아니다. 인과 해석에는 신호의 사전 가용성, 비교 가능한 노출과 공통 지지, 미관측 교란 부재, 같은 가격 체결과 무시장충격이 필요하다. 매개효과에는 신호 이후의 교란도 통제해야 한다.

### 재실행
P001 outputs 또는 연구소 루트에서 Run All. 원 연구 vol_forecast 환경의 패키지와 data/interim, P001 runs/R002를 읽는다. 위치가 달라지면 환경변수 VOL_FORECAST와 P001_ROOT를 지정한다. 원 연구의 src/rebuild_inputs.py가 만든 경로와 src/combined_exit.py 원장을 읽고 독립적으로 손익을 대조한다. 대상 DOCX SHA256은 59E0BE87CBE9C118EA9AF2221D03002F0CF7A53B0413D8B8C4A369ED490CBED3이다.""")
code("""
import os, sys, hashlib, platform
from pathlib import Path
import pandas as pd, numpy as np, scipy, matplotlib
from scipy.special import ndtr
from scipy.optimize import brentq
from IPython.display import display
import matplotlib.pyplot as plt
%matplotlib inline
plt.rcParams.update({'font.family':['Malgun Gothic','DejaVu Sans'],'axes.unicode_minus':False,'figure.dpi':108})
pd.options.display.float_format='{:.4f}'.format
root=next(j for p in [Path(os.getenv('P001_ROOT','.')).resolve(),*Path.cwd().parents]
          for j in (p,p/'projects/P001_Vol_Regime',p/'Quant_Research_Lab/projects/P001_Vol_Regime') if (j/'runs/R002/ledger.csv').exists())
v=Path(os.getenv('VOL_FORECAST',Path('private/vol_forecast')))
sys.path.insert(0,str(v/'src'))
from volkit import rg2x2 as rg
from volkit.v7 import common,data,engine
base=root/'runs/R002'
raw=v/'data/interim'
print(platform.python_version(),pd.__version__,np.__version__,scipy.__version__,matplotlib.__version__)
for f in [base/'ledger.csv',base/'states.csv',base/'paths.csv',raw/'k200_ohlc.parquet',raw/'k200_options.parquet',raw/'rates.parquet',v/'config_v7.yaml',next((v/'results/side_rg2x2/tables').glob('tab_rg_12_*.csv')),v/'src/volkit/rg2x2.py']:
    print(f.name, hashlib.sha256(f.read_bytes()).hexdigest())
def read(n,dates):
    return pd.read_csv(base/(n+'.csv'),parse_dates=dates)
L=read('ledger',['roll','signal','end'])
P=read('paths',['date','roll'])
Z=read('states',['date']).set_index('date').astype(int)
S=pd.read_parquet(raw/'k200_ohlc.parquet').sort_index()
assert Z.index.is_unique and S.index.is_unique and not P.duplicated(['roll','date']).any()
assert not L.duplicated(['mod','code','roll']).any() and len(L)==24*133
G=[g.reset_index(drop=True) for _,g in P.groupby('roll')]
N=len(G)
assert N==133 and all(g.date.is_monotonic_increasing and (Z.index[g.pos]==g.date).all() for g in G)
t=pd.DatetimeIndex([g.roll[0] for g in G])
E=pd.DatetimeIndex([g.date.iloc[-1] for g in G])
b=P.drop_duplicates('roll').set_index('roll').loc[t]
K=b.Kp.values; U=b.Kc.values; prem=(b.call+b.put).values; cd=b.cd.values
spot=S.open.loc[t].values; end=S.close.loc[E].values
pay=np.maximum(end-U,0)+np.maximum(K-end,0)
assert np.allclose(pay,b.pay,atol=1e-8,rtol=0)
def leg(m,k):
    return L[(L['mod']==m)&(L.code==k)].set_index('roll').loc[t]
def x(m,k):return (leg(m,k).ret.values-cd)*1e4
X=x('A','XXX'); T=x('A','XXO')
bad={m:Z[m].values[b.pos-1].astype(bool) for m in 'ABC'}
hit=leg('A','XXO').event.eq('theta').values
def first(mask,default):
    ix=np.flatnonzero(mask)
    return ix[0] if len(ix) else default
def trade(i,j):
    g=G[i]
    return (prem[i]-(g.fill[j+1] if j<len(g)-1 else pay[i]))/K[i]*1e4
def flip(z,g):
    return first(np.diff(z[g.pos[0]-1:g.pos.iloc[-1]])==1,len(g)-1)
th=np.array([first((g.mark<=prem[i]-g.theta*(g.date-g.date[0]).dt.days)&(g.skip==0)&(g.index>0),len(g)-1) for i,g in enumerate(G)])
rgday={m:np.array([flip(Z[m].values,g) for g in G]) for m in 'ABC'}
last=np.array([len(g)-1 for g in G])
def replay(m,k):
    days=np.minimum(rgday[m] if k[1]=='O' else last,th if k[2]=='O' else last)
    return np.array([0 if k[0]=='O' and bad[m][i] else trade(i,j) for i,j in enumerate(days)])
err=max(abs(replay(m,k)-x(m,k)).max() for m,k in L.groupby(['mod','code']).groups)
assert err<1e-6 and (hit==(th<last)).all()
print('3,192건 최대오차 bp',err,'첫 월물',t[0],prem[0],pay[0],K[0],X[0],'종료',E[-1])
print('대체 환매 사용 월물',L.loc[L.alt>0,'roll'].unique(),'세타 유보 행',P.skip.sum())
O=pd.read_parquet(raw/'k200_options.parquet',columns=['date','expiry','kind','strike','cp','open','close','next_base','iv','iv_ok','volume'])
O=O[O.kind=='monthly'].set_index(['date','expiry','cp','strike'])
assert O.index.is_unique
def opt(day,expiry,cp,k):return O.reindex(pd.MultiIndex.from_arrays([day,expiry,[cp]*len(day),k]))
for cp,k,p in [('C',U,b.call),('P',K,b.put)]:
    assert np.allclose(opt(t,E,cp,k).open,p)
r=np.log(S.close).diff()
rv=r.rolling(21).std().shift().loc[t].values*np.sqrt(252)
tau=(E-t).days.to_numpy()/365
# 동시 시가 역산. 배당 0, CD의 연속복리 환산 근사
rate=np.log1p(cd)/tau
def greek(s,k,h,sig,a,c):
    d=(np.log(s/k)+(a+sig**2/2)*h)/(sig*np.sqrt(h))
    phi=np.exp(-d*d/2)/np.sqrt(2*np.pi)
    return np.array([c*(s*ndtr(c*d)-k*np.exp(-a*h)*ndtr(c*(d-sig*np.sqrt(h)))),c*ndtr(c*d),phi/(s*sig*np.sqrt(h)),s*phi*np.sqrt(h)])
def invert(k,p,c):
    return np.array([brentq(lambda u:greek(s,z,h,u,a,c)[0]-w,1e-5,6) for s,z,h,a,w in zip(spot,k,tau,rate,p)])
ic=invert(U,b.call,1); ip=invert(K,b.put,-1); iv=(ic+ip)/2
_,delta,gamma,vega=-(greek(spot,U,tau,ic,rate,1)+greek(spot,K,tau,ip,rate,-1))
print('시가 IV 유효 쌍',np.isfinite(iv).sum())
""")
code("""
from functools import lru_cache
@lru_cache(None)
def blocks(n,l):
    rng=np.random.default_rng(3017+l)
    return ((rng.integers(n,size=(3999,(n+l-1)//l,1),dtype=np.int32)+np.arange(l,dtype=np.int32))%n).reshape(3999,-1)[:,:n]
tests={}
def test(name,y,z=None,controls=(),length=3):
    y=np.asarray(y,float)
    a=np.column_stack([np.ones(len(y))]+([] if z is None else [z,*controls]))
    assert np.isfinite(a).all() and np.isfinite(y).all()
    def calc(i):
        if z is None:return y[i].mean(-1)
        d=a[i]; u=np.swapaxes(d,-1,-2)
        return (np.linalg.pinv(u@d)@(u@y[i][...,None]))[...,1,0]
    est=float(calc(np.arange(len(y))))
    row=[len(y),est]
    for l in (length,length*2):
        vals=calc(blocks(len(y),l))
        row.extend(np.quantile(vals,[.025,.975]))
        if l==length:pv=(1+np.sum(abs(vals-est)>=abs(est)-1e-12))/4000
    tests[name]=row+[pv]
    print(f'{name}   {est:.3f}  [{row[2]:.3f}, {row[3]:.3f}]  p={pv:.4f}')
    return est
def fig(labels,values,title):
    f,ax=plt.subplots(figsize=(8,2.45),layout='constrained')
    bars=ax.bar(labels,values,color=['#156c79' if a>=0 else '#bb502e' for a in values],width=.58)
    ax.axhline(0,color='#333333',lw=.7)
    ax.bar_label(bars,fmt='%.2f',padding=3,fontsize=9)
    ax.margins(y=.24); ax.spines[['right','top','left']].set_visible(False)
    ax.set_title(title.replace('−','-'),loc='left',fontsize=11)
    plt.show();plt.close(f)
def sort(y):
    d=np.sqrt(np.mean(np.minimum(y,0)**2,axis=-1))
    return np.divide(np.mean(y,axis=-1)*np.sqrt(12),d,out=np.full_like(d,np.nan),where=d>1e-10)
def growth(y,c=cd):return 100*(np.exp(np.log1p(c+y/1e4).mean(axis=-1)*12)-1)
def dd(y,c=cd):
    w=np.cumprod(1+c+y/1e4,axis=-1)
    return 100*(w/np.maximum(1,np.maximum.accumulate(w,axis=-1))-1).min(axis=-1)
def tail(y,n=7):return np.sort(y,axis=-1)[...,:n].mean(-1)
def diff(y,z):return y[z].mean()-y[~z].mean()
def show(rows,cols):display(pd.DataFrame(rows,columns=cols.split()).set_index(cols.split()[0]))
print('CD CAGR',growth(np.zeros(N)))
""")
part(
    2,
    "변동성 보상과 초기 방향 노출",
    "§1.1, §2.2, §4.1",
    "외가격 양매도 포지션은 진입 시점에 델타 중립(Δ ≈ 0)에 가깝게 구성되며",
    "같은 거리라도 풋·콜 스큐가 델타를 바꾼다. IV가 사후 변동성을 웃돈다면 보상 가설과 일치하지만 방향성 점프도 수익을 지배할 수 있다.",
    "평균 IV−RV와 평균 순델타는 각각 0 대 비영. 전자는 양수 예상. 보조적으로 |델타|≤0.05를 근사 중립 기준으로 둔다.",
    "시가 역산 BS 양쪽 IV 평균에서 롤 시가부터 만기 종가까지 일별 로그변화 제곱합의 연율 제곱근을 뺀다. 옵션별 IV와 물리적 실현치의 대용 비교다. 7개 최악 월물의 집중도도 측정한다.",
    """
real=np.array([np.sqrt(252*np.mean(np.diff(np.log(np.r_[spot[i],S.close.loc[g.date].values]))**2)) for i,g in enumerate(G)])
gap=test('02 IV−RV %p',100*(iv-real))
test('02 매도 델타',delta)
print('평균 절대 델타, 0.05 이내 비중',abs(delta).mean(),(abs(delta)<=.05).mean())
print('XXX 평균 bp, 최악 7 평균, 나머지 평균, 상승·하락 지급 월물',X.mean(),tail(X),np.sort(X)[7:].mean(),(end>U).sum(),(end<K).sum())
fig(['시가 IV','실현 RV','차이'],[iv.mean()*100,real.mean()*100,gap],'연율 변동성 평균(%)과 차이(%p)')
""",
)
part(
    3,
    "위험 예측과 가격 반영",
    "§1.1, §2.1, §5.2 표 12",
    "그 근본적인 경제적 이유는 옵션 가격의 효율적 반영에 있다.",
    "위험이 지속되면 고변동 A·B에서 이탈과 지급액이 증가하고 수취액도 올라야 한다. 헤지 수요 외에 잔존일·호가·공통 충격도 가격을 움직인다. C는 대조군이다.",
    "상태 1−0의 이탈률·수취·지급·순손익 차이 각각 0 대 비영. A·B에서 앞 세 항 양수 예상. 효율성에는 순차이가 경제적 허용폭 안에 있어야 한다.",
    "일별 종가 21거래일 후 ±5% 밖인지 계산하고 마지막 21일을 제외한다. 월물 손익 양변을 같은 Kp로 나눠 상쇄를 측정한다. 순차이 ±10bp를 예시 동등성 폭으로 두고 구간 전체가 들어오는지 확인한다.",
    """
s=S.close.loc[Z.index]; out=(s.shift(-21)/s-1).abs().iloc[:-21].gt(.05).to_numpy()
rows=[]; prices=[]
for m,z in bad.items():
    u=Z[m].values[:-21].astype(bool)
    test('03 '+m+' 이탈 %p',100*out,u,length=63)
    for a,y in [('수취',prem/K*1e4),('지급',pay/K*1e4),('순액',X)]:
        test('03 '+m+a+' bp',y,z)
    prices.extend([diff(prem/K,z)*1e4,diff(pay/K,z)*1e4])
    for h in [False,True]:
        j=z==h
        rows.append([m+str(int(h)),j.sum(),100*out[u==h].mean(),100*(prem/spot)[j].mean(),100*(pay[j]>0).mean(),X[j].mean()])
show(rows,'상태 월물수 일별이탈% 시가대비수취% 만기지급빈도% 순bp')
fig(['A 수취','A 지급','B 수취','B 지급','C 수취','C 지급'],prices,'상태 1에서 추가로 받은 금액과 지급한 금액 · bp')
""",
)
part(
    4,
    "A의 군집과 후행 환매",
    "§4.2 그림 1 및 3번째 분기",
    "이 시점에 뒤늦게 환매하면 손실만 확정짓고 이후의 가격 안정화에 따른 프리미엄 회복 기회를 박탈하게 된다.",
    "21일 창은 충격을 뒤늦게 반영할 수 있다. 신호 전에 손실과 IV 상승, 이후 안정과 회복이 예상된다. 겹치는 창과 세타 미발동 조건만으로도 나쁜 경로가 선별된다.",
    "A 고상태의 미래 RV 차이와 OOO−OXO 평균은 0 대 비영. 각각 양·음 예상. 모든 선행 환매가 손실 확정이라는 강한 명제는 건별 확인한다.",
    "세타보다 엄격히 앞선 국면 신호에서 두 다리 유효 KRX 일별 IV와 진입일 IV를 비교한다. 신호 전후 최대 5일 절대수익률 평균으로 안정화를 진단한다. XOX 전체와 조건부 사례를 구분한다.",
    """
test('04 A 미래 RV %p',real*100,bad['A'])
A=x('A','OXO'); da=x('A','OOO')-A
test('04 A 병용 bp',da)
def quote_iv(days):
    legs=[opt(days,E,c,k) for c,k in [('C',U),('P',K)]]
    return np.mean([np.where(o.iv_ok & (o.volume>0),o.iv,np.nan) for o in legs],axis=0)
jA=rgday['A']; early=(jA<th)&~bad['A']
days=pd.DatetimeIndex([g.date[j] for g,j in zip(G,jA)])
change=quote_iv(days)-quote_iv(t)
rows=[]
for i in np.where(early)[0]:
    g=G[i]; j=jA[i]; a=abs(r.loc[g.date].values)*100
    rows.append([str(t[i].date()),a[max(0,j-4):j+1].mean(),a[j+1:j+6].mean(),change[i],(prem[i]-g.mark[j])/K[i]*1e4,x('A','OOO')[i],da[i]])
show(rows,'롤일 전% 후% IV변화p 평가bp 환매bp 증분bp')
print('평균',np.nanmean(np.array(rows,dtype=object)[:,1:].astype(float),axis=0),'XOX−XXX bp',(x('A','XOX')-X).mean())
print('A XOX 환매, 상대 개선, 악화',sum(jA<last),sum(x('A','XOX')>X+1e-8),sum(x('A','XOX')<X-1e-8))
print('A 일별 1 비중, 롤 차단율, 다음날 1 유지율',Z.A.mean(),bad['A'].mean(),Z.A.shift(-1)[Z.A==1].mean())
fig([str(i+1) for i in range(len(rows))],da[early],'A 국면 선행 월물 · 시간순 OOO−OXO (bp)')
""",
)
part(
    5,
    "A의 선별력과 희소 손실",
    "§4.2 표 5, §5.1, 표 13",
    "반면 A OXO는 완만하지만 극히 낮은 변동성으로 전 기간에 걸쳐 현금을 꾸준히 상회하는 경로를 그렸다.",
    "실제 선별력이 있다면 거래 수와 예상 위험이 비슷해도 하방이 작아야 한다. 무거래와 분모 축소가 대안이다. 누적 CD 하회 시점은 문장 그대로 점검한다.",
    "OXO−XXO 평균 0 대 양의 방향을 포함한 비영. 위험 매칭 후 최악 7 평균 우위가 없다는 가설도 대조군 순위로 진단한다.",
    "진입 시점 정보로 이전 월물 중 IV·만기 최근접 12개의 평균 실제 보유일을 예측치로 쓴다(첫 월물은 전체 일수 절반). 예상일·1% 이동 감마손실·1%p 베가손실을 표준화하고 매번 41개를 뽑은 2만 집합 중 평균 거리 최소 200개를 남긴다. 사후 균형 진단이며 매칭 실패 여부도 표시한다.",
    """
test('05 A 진입 bp',A-T)
dur=np.minimum(th+1,last)
pred=[]
for i in range(N):
    near=np.argsort(((iv[:i]-iv[i])/.1)**2+((tau[:i]-tau[i])*60)**2)[:12]
    pred.append(dur[near].mean() if i else last[i]/2)
risk=np.column_stack([pred,-.5*gamma*spot**2/K,-vega*100/K])
risk=(risk-risk.mean(0))/risk.std(0)
keep=~bad['A']; rng=np.random.default_rng(105)
masks=np.argsort(rng.random((20000,N)),axis=1).argsort(axis=1)<keep.sum()
dist=masks@risk/keep.sum()-risk[keep].mean(0)
near=np.argsort(np.linalg.norm(dist,axis=1))[:200]
adverse=tail(masks*T)
unmatched=np.median(adverse)
# 초기 매칭의 베가 불균형을 확인한 뒤 추가한 탐색적 교환
for k in near:
    for _ in range(41):
        a=np.where(masks[k])[0]; d=np.where(~masks[k])[0]
        loss=np.linalg.norm(dist[k]+(risk[d,None]-risk[a])/len(a),axis=2)
        if loss.min()>=np.linalg.norm(dist[k]): break
        u,w=np.unravel_index(loss.argmin(),loss.shape)
        masks[k,[d[u],a[w]]]=[True,False]
        dist[k]=risk[masks[k]].mean(0)-risk[keep].mean(0)
adverse=tail(masks*T)
print('교환 후 평균 중복 월물 수, 고유 집합',masks[near][:,keep].sum(1).mean(),len(np.unique(masks[near],axis=0)))
ratio=np.cumprod((1+cd+A/1e4)/(1+cd))
print('진입·세타·하회·누적 CD 미달 수',keep.sum(),hit[keep].sum(),(A<0).sum(),(ratio<1-1e-10).sum())
print('평균 표준화 차이',dist[near].mean(0),'대조군이 동등 이상인 비율',(adverse[near]>=tail(A)).mean())
print('Sortino, 분모 0 재표집 수',sort(A),np.isnan(sort(A[blocks(N,3)])).sum())
cash=data.cash_return(pd.read_parquet(raw/'rates.parquet')[common.load_cfg()['cash']['column']], S.index)
daily=[]
for i,g in enumerate(G):
    val=np.cumprod(1+cash.loc[g.date].values)
    pnl=(prem[i]-g.mark.values)/K[i] if keep[i] else np.zeros(len(g))
    pnl[dur[i]:]=A[i]/1e4
    nav=val+pnl
    daily.extend(nav/np.r_[1,nav[:-1]]-1)
    assert abs(nav[-1]-1-cd[i]-A[i]/1e4)<1e-8
print('주기말, 일별 MDD %',dd(A),dd(np.array(daily)*1e4,0))
print('실제 보유일 합, 전체 가능일',dur[keep].sum(),last.sum(),'세타 후 A 전환',np.sum(keep&(th<jA)&(jA<last)))
fig(['전체 무작위 중앙','매칭 중앙','A OXO'],[unmatched,np.median(adverse[near]),tail(A)],'최악 7개 월물 평균 · bp, 현금 월물 포함')
""",
)

part(
    6,
    "B의 위기 대응과 단순 손절",
    "§4.3 그림 2·사례 상자, §5.1",
    "세 대전략 중 단기 변동성 급등에 가장 기민하게 반응한다.",
    "급변을 빨리 알린다면 충격 당일 0→1 전환이 많고 손절보다 순편익이 커야 한다. 단순 가격 돌파와 일부 급등 사건도 같은 설명이 가능하다.",
    "B XOX−XXX, B XOX−SL-b 평균은 각각 0 대 비영, 양수 예상. 충격 포착률 순위도 확인한다.",
    "전일 0인 날 중 절대 로그수익률 2% 이상인 날의 당일 경보율과 전 모형이 0이던 공통 기회를 센다. SL-b는 첫 종가 행사가 접촉, 두 전략 모두 거래량과 무관하게 익일 동일 가격 규칙을 사용한다. 보조로 두 다리 거래가 있는 신호만 허용한다.",
    """
shock=(r.loc[Z.index].abs()>=.02)
common0=Z.shift().eq(0).all(axis=1)
for m in 'ABC':
    eligible=Z[m].shift().eq(0)&shock
    print(m,'상향 횟수, 충격 기회, 포착률, 공통 기회·포착률',Z[m].diff().eq(1).sum(),eligible.sum(),Z[m][eligible].mean(),(common0&shock).sum(),Z[m][common0&shock].mean())
B=x('B','XOX'); gain=B-X
def stop(i,g,kind,restrict):
    s=S.close.loc[g.date].values
    mask=(s>=U[i])|(s<=K[i]) if kind=='SL' else np.diff(Z.B.values[g.pos[0]-1:g.pos.iloc[-1]+1])==1
    if restrict:mask &= g.skip.values==0
    return trade(i,first(mask,last[i]))
def sim(kind,restrict=False):return np.array([stop(i,g,kind,restrict) for i,g in enumerate(G)])
SL=sim('SL')
assert np.allclose(sim('B'),B)
test('06 B 국면 bp',gain);test('06 B−SL bp',B-SL)
print('2026 롤 제외 B와 CD 누적 %',[(np.prod(1+cd[t.year<2026]+y[t.year<2026]/1e4)-1)*100 for y in [B,np.zeros(N)]])
idx=blocks(N,3)
print('Sortino B, SL, 차이 95% 구간, 증분 상관',sort(B),sort(SL),np.nanquantile(sort(B[idx])-sort(SL[idx]),[.025,.975]),np.corrcoef(gain,SL-X)[0,1])
print('원 v7의 SL-b만 거래량 유보한 Sortino',sort(sim('SL',True)))
print('거래량 조건부 B−SL bp',(sim('B',True)-sim('SL',True)).mean())
top=gain.argsort()[-3:]
print(t[top],gain[top].sum()/gain.sum(),'세 건 제외 평균 bp',np.delete(gain,top).mean())
for i in np.where(t.strftime('%Y-%m').isin(['2026-04','2025-10']))[0]:
    print(t[i],spot[i],end[i],leg('B','XOX').signal.iloc[i],(np.array([X[i],B[i],SL[i]])/100+cd[i]*100))
fig(['XXX','SL-b','B XOX'],[tail(y) for y in (X,SL,B)],'위기 대응 · 최악 7개 월물 평균 (bp)')
""",
)
part(
    7,
    "B의 진입 차단과 세타의 기회비용",
    "§4.3 표 6, §4.5",
    "바로 이 22건이 B XOX 전체 개선 효과의 95.5%(+50.48%p)를 차지한다.",
    "초기 고변동에서 1→0→1을 거치면 위험 재확대에 대응할 수 있다. 세타 선행은 남은 보험료를 버린다. 대안은 일부 우연한 급등 회피다.",
    "진입×국면의 이중차분과 XOO−XOX 평균은 각각 0 대 비영, 음수 예상. 정상 만기 무지급군에서도 세타의 비용을 확인한다.",
    "동일 월물에서 국면 환매의 한계가치를 차단 전후 차감한다. 재전환 기여를 지급 유무별로 분해하고 세타 증분도 같은 집단에서 계산한다.",
    """
z=bad['B']; re=z&(rgday['B']<last)
interaction=x('B','OOX')-x('B','OXX')-gain
assert np.allclose(interaction,-z.astype(float)*gain)
bt=x('B','XOO')-B
test('07 B 차단×청산 bp',interaction);test('07 B 세타 bp',bt)
print('차단, 재전환, 개선 기여율, 3건 제외 차단×청산 평균',z.sum(),re.sum(),gain[re].sum()/gain.sum(),np.delete(interaction,top).mean())
print('차단군 진입 프리미엄 bp 재전환, 기타',(prem/K*1e4)[re].mean(),(prem/K*1e4)[z&~re].mean())
show([[name,j.sum(),gain[j].sum()/100,bt[j].sum()/100,(bt[j]<0).sum()] for name,j in [('재전환',re),('만기무지급',pay==0),('만기지급',pay>0),('전체',pay>=0)]],'집단 건수 국면증분합p 세타증분합p 세타불리')
fig(['만기','국면','세타','병용'],[-x('B',k)[z].sum()/100 for k in ['XXX','XOX','XXO','XOO']],'B 차단 41개 월물의 현금 대체 효과 · 단순합 %p')
""",
)
part(
    8,
    "C의 되돌림과 세타 발동",
    "§2.2, §4.4 표 8~9, 표 13",
    "이 되돌림 과정에서 시간가치(Θ) 감소와 평가손익 회복이 맞물려 만기 이전에 세타 목표치에 도달하고 포지션을 조기 종료할 기회가 빈번하게 형성된다.",
    "순환군은 이탈 뒤 중심으로 먼저 복귀하고 세타도 더 자주 발동해야 한다. 낮은 IV, 목표의 상대 높이, 만기와 추세 시기의 차이가 대안이다.",
    "C 상태 0−1의 발동률·복귀율·복귀 후 발동률 및 IV 통제 계수가 각각 0 대 비영, 양수 예상.",
    "시가에서 종가가 처음 2% 벗어난 뒤 5거래일 내 1% 안으로 복귀할 완전한 창을 요구한다. 복귀일 또는 이후 첫 세타 발동인지 확인한다. 발동 여부×100의 선형확률 회귀로 %p를 추정한다. 시가 IV, 전일 RV, 잔존일, 목표/프리미엄을 통제한다. 후자는 매개변수일 수 있다.",
    """
cyc=~bad['C']
def revert(g,i,w):
    d=abs(S.close.loc[g.date].values/spot[i]-1)
    j=first(d>=w,len(d))
    if j+5>=len(d):return [False,False,False]
    k=first(d[j+1:j+6]<=w/2,5)+j+1
    return [True,k<=j+5,k<=j+5 and k<=th[i]<last[i]]
ok,back,seq=np.array([revert(g,i,.02) for i,g in enumerate(G)]).T
test('08 발동 %p',100*hit,cyc)
test('08 IV 조정 %p',100*hit,cyc,[iv])
test('08 확장 조정 %p',100*hit,cyc,[iv,rv,tau,b.theta.values/prem])
test('08 복귀 %p',100*back[ok],cyc[ok])
test('08 복귀→발동 %p',100*seq,cyc)
# 결과 열람 후 추가한 시간 순서 진단
breach=np.array([first(abs(S.close.loc[g.date].values/spot[i]-1)>=.02,len(g)) for i,g in enumerate(G)])
for j in [cyc,~cyc]:
    print('2% 이탈 전 발동 / 전체 발동, 첫 익거래일 발동',sum(j&hit&(th<breach)),sum(j&hit),sum(j&(th==1)))
for w in [.01,.02,.03]:
    a,d,h=np.array([revert(g,i,w) for i,g in enumerate(G)]).T
    print(w,'기회, 조건부 복귀 차, 복귀 후 발동 건수',a.sum(),diff(d[a],cyc[a]),h.sum())
for j in [cyc,~cyc]:
    print('월물, 발동, IV, 복귀 기회, 복귀, 복귀→발동, 미발동 평균·최악 bp',j.sum(),hit[j].sum(),iv[j].mean(),(ok&j).sum(),(back&j).sum(),(seq&j).sum(),X[j&~hit].mean(),X[j&~hit].min())
fig(['발동','IV 조정','확장 조정','조건부 복귀','복귀→발동'],[v[1] for k,v in tests.items() if k.startswith('08')],'C 순환군 − 추세군 · %p')
""",
)
part(
    9,
    "C의 보완성 및 단일 사건 의존",
    "§4.4 표 7과 마지막 단락",
    "전체 우위가 2025년 10월 단일 월물(+9.87%p, 만기 −9.96% → 환매 −0.10%)에 전적으로 의존하였다.",
    "발동이 많아도 기대수익 시너지가 없을 수 있다. 느린 신호 탓인지 한 번의 유리한 시점 때문인지 분리한다.",
    "필터×세타 평균 교차차 및 OOO−OXO 평균은 각각 0 대 비영. 강한 보완성은 양수, 반복적 병용 우위는 개별 월물 제외에도 양수여야 한다.",
    "평균 bp의 2×2 교차차는 월물 고정효과를 제거한다. 동일한 방식으로 A·B도 병기한다. C의 모든 1개 제외 표본에서 CAGR 차를 재계산한다.",
    """
for m in 'ABC':
    y=x(m,'OXO')-x(m,'OXX')-T+X
    test('09 '+m+' 진입×세타 bp',y)
C=x('C','OXO'); full=x('C','OOO'); dc=full-C
test('09 C 병용 bp',dc)
loo=np.array([growth(np.delete(full,i),np.delete(cd,i))-growth(np.delete(C,i),np.delete(cd,i)) for i in range(N)])
print('C XOX 환매 수, 평균 증분 bp',(rgday['C']<last).sum(),(x('C','XOX')-X).mean())
print('병용 증분 CAGR, 제외 최저·최고, 음수 횟수',growth(full)-growth(C),loo.min(),loo.max(),(loo<0).sum())
u=(rgday['C']<th)&cyc
fig(t[u].strftime('%y-%m'),dc[u]/100,'C 국면 선행 사건 · OOO−OXO (%p)')
print(pd.Series(dc[u]/100,index=t[u]))
""",
)
part(
    10,
    "세타 청산과 잔여 위험",
    "§1.1, §4.5 그림 4, §6.1",
    "목표 시간가치를 조기 확정함으로써 기반 성과를 가장 안정적으로 끌어올렸다.",
    "조기 환매는 이후 감마·베가를 없앤다. 그러나 목표 달성은 IV 하락이나 현물 이동 때문일 수도 있고 익일 갭으로 이익이 사라질 수 있다.",
    "XXO−XXX 평균 0 대 비영(양 예상). 모든 환매가 목표 이익을 확보한다는 명제와 실제 평가이익이 순수 시간 경과로 설명된다는 가설도 확인한다.",
    "시가 IV·금리 고정 BS로 시간만 경과시킨 가격, 이어서 종가를 대입한 가격을 계산한다. 나머지는 IV와 모형·호가 오차다. 누적 평가이익과 익일 환매 이익을 구분하고 5거래일 전 잔여 감마 위험을 측정한다.",
    """
test('10 세타 bp',T-X)
ids=np.where(hit)[0]
decomp=[]; risk5=[]
for i,g in enumerate(G):
    def model(s,j):
        h=(E[i]-g.date[j]).days/365
        return greek(s,U[i],h,ic[i],rate[i],1)+greek(s,K[i],h,ip[i],rate[i],-1)
    k=last[i]-5; s=S.close[g.date[k]]
    risk5.append(.5*model(s,k)[2]*s*s/K[i])
    if not hit[i]:continue
    j=th[i]; daysheld=(g.date[j]-t[i]).days
    fixed=model(spot[i],j)[0]; moved=model(S.close[g.date[j]],j)[0]
    decomp.append(np.array([prem[i]-fixed,fixed-moved,moved-g.mark[j],g.mark[j]-g.fill[j+1],daysheld*g.theta[j]])*1e4/K[i])
d=np.array(decomp)
assert np.allclose(d[:,:4].sum(1),T[hit])
print('발동 수, 익일 목표 미달, CD 미달',len(ids),(T[hit]<d[:,4]).sum(),(T[hit]<0).sum())
print('중앙 신호 거래일, 평가 회수율',np.median(th[hit]),np.median(d[:,:3].sum(1)*K[hit]/1e4/prem[hit]))
print('상위 3개 개선 제외 평균 bp',np.sort(T-X)[:-3].mean())
print('평균 시간·현물·잔차·갭·목표 bp',d.mean(0))
print('최악7 XXX·XXO, 미발동 최악 bp',tail(X),tail(T),T[~hit].min())
print('만기 5일 전 1% 충격 감마손실 평균 bp 전량·잔존',np.mean(risk5),np.mean(np.array(risk5)*(th+1>last-5)))
print('세타 추가 CAGR 차이 %p')
display(pd.DataFrame({m:[growth(x(m,k+'O'))-growth(x(m,k+'X')) for k in ['XX','OX','XO','OO']] for m in 'ABC'},index=['XX','OX','XO','OO']))
fig(['시간','현물','잔차','익일 변화','실현'],[*d.mean(0)[:4],T[hit].mean()],'세타 발동 월물 · 환매 시점까지 평균 손익의 순차 분해 (bp)')
""",
)
part(
    11,
    "낙폭 방어와 정보 가치",
    "§1.2, §3.2, §4.5 표 10, 초록",
    "불리한 국면에서 포지션을 현금으로 대체하면 시장 노출 자체가 줄어들기 때문에 하방 방어력은 보편적으로 강화된다.",
    "무작위 휴식도 낙폭을 낮출 수 있으나 회복 월물을 건너뛰면 낙폭이 커질 수도 있다. 신호 빈도·지속성만으로 결과가 결정된다면 정렬을 바꿔도 같아야 한다.",
    "휴식 시점이 교환 가능하다는 귀무 대 실제 시점의 추가 방어. 모든 배열에서 MDD가 개선된다는 강한 주장은 반례를 찾는다.",
    "청산과 수익률을 고정하고 차단열을 132회 월 단위로 회전한다. 차단 수와 원형 연속성은 같다. 같은 회전량을 12쌍에 적용해 공동 빈도를 센다. B−C 소르티노 차이는 짝지은 블록으로 추정한다.",
    """
rows=[]; shifts=[]; sc={}
for m,z in bad.items():
    rotate=np.array([np.roll(~z,i) for i in range(1,N)])
    for k in ['XX','OX','XO','OO']:
        y=x(m,'X'+k); h=x(m,'O'+k)
        assert np.allclose(h,y*(~z))
        dm=dd(h)-dd(y); null=dd(rotate*y)-dd(y)
        shifts.append(null)
        sc[m,k]=sort(h[idx])-sort(y[idx])
        rows.append([m+k,dm,sort(h)-sort(y),np.median(null),null.min(),(1+(null>=dm-1e-9).sum())/133])
show(rows,'모형+청산 ΔMDDp ΔSortino 이동중앙p 이동최소p 상위비율')
joint=(np.array(shifts)>0).sum(0)
cross=sc['B','OX']-sc['C','OX']
print('회전 후 12쌍 동시 개선 빈도',np.mean(joint==12),'B−C 95% 구간 및 유효 수',np.nanquantile(cross,[.025,.975]),np.isfinite(cross).sum())
fig([a[0] for a in rows],[a[1]-a[3] for a in rows],'실제 MDD 개선폭 − 회전 대조 중앙값 (%p)')
""",
)
part(
    12,
    "빈도·체결 비용과 모수 민감도",
    "§5.1 표 11, §6.2 표 13, 부록 A",
    "옵션 편도당 1틱~2틱의 호가 스프레드 비용을 부과할 경우 A OXO는 매매 빈도가 낮아 CAGR 하락 폭이 제한적",
    "거래 다리 수가 적으면 비용이 작지만 가격별 틱과 원금도 영향을 준다. 대체 시가와 모수 선택이 실현 가능성을 과장할 수 있다.",
    "B−A 주기당 비용 차이 0 대 비영(양 예상). 실계좌의 비용 후 CD 초과 여부는 별도 가설이다.",
    "가격 10pt 미만 0.01pt, 이상 0.05pt로 양쪽 진입과 조기 환매에 부과한다. 대체 시가는 원 엔진의 종가·평가가 순으로 복원하고 환매 총액과 대조한다. 모수는 원 연구 민감도 표도 대조한다.",
    """
def tick(p):return np.where(p<10,.01,.05)
def fee(m,k):
    l=leg(m,k); buy=l.event.isin(['theta','regime','both']).values
    c=opt(l.end,E,'C',U).open.to_numpy().copy()
    p=opt(l.end,E,'P',K).open.to_numpy().copy()
    total=prem-x(m,k)*K/1e4
    missing=buy&(~(c>0)|~(p>0))
    for i in np.where(missing)[0]:
        for arr,cp,st,entry in [(c,'C',U,b.call),(p,'P',K,b.put)]:
            if arr[i]>0:continue
            dates=G[i].date
            o=opt(dates,[E[i]]*len(dates),cp,[st[i]]*len(dates))
            marks=engine._marks(o,entry.iloc[i])[0]
            if l.end.iloc[i]==E[i]:
                marks[-1]=max(0,end[i]-U[i]) if cp=='C' else max(0,K[i]-end[i])
            j=dates[dates==l.end.iloc[i]].index[0]
            arr[i]=o.close.iloc[j] if np.isfinite(o.close.iloc[j]) else marks[j]
    assert np.allclose((c+p)[buy],total[buy])
    return ((tick(b.call)+tick(b.put))*l.entered.values+(tick(c)+tick(p))*buy)/K*1e4
rows=[];fees={}
for m,k in [('A','OXO'),('B','XOX'),('C','OXO'),('A','XXX')]:
    y=x(m,k); cost=fee(m,k);fees[m+k]=cost
    l=leg(m,k)
    rows.append([m+k,l.entered.sum(),(l.event.isin(['theta','regime','both'])).sum(),l.alt.sum(),cost.mean(),*[growth(y-j*cost) for j in range(3)]])
show(rows,'전략 진입 환매 대체다리 평균bp CAGR0 CAGR1 CAGR2')
test('12 비용차 bp',fees['BXOX']-fees['AOXO'])
print('대체 월물 공통 제외 B−SL bp',(B-SL)[~t.isin(L.loc[L.alt>0,'roll'])].mean())
print('2틱 후 B−XXX Sortino 차 90% 구간',np.nanquantile(sort((B-2*fees['BXOX'])[idx])-sort((X-2*fees['AXXX'])[idx]),[.05,.95]))
net=T-2*fee('A','XXO')
print('2틱 매칭군 하방 동등 이상 비율',(tail(masks[near]*net)>=tail(keep*net)).mean())
sens=pd.read_csv(next((v/'results/side_rg2x2/tables').glob('tab_rg_12_*.csv')))
display(sens.loc[(sens.국면=='HL-MS')&sens.칸.str.contains('언와인드만'),['변형','되산 주기','Sortino(칸)','p(무작위 국면)']])
fig([a[0] for a in rows],[a[5]-a[7] for a in rows],'편도 2틱이 연복리수익률에 미친 비용 (%p)')
""",
)
md("""## 검정 전체의 불확실성
기본·장기 열은 각각 짧은 블록과 두 배 블록의 95% 구간이다. H008 복귀는 조건을 충족한 월물 순서로 재표집한다. 중심화 검정과 비대칭 백분위 구간의 경계가 일치하지 않을 수 있다. 순위와 사례 분석은 확증 검정 수에 포함하지 않았다.""")
code("""
tab=pd.DataFrame.from_dict(tests,orient='index',columns=['n','추정','기본L','기본U','장기L','장기U','p'])
order=tab.p.sort_values()
tab['Holm']=(order*np.arange(len(tab),0,-1)).cummax().clip(upper=1)
print(len(tab),'개 중 보정 후 5% 통과',tab.index[tab.Holm<.05].tolist())
display(tab)
""")
md("""## 추가 연구 가설과 종합 판정

**초기 가격 재평가 가설**　순환군의 발동 우위는 큰 이탈 후 복귀보다 진입 직후 스프레드 축소나 IV 하락에서 생길 수 있다. 사후에 발견한 가설이다. 신규 표본에서 첫 두 거래일의 중간호가 기준 시가 대비 IV 변화, 조기 발동 및 이후 최초 발동을 분리하고 같은 만기·스큐와 호가 폭에서 C 계수가 얼마나 줄어드는지 검정한다. 첫 이틀의 무발동자만 비교하면 생존 선택이 생기므로 진입 월물 전체에 대한 누적 발생률도 보고한다.

**유동성 경로 가설**　B의 손절 대비 차이가 거래량 유보와 시가 대체에 민감하다. 거래 중단·무거래를 결과에서 지우지 않고 다음 거래 가능 시점까지 보유한 손익과 비교한다. 새 기간을 열기 전에 경쟁 규칙, 손실 지표, 비용, 최소 효과 및 표본 크기를 고정한다.

### 최종 판정표
행마다 판정 대상의 범위를 한정했다. bp는 별도 표시가 없으면 전체 주기당 CD 초과수익 기준이다. 권고는 v3.0에 대한 제안이며 문서는 변경하지 않았다.

|기존 주장|검정 방법|주요 검정 결과|경제적 효과의 크기|경쟁 가설의 설명 가능성|최종 판정|보고서 수정 권고|
|---|---|---|---|---|---|---|
|02 진입 델타 근사 중립|시가 BS 역산|73%가 기준 이내|평균 +0.021|스큐·격자|조건부 지지|잔여 방향 노출 병기|
|02 변동성 보상 수취|IV−RV 블록 비교|구간에 0 포함|+0.14%p|방향 점프|판단 유보|보상은 전략 동기로 한정|
|03 고변동 위험·수취 동반 상승|중첩 이탈·월물 분해|A·B 이탈 +15.24·20.48%p|수취 +148·214bp|공통 위험 충격|조건부 지지|일별·월물 분모 분리|
|03 헤지 수요·효율적 가격 반영|순액 동등성 점검|±10bp 이내 미확인|A −25.84, B −6.27bp|위험보상·호가|판단 유보|효율성 단정 삭제|
|04 A 군집과 후행 환매|미래 RV·사건창|11건 모두 상대 열위|RV +8.55%p, 병용 −5.83bp|창 중첩·조건부 선택|조건부 지지|손실과 기회비용 구별|
|04 선행 환매가 손실만 확정|건별 CD 대조|11건 중 6건 이익|최대 +82.47bp|이익 조기 실현|기각|절대 손실 표현 수정|
|05 A 저노출·분모 민감성|일별 평가·재표집|503/3999 비율 미정의|MDD −0.15→−3.81%|희소 손실|지지|표본 위험과 운용 위험 구별|
|05 A 독립 선별력|위험 매칭|2틱 후 대조군 7% 동등 이상|평균 +6.85bp|중복·저노출|판단 유보|예측 위험 매칭 재검증|
|06 B 급변 방어|충격일·극단 기여|상위 3건 88.5%|+39.74bp|급등 집중|조건부 지지|가장 빠르다는 단정 완화|
|06 B 고유 예측력|동일 기준 SL-b|거래량 조건에 따라 반전|+8.78→−11.92bp|단순 손절|판단 유보|유보 규칙 명시|
|07 B 차단이 방어 기회 제거|재전환 분해|22건이 95.5%|교차차 −37.96bp|사건 집중|조건부 지지|기여와 프리미엄 원인 분리|
|07 B 세타의 잔여 수익 포기|무지급군 분해|무지급군 합 −23.25%p|전체 −10.12bp|사후 집단|조건부 지지|지급군 편익 병기|
|08 C의 발동 선별|선형확률 회귀|IV 조정 Holm 0.226|+21.93→+20.74%p|초기 재평가|조건부 지지|표본 관계로 한정|
|08 2% 이탈 후 복귀가 주된 발동 경로|종가 사건 순서|3/89건만 해당|조건부 복귀 −11.17%p|이탈 전 발동|기각|이 정의와 장중 복귀 구별|
|09 C 수익 시너지|월물 이중차분|구간이 0 포함|−7.59bp|중복 방어|판단 유보|발동률과 수익 구별|
|09 C 병용의 단일 사건 의존|133회 한 건 제외|한 번만 역전|CAGR +0.76→−0.22%p|희귀 위기 방어|지지|해당 월물 명시 유지|
|10 세타의 꼬리위험 축소|감마 대용·최악 7건|평균 증분 구간 넓음|최악 평균 −1347→−698bp|사건 집중|조건부 지지|감마 귀속 유보|
|10 신호 즉시 목표 확정|익일 환매 대조|9건 미달, 5건 CD 하회|평균 갭 −11.26bp|야간 재평가|기각|익일 시가 규칙으로 수정|
|11 노출 축소가 항상 MDD 개선|차단열 회전|실제 12/12, 반례 존재|회전 최저 −6.77%p|회복월 누락|기각|표본 사실로 한정|
|11 모형별 필터 가치 분기|B−C 짝지은 비교|소르티노 상승 7/12|차이 −1.076|시점·신호 빈도|조건부 지지|인과 입증 표현 완화|
|12 저빈도 A의 낮은 가정 비용|다리별 틱|B 비용이 더 큼|1틱 +0.72bp 차|틱·원금 차이|지지|비용 가정 병기|
|12 실계좌 초과성과|비용·대체가 민감도|호가·마진 미관측|2틱 B CAGR 3.73%|체결 제약|판단 유보|실제 계좌 재생 후 판단|
""")
out = pathlib.Path("outputs/economic_mechanism_validation.ipynb")
try:
    NotebookClient(book, timeout=240, kernel_name="python3", record_timing=False).execute(
        cwd=str(out.parent.resolve())
    )
finally:
    with open("runs/R003/check.txt", "w", encoding="utf8") as f:
        for c in book.cells:
            for o in c.get("outputs", []):
                print(o.get("text", o.get("data", {}).get("text/plain", "")), file=f)
nb.validate(book)
nb.write(book, out)
