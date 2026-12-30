# P006/R005 · 5%에서 8%로 조기·지연 롤업

2026-12-30 · [설계 v0.2](../../DESIGN.md) 실험 B · [비교 계획](PLAN.md) · [분석 보고서](REPORT.md) · [검증](../../reviews/R005.md) · H002·H003 / C013~C015

## 재현

작업 폴더는 P006_OTM_Covered_Call이다. Windows, Python 3.12.10, NumPy 2.5.4, pandas 3.1.1, pyarrow 24.0.0, matplotlib 3.11.2, 맑은 고딕. Git HEAD가 없는 미커밋 작업본이다. 코드·결과 지문 (로컬 자료) · 입력 지문 (로컬 자료) · 추가 검산 자료 (로컬 자료). V는 아래 $v다.

~~~powershell
$v="$env:VOL_FORECAST_ROOT"
$python=Join-Path $v ".venv/Scripts/python.exe"
& $python -B -m src.r005 runs/R005 --small
& $python -B -m src.r005 runs/R005
& $python -B -m src.r005_compare runs/R005
& $python -B -m src.verify_r005 "$v" runs/R005 | Set-Content -Encoding utf8 -LiteralPath runs/R005/verify.txt
& $python -B -m src.r005_plot runs/R005
& $python -B -m unittest discover -s tests -p test_r005.py -v 2>&1 | Tee-Object -FilePath runs/R005/tests.txt
~~~

첫 교체 월물 검산 후 전체 실행했다. 모두 정상 종료했다. [8건 테스트](tests.txt)와 [현금 원장 대사](verify.txt)를 통과했다. CSV 18개와 PNG 1개의 재실행 SHA256이 모두 일치했다. 초기 그림의 마이너스 글꼴 문제를 수정하고 확인했다.

## 시계와 원장

- [R001](../R001/RUN.md) legs·events·orders·price_flags, [R002](../R002/RUN.md) cycles·daily·neighbors, [R004](../R004/MATCH.md) scenarios와 매칭 코드의 지문을 확인했다. 기준일 base부터 다음 거래일 entry, 동일 만기 expiry까지 한국 거래일로 정렬한다. 월물 중복을 허용하지 않는다. 확인용 원장은 V/data/interim의 k200_ohlc, aux_index, rates와 R001 계약별 종가·거래량에서 다시 계산했다.
- 전월 만기 지수 S₀와 자본 W로 한 콜 수량 u=W/(2S₀)를 고정한다. 승수 반영 후 소수 수량이다. 현물 가치는 W×TRₜ/TR₀이다. t는 진입일 포함 만기 전 최초 평균 행사가 종가 도달일이다. E와 L은 t+1과 t+3에 각각 한 번만 주문하며 늦은 도달은 둘 다 유지한다. 지연 시점의 거래 가능 여부를 조기 정책의 입력으로 삼지 않는다.
- R001의 all_ok는 기존 두 종목과 신규 두 종목이 해당 날짜에 양의 거래량과 종가를 모두 보유한 경우다. IV 보완은 필요 없다. 가격 경고는 기본 모의 거래를 취소하지 않는다. 5% 진입은 모두 성공했고 교체 시 8%의 최초 선정 조건과 해당 주문일의 거래 가능성을 쓴다. 8%를 최초부터 매도할 수 있었는지는 보조 조건이다.
- 지수 S₁에서 진입하고 Sᵣ에서 교체한다. c는 편도 비용 소수다. 진입 비용은 2u c S₁, 교체 비용은 4u c Sᵣ다. 계약별 환매·매도를 각각 한 번씩 반영했다. 지수 명목으로 정한 비용은 실제 스프레드 추정치가 아니다. 만기 결제에는 별도 시장 주문을 부과하지 않는다.
- 기존 콜 평균 환매 종가를 P₅, 신규 평균 매도 종가를 P₈이라 한다. 원래 포지션 대비 교체 순지출은 W×(P₅−P₈+2c Sᵣ)/S₀이다. B는 이 금액을 직전 공시 CD91로 실제 경과일/365씩 만기까지 불린 값이다. 마이너스 현금에도 기본은 같은 이율을 적용한다. fund100은 잔액이 음수인 기간의 차입에 연 100bp를 추가한다. 초기부터 마이너스 잔액이 생기는 정적 8%에도 적용했다.
- 만기 지수 S_T와 각 행사가 K를 이용한 결제액 절감은 u×Σᵢ min(max(S_T−K₅ᵢ,0),K₈ᵢ−K₅ᵢ)다. 월물 증분은 (절감액−B)/W다. 미체결이면 두 항 모두 0이다. 일별 검산에서는 실제 현금에 프리미엄과 거래비용을 더하고 빼며 그날의 미결제 콜 부채를 한 번 차감한다. 최초 자본 1,000에서 매 월물 말 잔액으로 다음 보유량을 산출한다. 중간 결측은 이월하지 않는다.
- 첫 교체는 2016-03-10 만기다. S₀=226.70, S_T=241.43, 계약 평균 결제 절감액은 2.68pt다. E와 L의 비용 전 순지출은 2.155pt와 1.250pt다. 3월 4일과 8일 지수 239.74, 238.44와 현금 배율을 반영한 H 대비 증분은 각각 21.0173bp, 60.9703bp다.

## 동일 D 매칭과 추론

X는 현물, H는 5% 전량, R은 후보 정책의 비용 후 단순수익률이다. D는 X<0인 월물에서 100×ΣR/ΣX, U는 X>0인 월물의 같은 비율이다. q★=(100−D_R)/(100−D_H)로 계산하고 D_H=100이거나 [0,1] 밖이면 비교를 비운다. 매칭 수익률 X+q★(H−X)를 월물마다 계산해 G=U_R−U★와 손실 ES95 차이를 구한다. ES는 5% 관측 질량에 부분 가중한다. 각 정책과 매칭 정책의 손실 순위는 따로 구한다.

[R004 계산 모듈](../../src/r004_match.py)로 같은 월물의 모든 수익을 원형 이동블록으로 함께 뽑는다. 길이별 시드 6004, 5,000회, 길이 6개월 및 보조 3·12개월, 끝을 134개에서 자른다. 매회 매칭·손실 순위·참여율을 다시 계산한다. 조건부 2.5·97.5백분위와 무효율을 보고한다. 실제 정책 D를 고정하지 않는다. 후보마다 사후 q★와 직전 36개로만 산출한 매도 비율을 분리한다. 최초 36개는 50%, 이후 추정 불가도 50%로 대체한다.

주검정은 H002 조기 G>0이다. 지연과 H003, 비용·경고·연도 제외는 보조 비교이며 다중검정 보정을 하지 않았다. 공동 교체 23개만 실행하는 가정과 유일한 하락 교체 월물 제외는 집계 후 추가한 영향 진단이다. 주거래·모집단 변경은 없다. 과거 표본을 재사용했고 새 검증 기간을 열지 않았다.

## 산출물

| 원표 | 단위와 키 |
|---|---|
| cycles (로컬 자료) · orders (로컬 자료) | 134×2 행 및 주문 50행. base, stage가 키다. ret, full5, saved, debit, roll_cost, net_add 등은 월초 자본 대비 소수다. buy_pt, sell_pt, net_debit_pt는 계약 평균 지수 포인트다. cash_after는 교체 직후 현금 비율로 미교체 시 만기 정산 직전이다. reason은 보유·거래 사유다. |
| [summary](summary.csv) · [comparison](comparison.csv) · [matched_cycles](matched_cycles.csv) | 정책별 성과 및 E·L별 매칭. q_pct는 매도 비율 %, G_pp는 %p, extra_es_bp는 bp다. up, down, es95는 매칭 정책이고 policy_ 접두사는 롤업이다. _36은 과거 추정, _match는 사후 매칭이다. |
| [attribution](attribution.csv) · [groups](groups.csv) · [joint_only](joint_only.csv) | 월물 134행과 교체 가능 유형별 기여, 양쪽 성공분에만 교체한 사후 모의. EL_bp는 조기−지연, LE_debit_bp는 지연−조기 순지출이다. 전체 평균 기여 분모는 134다. |
| [paired_intervals](paired_intervals.csv) · [timing_intervals](timing_intervals.csv) | 정책별 매칭, 직접 시점 차이의 재표집. n_down의 zero_pct는 하락 월물 교체가 한 건도 없는 재표본 비율이다. |
| scenario_cycles (로컬 자료) · [sensitivity](sensitivity.csv) | 10개 시나리오별 2×134개 월물과 집계. base와 fee0·2·5, neighbor·skip·common은 R004와 같다. clean은 여섯 가격차 통과, min100은 여기에 최소 거래량 100계약 추가, fund100은 차입 가산금리다. |
| [fees](fees.csv) · [influence](influence.csv) | 편도 명목 비용을 bp로 바꿔 G=0, G=3, H 대비 평균 증분=0인 값을 계산했다. G는 0.1bp 단위로 첫 교차 구간을 찾아 이분법으로 풀었다. 영향표는 옵션 순증분 극단 한 건과 만기 연도 등을 하나씩 제외한 결과다. |
| daily (로컬 자료) · [drawdown](drawdown.csv) · [post_signal](post_signal.csv) · [tails](tails.csv) | 최초일 포함 2,734행 NAV, 5개 정책 공통일 MDD, 최초 도달 31건×5개 정책 최대 관측 손실, 각 정책과 현물 꼬리 월물 합집합이다. |
| [rollup.png](rollup.png) | 상단은 paired_intervals, 하단은 attribution의 예약 25개를 만기 순으로 그렸다. |

C013은 매칭 성과, C014는 주문 가능성과 시점 기여, C015는 꼬리와 월중 손실이다. 체결 조건이 수정되면 이 세 주장을 다시 계산한다.
