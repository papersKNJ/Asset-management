# P006/R008 · 순감마 조건부 예측력

2026-12-30 · [설계 v0.2](../../DESIGN.md) 실험 B · [추가 설계](PLAN.md) · [보충 대조](NOTES.md) · [보고서](REPORT.md) · [검증](../../reviews/R008.md) · H005 / C022~C024

## 재현

작업 폴더는 P006_OTM_Covered_Call이다. Windows PowerShell, Python 3.12.10, NumPy 2.5.4, pandas 3.1.1, scipy 1.18.1, matplotlib 3.11.2, 맑은 고딕. Git HEAD가 없는 미커밋 작업본이다. 입력 (로컬 자료) · 검산 입력 (로컬 자료) · 코드·산출물 (로컬 자료)

~~~powershell
$v="$env:VOL_FORECAST_ROOT"
$python=Join-Path $v ".venv/Scripts/python.exe"
& $python -B -m src.r008 runs/R008 --small
& $python -B -m src.r008 runs/R008
& $python -B -m src.r008_eval runs/R008
& $python -B -m src.r008_boot runs/R008
& $python -B -m src.verify_r008 runs/R008 | Set-Content -Encoding utf8 -LiteralPath runs/R008/verify.txt
& $python -B -m src.r008_plot runs/R008
& $python -B -m unittest discover -s tests -p test_r008.py -v 2>&1 | Tee-Object -FilePath runs/R008/tests.txt
~~~

첫 예측 신호를 검산한 뒤 전체를 실행했다. 모두 정상 종료했다. CSV 11개와 PNG 1개를 두 번 만들어 SHA256이 일치했다. [시험](tests.txt) · [대사 로그](verify.txt)

## 입력과 구현

[R007](../R007/RUN.md) cycles의 원장 열만 읽는다. scenario_cycles는 비용별 Y 대사, gamma_sensitivity는 중앙값 규칙과 기여 제외 대사에 썼다. 신호일은 한국 거래일 t, 주문일은 E=t+1 또는 L=t+3이다. 기초 자본 W, 가격지수 S₀에서 5% 두 콜을 각각 W/(2S₀)만큼 매도하고 기존 두 행사 평균 최초 도달에 판단한다. 롤업은 최초 지정 8% 콜로 전량 교체하고 부분 환매는 t의 신규 평균 델타/기존 평균 델타만큼 남긴다. 실제 거래는 양의 종가와 일 거래량이 필요하다. 비용·TR·CD91·만기 내재가치 회계는 R007 그대로다. 승패 Y>0과 비용 후 손익 차이 Y의 단위 bp를 구분했다. 독립 검산은 R003 panel의 기존 그릭스와 R006 cycles의 P₅·P₈ 및 수량·결제에서 다시 출발했다.

v는 기존 연율 IV(%) × √(잔존 달력일/365), D는 변경 전 순델타(%), G는 부호 있는 표준화 순감마다. 근사식 P = −φ(Φ⁻¹(1−D/100)) / (v/100)는 두 입력에서만 계산한다. 시점마다 직전까지 만기가 끝난 공통 체결·비동률을 추가한다. 첫 8건은 부분 환매, 이후 과거 모표준편차로 표준화한다. 같은 기준으로 판단일 입력을 변환한다. 2022-07-28의 첫 예측은 v=17.4×√(14/365)=3.407743%, D=45.3018%, G=−11.5769, P=−11.6257이다. 조기 승률은 B 0.27664, G 0.25599였고 Y는 +70.01965bp였다.

| 모형 | 승률과 손익의 공통 입력 |
|---|---|
| B | v와 D |
| G | B와 신호일 순감마 |
| R | B와 상수·v·D로 설명되지 않은 순감마 |
| P | B와 근사식 |
| N | P 모형과 상수·v·D·근사식으로 설명되지 않은 순감마 |

각 학습창의 최소제곱 계수로 해당 창의 과거 행과 현재 신호의 잔차를 계산한다. 승률은 로그손실 합에 절편의 가상 1승·1패, 기울기 제곱합 × n/8을 더한다. 손익 예측은 평균 제곱오차에 기울기 제곱합을 더한다. n은 과거 학습 건수다. 두 모형 모두 사전 규제를 고정했다. p는 승률, y_ 접두사는 예상 Y다. 승률 0.5 초과 또는 예상 손익 0 초과일 때만 각 규칙에서 롤업한다. 주문 실패 시 원포지션을 유지한다.

## 산출물

| 경로 | 키와 해석 |
|---|---|
| cycles (로컬 자료) · [decisions](decisions.csv) | stage·base 기준 268행과 주문 후보 50행. n_train은 과거 학습수, forecast는 발행, test는 채점이다. raw_gate와 proxy_gate는 각 과거 중앙값 이하이면 롤업하는 R007 탐색 규칙이다. 직전 창에서 추정한 잔차와 계수를 남겼다. |
| [scores](scores.csv) · [comparison](comparison.csv) | 채점 가능한 월물에서 승률·손익 예측 지표와 모형 차이. B_G는 기준 B와 확장 G다. 오차는 앞−뒤, AUC·적중·수익은 뒤−앞으로 양수가 개선이다. p_calendar_bp와 y_calendar_bp는 각각 승률 및 손익 선택의 134개 평균 차이다. |
| [performance](performance.csv) | 전체 134개 정책별 U·D·ES95·만기 MDD·CAGR(%), 환매·롤업의 기준 대비 bp. roll_p_G는 G 모형의 승률, roll_y_G는 G 모형의 금액을 사용하는 선택이다. |
| [projection](projection.csv) · [partial](partial.csv) | 순차 평가에서 근사식의 감마 재현 정도, 창별 적합도·잔차. partial은 사후에 각 표본에서 입력과 결과를 같은 통제변수로 회귀해 잔차끼리 계산한 상관이다. |
| [top_effect](top_effect.csv) · [top_decisions](top_decisions.csv) | aug22·oct25·both는 상위 1개씩과 둘 다의 영향이다. fixed는 예측 고정, refit은 이후 학습에서도 제외한다. omitted는 희망 행동을 양쪽 모두 환매로 고정해 상대 기여 0이다. 미리 산출한 가상 점수가 있어도 채점하지 않는다. raw_bp 등은 중앙값 규칙−일률적 환매다. |
| [sensitivity](sensitivity.csv) | 학습량·규제배율·거래비용, 만기별·연도별 제외 후 재학습한다. 비용 변화는 양쪽의 주문비용 만기 가치 차이를 적용했다. 고정 달력 134개 기준이다. |
| [bootstrap](bootstrap.csv) · [그림](gamma.png) | 시드 6008, 3·6·12개월 원형 이동블록 각 5,000회. 같은 월물 선택 횟수를 양쪽 모형에 적용해 오차, AUC, 적중률, 정책 차이를 다시 구했다. invalid는 해당 측정이 불가능한 반복이다. |

원래 연구의 사용 표본·가설은 보존했다. 원감마와 근사 감마의 직접 교체 P_G를 사후 대조로 추가했다. 실체결, 공시 수정 및 새 표본 검증은 수행하지 않았다.
