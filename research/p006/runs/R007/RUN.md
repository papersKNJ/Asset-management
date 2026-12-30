# P006/R007 · 신호일 우열 예측

2026-12-30 · [추가 설계](PLAN.md) · [사후 점검](SECONDARY.md) · [결과](REPORT.md) · [검증](../../reviews/R007.md) · 설계 v0.2 실험 B 확장, H004 / C019~C021

## 환경과 명령

P006_OTM_Covered_Call 기준. Windows PowerShell, Python 3.12.10, NumPy 2.5.4, pandas 3.1.1, scipy 1.18.1, pyarrow 24.0.0, matplotlib 3.11.2, 맑은 고딕. Git HEAD가 없는 작업본이다. 실행 지문 (로컬 자료) · 기본 입력 (로컬 자료) · 검산 입력 (로컬 자료). V/는 아래 $v에 해당한다.

~~~powershell
$v="$env:VOL_FORECAST_ROOT"
$python=Join-Path $v ".venv/Scripts/python.exe"
& $python -B -m src.r007 runs/R007 --small
& $python -B -m src.r007 runs/R007
& $python -B -m src.r007_eval runs/R007
& $python -B -m src.r007_secondary runs/R007
& $python -B -m src.verify_r007 "$v" runs/R007 | Set-Content -Encoding utf8 -LiteralPath runs/R007/verify.txt
& $python -B -m src.r007_plot runs/R007
& $python -B -m unittest discover -s tests -p test_r007.py -v 2>&1 | Tee-Object -FilePath runs/R007/tests.txt
~~~

모두 정상 종료했다. 첫 사례 손검산 후 순차 예측을 실행했다. 전체 계산·대사·도표를 2회 실행해 CSV 12개와 PNG 1개의 SHA256이 모두 일치했다. [8개 시험](tests.txt) · [검산](verify.txt). 초기 소규모 실행 때 pandas의 asof 메서드와 열 이름이 충돌해 열을 명시적으로 지정했다. 첫 회귀 시험에서 이미 예측한 열까지 입력으로 전달해 열 중복으로 실패했고 시험의 입력을 원장까지만 읽도록 수정했다. 두 수정 후 재실행했다.

## 원장과 시계

- [R006](../R006/RUN.md)의 cycles, scenario_cycles, exposures, unit_risk 네 파일을 지문 확인 후 사용했다. 2015-08-13~2026-10-08 한국 거래일, 134개 월물, stage E·L은 t+1·t+3이다. 월초 자본 W, S₀에 대해 최초 두 콜의 수량은 각각 W/(2S₀)이다. 현물은 KOSPI 200 TR을 추적한다. 거래비용과 일별 직전 CD91 누적, 결제 또는 유지 방법은 R006과 같다.
- t는 진입일 이후 진입일을 포함해 가격지수 종가가 기존 두 행사가 평균 이상인 최초 거래일이다. 사전 선정 8%의 두 행사가가 있고 지연 주문까지 만기 전에 가능한지로 예약한다. t 종가의 네 계약 IV·동일 선도·신호일 수량만 확인한다. 기존 IV는 두 콜의 평균 %, dte는 잔존 달력일, delta는 현물가치 대비 순델타 %, gamma는 표준화 부호 있는 순감마다. 신규 IV나 감마는 보조 모형에 쓰인다. 수량은 f=신규 평균 델타/기존 평균 델타로 정하며 이 비율이 0~1에 들 때만 매도 잔존비율로 쓴다.
- H는 기존 전량 유지, roll과 buy는 R006의 roll5와 prior다. y는 10,000 × (roll−buy)로 양수면 롤업 우위다. 기존·신규 콜 평균 가격을 P₅·P₈, 평균 내재가치를 A₅·A₈, 편도 비용률을 c, 주문 지수를 S, 주문에서 만기까지 현금배수를 B라고 둔다. 양쪽 거래 가능 시 y = 10,000 × {B[P₈−fP₅−(1+f)cS] + fA₅−A₈}/S₀다. 한쪽 미체결이면 해당 정책은 H다. 실제로 양쪽 거래 가능 여부는 일치했다.
- 2016-03-03의 f 약 0.234176을 3월 4일 주문에 적용했다. S₀ 226.70, S 239.74, P₅ 2.53, P₈ 0.375, A₅ 2.68, A₈ 0, B 약 1.000268로 +16.78306bp다. 초기 8건의 선택은 환매다.
- 시점마다 이전 거래에서 만기가 끝난 공통 체결 비동률만 학습한다. 최초 여덟 건이 끝난 뒤 현재 시점 입력만으로 예측한다. 현재 주문일 데이터는 체결·성과 산출에만 쓴다. 지연 t+2 갱신도 수량은 t 그대로다. 입력을 갱신할 수 없으면 환매한다. OOS라는 새 독립 표본을 주장하지 않는다.

## 모형과 평가

신호 때마다 이전 자료로 평균·모표준편차를 구한다. 상수열은 0으로 둔다. 표준화한 과거 행렬 X와 반응 y로 기울기 (XᵀX+nλI)⁻¹Xᵀ(y−평균 y), 절편은 평균 y, λ=1이다. 예측값이 양수일 때만 롤업한다. 로지스틱은 1{y>0}을 대상으로 로그손실 합에 절편 가상 1승·1패와 n/8 × 기울기 제곱합을 더한다. 기준 확률은 (승수+1)/(n+2)다. 두 확률 규칙 모두 0.5 초과 시 롤업한다.

AUC는 순위합, Brier는 승패와 모형 확률 사이의 평균 제곱오차다. 실제 양쪽 거래가 가능한 비동률 예측만 채점한다. 134개 월물 성과에는 미선택·초기 학습·미체결·정보 부족을 모두 남긴다. 예측 시점의 수익과 점수를 고정한 채 시드 6007로 원형 3·6·12개월 블록 각 5,000회를 추출한다. 방향별 사례가 없는 반복에서 균형정확도는 결측으로 둔다. 연도나 월물 제외, 초기 학습량, 비용, 기울기 축소 강도 변경은 해당 시나리오마다 재학습한다. 추가 중앙값 점검은 [사후 기록](SECONDARY.md)에 방법과 선택 이력을 따로 남겼다.

| 파일 | 단위와 읽는 법 |
|---|---|
| cycles (로컬 자료) · [decisions](decisions.csv) | stage와 base로 268행, 그중 예약 50행. asof는 의사결정일, ready는 수량 확보, n_train은 과거 학습 건수, forecast는 예측 발행, test는 채점 가능이다. pred는 예상 bp, prob는 승률, chosen은 선택 정책의 소수 수익률이다. mean·sd·w·med 열은 해당 시점의 추정치다. 예측 미발행 때의 action은 사전 기본 행동이다. |
| [updated_L](updated_L.csv) | t+2에 기존 네 변수만 갱신한 134개 지연 대조군. 예측과 수량 결정을 분리한다. |
| [performance](performance.csv) · [scores](scores.csv) | 전체 월물과 예측 후 공통 거래 성과를 분리한다. mean은 과거 평균 부호, ridge는 주모형, base_prob와 logit은 승률, iv·dte·delta·gamma는 개별 회귀, plus는 IV 및 감마 차이 추가, iv_move는 내재 변동폭 3% 규칙, oracle은 사후 상한이다. tp는 롤업 선택 성공이다. |
| [groups](groups.csv) · [association](association.csv) | 과거 중앙값 기준의 그룹 및 예측 방향, 전체 거래에 대한 사후 상관이다. 전체 상관은 예측 입력에서 제외했다. |
| [sensitivity](sensitivity.csv) · scenario_cycles (로컬 자료) | 추가 가정과 제외 진단의 요약, 제외 진단을 뺀 월물별 재학습 결과다. 가격 경고나 특정 만기 거래를 제거한 진단도 월물을 유지한다. |
| [bootstrap](bootstrap.csv) | 선택−환매와 선택−롤업의 bp 차이, 분류 점수 차이, 유효·무효 재추출 횟수. |
| [median_rules](median_rules.csv) · [gamma_sensitivity](gamma_sensitivity.csv) | 보조 16개 방향의 개별·동시 범위, 순감마 기준 변경, 손익 집중도와 재학습 영향. |
| [그림](choices.png) | 두 시점 각각 16개 예측의 실제 만기 차이. 2026년 5월물의 조기 미체결을 표시했다. |

이번 연구는 R006을 본 후 진행한 H004의 탐색이다. 주모형은 바꾸지 않았다. 사후 감마 기준의 방향, 2026년 1월 가격 경고, 신호일의 과거 범위 이탈을 따로 점검했다. 이전 실행·기초 자료와 H002의 주비교는 유지한다.
