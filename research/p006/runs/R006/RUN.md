# P006/R006 · 동일 순델타의 롤업과 부분 환매

2026-12-30 · [설계 v0.2](../../DESIGN.md) 실험 B · [계획](PLAN.md) · [결과](REPORT.md) · [검증](../../reviews/R006.md) · H002 보조 / C016~C018

## 실행 환경과 재현

Windows PowerShell, Python 3.12.10, NumPy 2.5.4, pandas 3.1.1, scipy 1.18.1, pyarrow 24.0.0, matplotlib 3.11.2, 맑은 고딕. 작업 위치는 P006_OTM_Covered_Call이다. Git HEAD가 없는 미커밋 작업본으로, 코드 및 산출물 지문 (로컬 자료), 입력 지문 (로컬 자료), 대사 입력 (로컬 자료)을 보존했다. V/는 아래 $v 기준이다.

~~~powershell
$v="$env:VOL_FORECAST_ROOT"
$python=Join-Path $v ".venv/Scripts/python.exe"
& $python -B -m src.r006 runs/R006 --small
& $python -B -m src.r006 runs/R006
& $python -B -m src.r006_paths runs/R006
& $python -B -m src.r006_compare runs/R006
& $python -B -m src.verify_r006 "$v" runs/R006 | Set-Content -Encoding utf8 -LiteralPath runs/R006/verify.txt
& $python -B -m src.r006_plot runs/R006
& $python -B -m unittest discover -s tests -p test_r006.py -v 2>&1 | Tee-Object -FilePath runs/R006/tests.txt
~~~

첫 조기 주문을 소규모 검산하고 전체를 실행했다. 최종 명령 정상 종료. 주계산·별도 검산·도표를 두 번 실행한 CSV 17개와 PNG 1개의 SHA256이 일치했다. [8개 테스트](tests.txt) · [대사 로그](verify.txt). 초기 시험은 지연 2026-04-16의 양쪽 결측까지 0으로 비교해 실패했다. 결측 위치 일치와 평가 가능한 날의 차이 0을 나눠 검증했다. NAV를 보간하거나 수익률을 바꾸지 않았다.

## 시점과 입력

1. [R001](../R001/RUN.md) orders에서 기존·신규 계약별 거래 및 IV 기준을 확인한다. [R002](../R002/RUN.md) daily, cycles에서 5% 전량의 일별 TR 현물가치와 직전 CD91의 실제 경과일 누적계정을 받는다. [R003](../R003/RUN.md) panel의 가격·IV·잔존일·선도 비율을 재사용한다. [R005](../R005/RUN.md) cycles와 scenario_cycles에서 시점별 주문, 만기 결제, 비용별 공통 원장을 받는다. 입력 CSV 6개와 R003 평가함수의 기존 지문을 대조한다. 새 표본은 사용하지 않았다.
2. 한국 거래일 base는 직전 만기, entry는 다음 거래일, signal은 최초 5% 두 행사가 평균 도달, order_date는 E=t+1 또는 L=t+3, expiry는 같은 월물 만기다. 신호일 매칭은 그날의 위험만 비교한다. signal 수량을 미리 정하는 정책은 이후 주문일의 기존 두 종목 거래만 확인한다. order_date 매칭은 해당 종가의 가격과 그릭스를 함께 쓰는 사후 진단이다. 현물 TR은 공통 보유한다.
3. 기초 자본 W, 가격지수 S₀에서 최초 수량은 각 u=W/(2S₀)이다. 편도 비용은 종목별 거래수량 × S × 0.0001이다. 환매는 두 종목에 (1−f)u, 롤업은 네 종목에 u씩 적용한다. 거래일 이후 부족 현금을 포함한 계정에 직전 CD91을 같은 방식으로 적용한다. 만기는 내재가치로 현금 결제하고 추가 거래비용은 없다.
4. R003의 행사가별 Black 모형을 재평가한다. z는 할인 선도/지수, 만기는 실제 달력일/365다. 현물 S 충격에 z와 IV를 고정한다. 다음 거래일 복합충격은 지수 0.98S, IV+0.03, 잔존기간 비율로 거듭제곱한 z를 쓴다. 만기일에는 그릭스를 산출하지 않는다. 유효성 부족 시 결측이다. 주문 후 고정 수량만 매일 재평가한다.
5. 주문 전 공통 NAV에서 출발한 이후 경로를 비교한다. 지수 +2% 이상 및 −2% 이하 구간은 주문일 다음부터 만기 전까지다. 결측일은 일별 지표에서만 공통 관측 여부에 따라 걸러낸다. 신호부터 만기까지 종가 손실과 고점 기준 MDD를 구분한다. 만기 성과는 전 월물에 남긴다.

## 파일 읽기

| 파일 | 키와 내용 |
|---|---|
| cycles (로컬 자료) | stage, base로 268행. H는 전량 유지, roll·buy는 정확 매칭, roll5는 R005 원정책, prior는 신호일 수량, half는 50% 환매다. 수익률은 소수다. executed·ret·capital·nav_end와 pay_final 등 원래 열은 R005 기준이고 R006의 공통 변경 여부는 matched다. |
| unit_risk (로컬 자료) · [exposures](exposures.csv) · [요약](exposure_summary.csv) | 2,599개 날짜별 기초 그릭스, 예약 25개 × 2시점 × 2관측일. valid 행만 동일 델타 비교다. keep은 잔존비율, E는 %, G는 지수 1%당 델타 변화 %p, vega_bp는 IV +1%p당 손익이다. stress_bp는 손실이 양수이고 up·dn은 이익이 양수다. |
| paths (로컬 자료) · events (로컬 자료) · [outcomes](outcomes.csv) | 536개 stage·base·date, 45개 시점별 사건, 조건별 요약. nav는 월초 1, gap_bp는 월초 대비 롤업−환매, maxloss는 주문 직전 NAV 대비 양의 손실률이다. roundtrip은 주문일에 장벽 이상이었고 만기에 장벽 미만인 경우다. |
| [path_age](path_age.csv) · [path_move](path_move.csv) | 주문 경과 거래일 및 지수 변동 구간. 공통 그릭스와 공통 NAV의 분모가 다르다. |
| [policy](policy.csv) · [tail](tail.csv) | 134개 6정책 × 2시점 성과, 전략별 최악 5%의 6개와 일곱 번째 0.7 가중치. U·D·ES·CAGR과 월물 만기 MDD는 %다. |
| scenario_cycles (로컬 자료) · [sensitivity](sensitivity.csv) | 조기·지연 × 8조건 × 134개. fee_bp 0·1·2·5, clean은 주문일 가격 경고 회피, min100은 추가로 각 계약 거래량 100 이상, zero는 z=1, ex6는 모든 선정 행사를 제외한 선도다. 변경 불가 시 전량 유지다. |
| [bootstrap](bootstrap.csv) · [influence](influence.csv) | NumPy default_rng 시드 6006, 3·6·12개월 원형 블록 각 5,000회. 동일 월물 인덱스로 수익·노출·조건을 함께 뽑아 비율 재산출. 2.5·97.5 백분위, 무효 횟수 분리. 영향도는 매칭 월물 또는 만기 연도를 하나씩 뺀 보조 결과다. |
| [crossings](crossings.csv) · [terminal](terminal.csv) · [그림](risk.png) | 사후 설명용 손익 교차점과 주문가 대비 −4~+8%의 가상 만기 가격 121개. 각 행사가에서 꺾이는 손익을 선형 구간별로 풀었다. 그림은 조기 −4~+6% 범위다. |

## 범위와 변경

[R005](../R005/REPORT.md)를 본 뒤 사용자가 요청한 시점 내 비교다. 계획한 진단에 만기 가격별 두 교차점과 완전 관측 상승 구간을 사후 설명으로 추가했다. 보조 roundtrip 집계는 주문일 기준 하락과 기존 장벽 하향 복귀를 구분하도록 수정 후 재계산했다. 주된 되돌림은 만기 지수 < 주문 지수로 유지했다. 기존 실행과 가설 판정에는 변경이 없다. 실호가가 확보되면 수량 확정 시각과 동시 체결 가능성이 C016~C018의 운용 해석을 바꾸는지 확인할 수 있다.
