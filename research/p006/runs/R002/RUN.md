# P006/R002 · 고정 OTM 전량 매도

2026-12-30 · [결과](REPORT.md) · [사전 비교](PLAN.md) · [검증](../../reviews/R002.md) · 설계 v0.2 §3~6 · C004~C006 · H001 중 참여율만 탐색

## 실행
작업 폴더는 P006_OTM_Covered_Call이다. Python 3.12.10, pandas 3.1.1, NumPy 2.5.4, pyarrow 24.0.0, matplotlib 3.11.2, 맑은 고딕. Git HEAD 없음, 프로젝트 미커밋. 코드·결과 SHA256 (로컬 자료) · 입력 SHA256 (로컬 자료). V는 아래 $v다.

~~~powershell
$v="$env:VOL_FORECAST_ROOT"
$python=Join-Path $v ".venv/Scripts/python.exe"
& $python -B -m src.r002 "$v" runs/R002 --small
& $python -B -m src.r002 "$v" runs/R002
& $python -B -m src.r002_sensitivity "$v" runs/R002
& $python -B -m src.verify_r002 "$v" runs/R002 | Tee-Object -FilePath runs/R002/verify.txt
& $python -B -m unittest discover -s tests -p 'test_r002.py' -v 2>&1 | Tee-Object -FilePath runs/R002/tests.txt
& $python -B -m src.r002_chart runs/R002
~~~

첫 월물 검산 후 전체 실행. 전 명령 정상 종료, [8건 테스트 통과](tests.txt). 18개 CSV 재실행 해시 일치. 데이터프레임 날짜 열 출력 시 소수점 반올림 경고가 있어 출력문에서 반올림을 제거했다. 가격 경고로 월물을 제외한 시도는 없다.

## 입력과 원장
- R001의 entries, legs와 price_flags를 읽고 기존 해시, 기준일 지수, 경고 집합을 대사했다. V/data/interim의 k200_ohlc, aux_index의 코스피 200 TR, rates의 CD(91일)를 사용했다. 추가 시세 대조와 검증의 k200_options 해시는 R001 입력 (로컬 자료)과 같다. 검증기에서 V/data/raw/idx__drvprod_dd_trd의 만기 원시 TR도 대조했다. [검증 로그](verify.txt) 첫 해시는 날짜순 파일명과 각 파일의 이진 SHA256을 이은 값에 SHA256을 취했다.
- 거래일은 한국 거래일이다. t₀는 기준일, t₁은 다음 거래일, T는 다음 월물 최종거래일이다. S는 가격지수, A는 TR, K₁과 K₂는 t₀에 선정된 상장 행사가다. B는 월초 자본, 명목 수량은 각 B/(2S₀)이다. 매도일 종가의 단순 평균 P는 호가 중간값과 구별한다. F = 0.0001 × S₁, G는 t₁ 이후부터 T까지 전 거래일 기준 이용 가능한 CD91과 실제 경과일/365로 누적한 현금 배율이다.
- 월물 수익률 = A_T/A₀ − 1 + [(P−F)G − {max(S_T−K₁,0)+max(S_T−K₂,0)}/2] / S₀. 미진입이면 대괄호를 0으로 둔다. 만기 정산에 가격지수 종가를 사용했다. 계약별 최종결제 원장, 정수 계약, 세금, 증거금·시장 충격과 실제 거래 비용은 반영하지 않았다. 거래비용으로 순현금이 음수인 경우도 기본 CD91, 보조 연 +100bp로 확인했다.
- 일별 순자산은 B × Aₜ/A₀ + 순현금과 이자 − 콜 환매 평가액이다. 종가 결측 시 해당 일의 평가액과 NAV는 결측이다. 만기 행은 양쪽 콜의 내재가치를 차감한 뒤의 재투자 가능 자본을 기록한다. 시가 또는 같은 날에 재매도하지 않는다. NAV 1,000의 최초 선정일은 nav.csv에만 두며 daily.csv는 t₁부터 T까지다.
- 연복리수익률은 실제 경과일/365.25로 계산했다. 원형 블록 재표집은 길이별 시드 6002, 5,000회, 134개 주기까지 자르고 경과일도 함께 뽑는다. 모든 정책에서 같은 월물 인덱스를 쓴다. 현물 부호로 U와 D를 다시 나누고 각 전략의 손실 ES95를 다시 계산한다. 일변동성은 표본 표준편차 × √252, Sharpe는 일별 CD 초과수익의 평균/표본 표준편차 × √252다.

## 실행 출력 읽기
| 표 | 주요 필드 |
|---|---|
| cycles (로컬 자료) | m=0 현물, 2·5·8은 목표 외가격 %. base×m이 키. 536행. capital·nav_end는 지수형 순자산, per_leg는 한 계약군의 지수 수량. mid는 두 콜의 평균 종가(pt). premium·payout·interest·cost·overlay·stock·ret은 자본 대비 소수. payout과 cost는 양수로 표시한 차감액. tr_resid는 배당 재투자와 지수 반올림을 포함 |
| daily (로컬 자료) · nav (로컬 자료) | date×m 또는 날짜별 NAV. 금리와 rf는 연율·구간 소수. liability는 만기일에 정산금, 이전엔 평가부채 |
| [performance](performance.csv) | scenario×m. base 기본, lower/higher 경계 조정, skip 자체 경고, skip_any 어느 한 곳의 경고, common 세 전략 공통 진입, common_clean 공통 진입 및 경고 없음. fee0/2/5는 편도 bp. 연복리·참여율·ES·낙폭은 %. sold만 시나리오에 따라 변하고 n은 항상 134 |
| [components](components.csv) · [win_loss](win_loss.csv) | 전체, 상승·하락, 공통 매도 가능·불가, 경고 월물의 산술 평균 bp와 실제 매도한 월물의 이익·손실. 옵션 손익은 이자·비용 포함 |
| entry_flags (로컬 자료) · price_flags (로컬 자료) | 개별 진입 경고의 수익률 민감도와 보유 전 기간의 경고 내역. amount는 가격차 위반폭, half_fix_bp는 한쪽 가격 수정 시 월물 수익 영향의 절댓값. cagr_bp는 단일 사건만 바꾼 누적 연복리 차이 |
| [mark_stats](mark_stats.csv) · [mark_only](mark_only.csv) | common 공통 관측일, own 전략별 관측일, mask는 진입일 이후 경고 평가 제외. lower/higher_mark는 같은 날짜에서 보유 중 부채 평가만 수정 |
| [log_contribution](log_contribution.csv) · [year_contribution](year_contribution.csv) | 100 × 로그수익 차이. 열 2·5·8은 각각 현물 대비, log_8_5는 8%−5%. 만기 연도별로 합산. 보고서에는 일부 차이를 반대 부호로 표기 |
| [bootstrap](bootstrap.csv) | a−b의 점추정치와 2.5%, 97.5% 분위수, 단위 %p |
| [bridge](bridge.csv) · [bridge_metrics](bridge_metrics.csv) | P002/R008 완결 P1의 현물 대비 수익 기여와 재산출 결과. 과거 당일 무비용 CAGR 10.0617%, 익일 무비용 11.2549%, 익일 1bp 11.1221%. 기존 P002의 전체 성과에 들어간 마지막 미완결 구간은 이번 기간과 다르다 |
| neighbors (로컬 자료) · [extra_scenarios](extra_scenarios.csv) · [crossover](crossover.csv) | 아래 추가 민감도. 실제 거래 규칙으로 해석하지 않는다 |
| [도표](performance.png) | 월물 말 NAV와 4개 시나리오별 CAGR |

## 추가 진단의 시점
기본 결과와 주변 시세를 확인한 후 같은 날짜에 거래량 100계약 이상이고 해당 두 계약 바깥에 있는 가장 가까운 양쪽 행사를 선형보간했다. 양 끝 시세의 차이가 0~행사가 간격 이내임을 확인했다. 이 보간과 5%·8%의 경고 프리미엄 할인 역전점, 수취액 0 스트레스, 같은 관측일에서 보유 중 경고 가격을 경계로 바꾸는 진단은 사후 추가다. 경고일 미매도 역시 사후 조건이다. 거래 시점과 수량 규칙은 본 비교에서 바꾸지 않았다. 전부 기존 역사 표본을 썼으며 별도 검증 구간을 열지 않았다.
