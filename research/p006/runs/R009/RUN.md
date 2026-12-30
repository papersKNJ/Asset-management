# P006/R009 · 신호 후 경로와 롤업 선택

2026-12-30 · [설계 v0.2](../../DESIGN.md) 실험 B · [H006](../../HYPOTHESES.md) · [계획](PLAN.md) · [추가 점검](NOTES.md) · [보고서](REPORT.md) · [검증](../../reviews/R009.md) · C025~C027

## 환경과 명령

Windows PowerShell에서 P006_OTM_Covered_Call을 작업 폴더로 사용했다. Git HEAD 없는 미커밋 작업본이다. Python 3.12.10, NumPy 2.5.4, pandas 3.1.1, pyarrow 24.0.0, SciPy 1.18.1, matplotlib 3.11.2, 맑은 고딕. 실행 입력 (로컬 자료) · 대조 입력 (로컬 자료) · 코드와 산출물 (로컬 자료)

~~~powershell
$v="$env:VOL_FORECAST_ROOT"
$python=Join-Path $v ".venv/Scripts/python.exe"
& $python -B -m src.r009 runs/R009 --small
& $python -B -m src.r009 runs/R009
& $python -B -m src.r009_predict runs/R009
& $python -B -m src.r009_robust runs/R009
& $python -B -m src.r009_extra runs/R009
& $python -B -m src.r009_payoff runs/R009
& $python -B -m src.verify_r009 "$v" runs/R009
& $python -B -m src.r009_plot runs/R009
& $python -B -m unittest discover -s tests -p test_r009.py -v
~~~

모두 종료 코드 0. 작은 예제 2016년 3월물에서 신호일 변동폭 3.65737포인트, 만기 0.36638배, 최대 되돌림 0.48395배, 조기 Y +16.78306bp를 대조했다. 본 실행과 검산을 두 번 반복해 CSV 20개 및 PNG 1개의 SHA-256이 일치했다. [검산 출력](verify.txt) · [테스트 10건](tests.txt)

## 입력 시점과 처리

- 기존 R001~008에서 사용한 2015-08-13~2026-10-08 완결 구간을 다시 썼다. 신규·미사용 표본은 없다. R002 5% 지수 종가·TR·현금 지수, R003 기존 2개 콜 IV와 순델타, R006 신구 바스켓 가격·신호일 수량, R007 공통 체결·수익·비용별 원장을 각 실행 해시와 대조했다. 과거 실행의 행사가·거래량·소수 수량과 미체결 가정은 유지했다.
- 신호 t의 종가까지 포함한 5일 로그수익과 20일 표본 표준편차, 기존 콜 IV√T와 순델타만 모형에 사용했다. 만기까지의 경로는 결과 변수이며 과거 만기일이 새 신호일보다 앞설 때만 학습했다. 연율 IV는 %로 입력해 가격 변동 단위를 만들 때 100으로 나눴다. 현금은 이전 거래일 가용 CD91로 달력일 이월한다.
- 검산 파일의 V/는 위 명령의 $v 폴더다. R001 legs와 R003 선도 조정값, KOSPI 200 가격·TR·금리 파일로 확인했다. R005 일별 롤업 평가액도 테스트에서 대조했다. 완결된 신호 8건부터 순차 추정하고 재표집은 134개 월물 기준 원형 블록 3·6·12개월, 각 5,000회, 시드 6009로 고정했다.
- 계산 중 과거 빈도 합산의 부동소수점 오차가 동률 순위를 바꾸는 경우를 확인했다. 순위·최대확률 판정에만 소수 12자리 동률을 적용해 만기 3구간 기준 적중을 4건에서 5건으로 정정했다. Brier와 전략 선택은 그대로다. 그림의 누락 글리프를 수정하고 다시 확인했다. 실행을 포기한 비교는 없다.
- 기존 표본의 탐색적 검정군은 H006 한 개다. 결합 경로 확률 개선이 주지표다. 최초 도달 전체 31건을 본 뒤 같은 평가일로 맞춘 비교, 이진 모형, 도달·회복 및 손익분기점 분해를 추가했다. 실제 경로를 아는 전략은 사후 비교에 한정한다. 범주 경계·비용·최초 학습 수·제외 민감도는 주기준 변경에 사용하지 않았다.

## 파일을 읽는 순서

모든 CSV는 UTF-8 BOM이다. base는 직전 만기, expiry는 당월 만기다. stage E와 L은 t+1·t+3 거래일을 각각 의미한다. 원수익률 roll·buy는 소수, y·현금 차이·결제 절감은 월초 자본 대비 bp, v_pct와 낙폭은 %, z와 draw_v는 신호일 변동폭 배수다. NAV는 월초 1 기준이다.

| 산출물 | 단위와 키 |
|---|---|
| paths (로컬 자료) · spot_daily (로컬 자료) · [crossings](crossings.csv) | base 134개, base·date 336행, 도달 31개. 미도달 label은 −1, 나머지는 0부터 하락·완만·강한 상승 순으로 각 작은·큰 되돌림 |
| cycles (로컬 자료) · nav_daily (로컬 자료) · [payoff](payoff.csv) · [conditional](conditional.csv) | stage·base 268행, 주문 이후 stage·date 451행, 공통 체결 47행, stage·group·subset 집계. 누락 NAV가 있으면 완전 경로 집계에서만 제한 |
| forecasts (로컬 자료) · all_hits (로컬 자료) · [scores](scores.csv) · [losses](losses.csv) | 준비 신호·전체 도달 각각 134행, forecast가 참인 16·23건을 sample·model·task별로 평가 |
| [policies](policies.csv) · [performance](performance.csv) | 선택의 기대값과 실현 bp를 두 시점별 134개에 걸쳐 집계 |
| [sensitivity](sensitivity.csv) · [group_sensitivity](group_sensitivity.csv) · [bootstrap](bootstrap.csv) | kind·key 48개 설정, 경로별 기여도, 예측 고정 블록 구간과 유효 횟수 |
| [matched_forecasts](matched_forecasts.csv) · [matched_scores](matched_scores.csv) · [broad_policy](broad_policy.csv) · [broad_performance](broad_performance.csv) | 사후 대조. 평가일을 같은 16개로 맞추고 과거 학습 풀만 변경 |
| [paths.png](paths.png) | 24개 경로와 조기·지연 선택의 실현 손익 차이 |

미확인 사항은 [검증 기록](../../reviews/R009.md)에 정리했다. 후속 검증 대상은 이 표본과 독립된 신호에서의 확률 오차 및 실제 동시 호가다.
