# P006/R004 · 5% 매도 비율과 정적 비교 기준

2026-12-30 · [설계 v0.2](../../DESIGN.md) · [계획](PLAN.md) · [결과](REPORT.md) · [검증](../../reviews/R004.md) · [롤업 비교 방법](MATCH.md)

## 재현

P006_OTM_Covered_Call에서 실행했다. Windows, Python 3.12.10, NumPy 2.5.4, pandas 3.1.1, pyarrow 24.0.0, matplotlib 3.11.2, 맑은 고딕. Git HEAD가 없는 미커밋 작업본이다. 파일 지문 (로컬 자료) · 주입력 (로컬 자료) · 검산 입력 (로컬 자료). V는 아래 $v다.

~~~powershell
$v="$env:VOL_FORECAST_ROOT"
$python=Join-Path $v ".venv/Scripts/python.exe"
& $python -B -m src.r004 runs/R004 --small
& $python -B -m src.r004 runs/R004
& $python -B -m src.r004_diagnostics runs/R004
& $python -B -m src.r004_plot runs/R004
& $python -B -m src.r004_candidate --scenario base --down 90
& $python -B -m src.verify_r004 "$v" runs/R004 | Tee-Object -FilePath runs/R004/verify.txt
& $python -B -m unittest discover -s tests -p 'test_r004.py' -v 2>&1 | Tee-Object -FilePath runs/R004/tests.txt
~~~

첫 월물의 50% 매도부터 확인했다. 2015-08-13 지수 237.32, 08-17 매도 시 지수 235.37, 두 프리미엄 평균 0.19, 09-10 정산액 0이다. 자본 1,000이 999.669645로 마감했다. 전체 실행과 검증은 정상 종료했다. CSV 13개와 PNG 1개를 반복 계산해 해시가 일치했다. [8개 테스트](tests.txt) · [독립 산식 대사](verify.txt). 실행 실패나 결과를 보고 바꾼 주비교는 없다.

## 입력과 회계

1. [R001](../R001/RUN.md)의 legs와 events, [R002](../R002/RUN.md)의 cycles, daily, performance, mark_stats, neighbors, extra_scenarios, bridge_metrics를 기존 지문으로 대조했다. 입력 열의 의미와 경고는 R002를 따른다. R003의 IV 가용성은 월물 선정이나 정산 조건으로 사용하지 않았다.
2. 한국 거래일 기준 직전 만기일 t₀, 다음 거래일 t₁, 다음 만기 T다. 현물 TR 총수익 X와 가격지수 S를 구분한다. 매도 비율 q는 고정, 월초 자본 B는 직전 만기 NAV다. 각 콜 수량은 Bq/(2S₀)이다. 명목 수량에 승수를 다시 곱하지 않는다.
3. P는 t₁의 두 종가 평균, c는 편도 비용 소수, L은 t₁ 이후 직전 CD91로 실제 경과일/365를 적용한 현금 배율, J는 T의 두 콜 내재가치 평균이다. 월물 수익률은 X + q[(P−cS₁)L−J]/S₀다. 미매도면 옵션 항은 0이다. 일별 NAV는 해당 월물 재투자 자본의 TR 가치 + 순프리미엄과 이자 − 콜 평가부채다. 정산 전 결측은 비워 두고 만기 내재가치는 유지한다.
4. U·D는 현물 양·음 월물별 수익률 합의 비다. ES95는 −수익률 상위 5%의 부분 가중 평균이고 MDD는 최초 NAV 1,000 포함 고점 대비 최저 하락률이다. CAGR은 경과일/365.25를 썼다. 최초 도달 후 최대손실은 100×(1−최저 관측 NAV/도달일 NAV)다. 이후 고점을 다시 잡지 않는다.
5. 같은 D의 q★는 0~1 내부에서 연속값을 쓴다. 1%p 격자에서 반올림하지 않는다. 134개 월물의 원형 이동블록은 길이별 시드 6004, 5,000회, 연결 후 134개로 자른다. 모든 비교에 같은 인덱스를 사용하며 각 재표본에서 조건부 합·꼬리·낙폭·매칭을 다시 계산한다. 명목 수량과 체결가에 비례하는 대조군만 대상으로 한다.

## 파일 읽기

| 파일 | 행, 키와 단위 |
|---|---|
| cycles (로컬 자료) | 670행. base × q_pct. 매도 비율은 %, premium·cost·interest·payout·overlay·ret은 월초 자본 대비 소수다. |
| [summary](summary.csv) · [grid](grid.csv) | 5행 및 101행. U·D·ES·MDD·CAGR은 %. pair는 5% 공통일, clean은 보유 경고 평가 제외, r002는 3개 행사가와 현물 공통일이다. |
| daily (로컬 자료) | 2,734행. date별 최초일 포함 각 비율 NAV와 공통일 마스크다. 현물은 49일의 종가 결측에도 관측된다. |
| [tails](tails.csv) · [post_signal](post_signal.csv) | 38행과 155행. weight는 전략 꼬리, stock_weight는 현물 꼬리다. 최초 도달 후 31개×5개 비율의 공통 평가 횟수와 손실을 기록한다. |
| [attribution](attribution.csv) | 20행. q_pct × group. 수익 기여는 bp, signed_capture_pp는 상승 또는 하락 집단 전체의 현물 수익률 합을 분모로 둔 %p다. |
| scenarios (로컬 자료) · [sensitivity](sensitivity.csv) | 938행과 35행. 7가지 가정별 134개 현물·2·5·8% 전량 순수익률 소수와 5개 매도 비율별 성과다. |
| [baseline](baseline.csv) · [targets](targets.csv) | 24행과 174행. 목표 D별 정적 U·ES 및 시나리오별 3개 행사가의 연속 매칭. feasible이 거짓이면 해당 매칭값은 비운다. best_up은 허용 D 이하인 최선의 단일 행사가 정책이다. pair_mdd는 기본 5%에만 계산했다. |
| [bootstrap](bootstrap.csv) · [influence](influence.csv) | 132행과 15행. 조건별 관측치·95% 구간·무효 비중, 옵션 기여 극단 1개 또는 만기 연도별 제외다. ES 차이 원표는 %p이며 보고서에서는 100배 해 bp로 환산했다. |
| [baseline.png](baseline.png) | targets의 기본 시나리오 각 전량점과 현물, grid의 두 가지 손실 평균을 그렸다. |

## 증거 범위

H002의 비교 기준을 준비했다. 주검정 G에는 대상 롤업 수익이 필요하다. 이번 실행의 정적 주비교는 절반−전량이다. 다른 비율, 블록 길이, 경고·비용과 극단 기여·연도 제외는 탐색 진단이며 별도 가설검정 또는 다중검정 보정을 하지 않았다. C010은 수량별 성과, C011은 하락 방어 기여와 경고, C012는 동일 D의 정적 기준이다. 새 표본을 열거나 미체결을 재분류하지 않았다. 후속 후보별 비교에서 기준에 쓴 가정과 월물 달력을 함께 고정해야 한다.
