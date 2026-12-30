# R015 실행 기록 · 2026-12-30

P006 · [설계 v0.2](../../DESIGN.md) 실험 B · H012 · C043~C045 · [추가 설계](PLAN.md) · [사후 대조](NOTES.md) · [보고서](REPORT.md) · [검증](../../reviews/R015.md)

## 범위와 시점

- R014의 방향별 초과 빈도와 2022년 8월·2026년 5월 결과를 열람한 후 같은 134개 월물에서 설계했다. 주계산 뒤 2025년 10월물과 세 건 동시 제외를 추가했다. 미사용 표본을 열지 않았다.
- 입력 해시 (로컬 자료) 7개. R010의 신호·사전 예측·두 시점 만기 원장, R002 종가, R006 비용별 수익, R014 시점별 RV 경계와 사전 예측 대조 자료다. 검산 입력 (로컬 자료)의 V/는 아래 $v에 해당한다.
- 2015-08-13~2026-10-08 KOSPI 200의 신호일 t 종가까지 사용하고 t 전 만기만 학습했다. 과거 초과·공통 체결이 2건 미만이면 방향 판정과 방향 학습을 보류했다. 판정 가능 시점부터 각 신호의 당시 RV 위치를 보존했다. 과거의 모든 평가 가능한 방향별 H를 쓰며 미체결도 포함한다. 조기 E와 지연 L은 각각 t+1과 t+3 거래일이다.
- 기본 1bp는 고정 R010 표에서 시작했다. 제외·비용별로 R010부터 재적합했다. 동일한 설정·시점의 L₀와 A는 모든 규칙에 고정했다. 코드와 산출물은 미커밋 상태다. 식별자 (로컬 자료)는 P006 기준이다.
- Windows PowerShell, Python 3.12.10, NumPy 2.5.4, pandas 3.1.1, pyarrow 24.0.0, SciPy 1.18.1, matplotlib 3.11.2, 맑은 고딕. 고정 예측 블록 5,000회, 시드 6015. [모형](../../src/r015.py)과 [평가](../../src/r015_eval.py)에 설정을 기록했다.

## 재현

P006_OTM_Covered_Call에서 실행했다.

~~~powershell
$v="$env:VOL_FORECAST_ROOT"
$python=Join-Path $v ".venv/Scripts/python.exe"
& $python -B -m src.r015 runs/R015 --small
& $python -B -m src.r015 runs/R015
& $python -B -m src.r015_eval runs/R015
& $python -B -m src.verify_r015 "$v" runs/R015
& $python -B -m src.r015_plot runs/R015
& $python -B -m unittest discover -s tests -p test_r015.py -v
~~~

합성 사례에서 경계 포함·학습 이력 없음·균형 관측·잘못된 부호 제한·1건의 로짓 추정 방정식을 점검했다. 전체 명령 정상 종료. CSV 9개와 PNG 1개 재실행 해시 일치. [검산 결과](verify.txt)와 [테스트 9건](tests.txt) 통과. 그림의 한글과 수치 배치를 확인했다. 실패로 제외한 사양은 없다.

## 산출물과 코드명

- 달력 (로컬 자료) 12,864행은 12개 설정 × 134개 월물 × 4기간 × 2시점이다. 키는 scenario·stage·horizon·expiry다. base는 기본, aug·may·both는 지정 만기별·동시 제외, oct·triple은 추가 제외다. fee0·fee2·fee5와 both_fee0·both_fee2·both_fee5는 비용별 전체·동시 제외다. range_dates는 RV 범위 자료, prior_dates는 당시 같은 위치의 과거 신호다.
- 예측 (로컬 자료) 38,448행은 평가 신호별 model을 추가한다. r010은 기준, pooled는 이탈 통합, free는 양 방향 독립 자유 보정, asym은 부호 제한, low_only·high_only는 일방향, weak·strong은 λ=4·0.25, cold는 최초 8건 이후 방향 학습, r012·r012_asym은 R012 확률과 추가 비대칭 보정이다. odds 계열 16개는 고정 가정이며 배율은 성과표에 있다. p는 소수, RV는 연율 %, 손익은 bp다.
- [성과](performance.csv) 3,672행에는 다른 예측을 고정한 direct_ 비교 5개가 추가된다. [방향별 집계](direction.csv) 4,536행, [사건](events.csv) 648행, [기여 분해](influence.csv) 1,080행. [구간](bootstrap.csv) 2,240행은 주요 11개 사양과 관측·잔여 초과율 차이다. 전체·두 건 제외는 3·6·12개월, 두 건 직접 제거와 세 건 재학습은 6개월 블록이다.
- [한글 성과](summary_ko.csv) 1,080행, [한글 예측](by_expiry.csv) 2,640행, [그림](probability.png), [요약문](../../outputs/R015.md). 향후 독립 표본과 동시 호가 확인이 필요하다.
