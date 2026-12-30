# R012 실행 기록 · 2026-12-30

P006 · [설계 v0.2](../../DESIGN.md) 실험 B · H009 · C034~C036 · [계획](PLAN.md) · [사후 대조](NOTES.md) · [검증](../../reviews/R012.md)

## 범위와 입력

R011에서 10·20일과 2022년 8월물 결과를 본 뒤 같은 역사 표본을 재사용했다. 5·15일 추가와 양수 보정은 계획에 따라 실행했다. 2026년 5월물의 확률·손실 교환과 8월물의 하한 경계 대조는 사후 설명이다.

- 입력 식별자 (로컬 자료) 7개. R002 지수 일별 자료, R010 신호·기준 예측·조기와 지연의 만기 결과, R011 대사 자료 2개다. 검증 입력 (로컬 자료)의 V/는 아래 $v 폴더다.
- 2015-08-13~2026-10-08 만기 134개. 신호일 t 종가까지 변동성·모멘텀·스큐를 계산하고 t 전에 만기가 지난 건으로만 적합했다. 수량 확정 24건 중 최초 8건 이후 16건을 평가했다. E와 L은 t+1, t+3 거래일이다. 비용·실패 규칙은 R007과 같다. 8월 제외 시 해당 월물은 환매로 남기고 이후 표본에서 제외해 R010부터 다시 추정했다.
- 코드와 결과는 미커밋 상태다. SHA-256 목록 (로컬 자료)은 프로젝트 폴더 기준이다. Windows PowerShell, Python 3.12.10, NumPy 2.5.4, pandas 3.1.1, pyarrow 24.0.0, SciPy 1.18.1, matplotlib 3.11.2, 맑은 고딕. 부트스트랩은 시드 6012로 5,000회, 기본 6개월과 보조 3·12개월을 사용했다.

## 재실행

P006_OTM_Covered_Call에서 아래 순서로 실행했다. 코드의 기본 설정과 [계획](PLAN.md)을 사용했다.

~~~powershell
$v="$env:VOL_FORECAST_ROOT"
$python=Join-Path $v ".venv/Scripts/python.exe"
& $python -B -m src.r012 runs/R012 --small
& $python -B -m src.r012 runs/R012
& $python -B -m src.r012_eval runs/R012
& $python -B -m src.r012_robust runs/R012
& $python -B -m src.verify_r012 "$v" runs/R012
& $python -B -m src.r012_plot runs/R012
& $python -B -m unittest discover -s tests -p test_r012.py -v
~~~

전체 과정 정상 종료. 손실 비율 0인 합성 4건에서 절편만 쓰면 기존 배수 0.5, 보정 배수 0.56714329로 이론값과 일치했다. 본 계산 2회에서 CSV 13개와 PNG 1개의 해시가 모두 일치했다. [확인 로그](verify.txt)와 [단위 테스트](tests.txt) 8개 통과. 실패로 제외한 설정은 없다. 유효 재표집 수와 해석 제약은 [보고서](REPORT.md) 5절에 남겼다.

## 산출물

- 신호 (로컬 자료) 134행. 기본 (로컬 자료)·재학습 (로컬 자료) 각각 1,072행. 키는 만기·시점·거래일 수다. 수익 차이와 손실은 bp, 확률은 소수다. [한글 대조표](by_expiry.csv)는 평가 예측 128행이며 확률은 %다.
- [전략](performance.csv) 144행, [예측 오차](scores.csv)와 [선택 중복](overlap.csv) 각 96행, [블록 구간](bootstrap.csv) 240행. [8월 기여](august.csv) 48행, [8월 입력](august_inputs.csv) 24행, [5월 교환](may_hybrid.csv) 16행.
- 42개 설정의 [민감도](sensitivity.csv) 672행과 예측 원장 (로컬 자료) 4,992행. [비교 그림](stability.png)과 [요약](../../outputs/R012.md). 미사용 월물과 동시 호가 검증은 남아 있다.
