# R013 실행 기록 · 2026-12-30

P006 · [설계 v0.2](../../DESIGN.md) 실험 B · H010 · C037~C039 · [추가 설계](PLAN.md) · [결과](REPORT.md) · [검증](../../reviews/R013.md)

## 입력·시점·버전

- R012의 4개 기간과 2개 사건을 열람한 뒤 같은 역사 표본에 대해 설계했다. 주비교 50% 축소·범위 밖 대체와 보조 대조는 계획대로 실행했다. 신규 검증 자료는 사용하지 않았다.
- 입력 해시 (로컬 자료) 10개. R002 일별 종가, R006 비용별 만기 원장, R010 신호·사전 분포 예측·조기 및 지연 결과, R011 비교용 2개, R012 기본·8월 재학습 원장을 읽었다. R012 입력 로더가 함께 읽는 R011 파일은 이번 예측에 사용하지 않았다. 대조용 입력 (로컬 자료)의 V/는 아래 $v 기준이다.
- 기간은 2015-08-13~2026-10-08이다. t 종가까지의 IV 스큐·모멘텀·연율 실현변동성을 사용했다. 과거 만기 < t와 초과·공통 체결을 확인한 뒤 손실 범위를 구했다. 조기 E와 지연 L은 각각 t+1·t+3 거래일이다. 24개 중 최초 8개 이후 16개를 순차 평가했다. 8월과 5월 제외 시 R010 분포부터 다시 추정하고 해당 월물 성과는 환매로 유지했다.
- 코드와 결과는 미커밋 상태다. 파일별 해시 (로컬 자료)는 프로젝트 폴더 기준이다. Windows PowerShell, Python 3.12.10, NumPy 2.5.4, pandas 3.1.1, pyarrow 24.0.0, SciPy 1.18.1, matplotlib 3.11.2, 맑은 고딕. 부트스트랩 시드 6013, 5,000회, 6개월 원형 블록. 기본 표본은 3·12개월도 계산했다.

## 재현 명령

P006_OTM_Covered_Call에서 다음 순서로 실행했다. 파라미터는 [신호 계산](../../src/r013.py)과 [평가 코드](../../src/r013_eval.py) 상단에 있다.

~~~powershell
$v="$env:VOL_FORECAST_ROOT"
$python=Join-Path $v ".venv/Scripts/python.exe"
& $python -B -m src.r013 runs/R013 --small
& $python -B -m src.r013 runs/R013
& $python -B -m src.r013_eval runs/R013
& $python -B -m src.verify_r013 "$v" runs/R013
& $python -B -m src.r013_plot runs/R013
& $python -B -m unittest discover -s tests -p test_r013.py -v
~~~

합성 3건에서 p=0.25, A=20bp의 손익분기 손실 60bp, 동률 환매, 범위·변동성 대체 분기와 가중합을 손계산과 대조했다. 본 계산과 재실행 정상 종료. [대조 로그](verify.txt), [테스트 9개](tests.txt) 통과. 처음 그림에서 글꼴이 지원하지 않는 뺄셈 기호를 교체하고 다시 렌더링했다. 최종 CSV 9개와 그림 1개의 재실행 해시가 일치했다. 실패로 제외한 설정은 없다.

## 산출물과 읽는 법

- 달력 (로컬 자료) 7,504행. 기본 base, 제외 재학습 aug·may·both, 비용 fee0·fee2·fee5별 134개 × 4기간 × 2시점이다. 키는 scenario·stage·horizon·expiry다. train_dates는 상단 초과·공통 체결 훈련 만기 목록이다.
- 예측 (로컬 자료) 15,552행. 위 키에 source와 rule이 추가된다. linear·positive는 출발 손실식이다. original, mix25·50·75, anchor, outside, rv_only, combined, r010은 각각 출발식, 기준값 25·50·75%, 기준값 100%, 세 변수 중 하나 이탈 시 대체, RV만 검사, 범위 내 50%·밖 100%, 확률까지 R010 복귀다. anchor와 r010은 두 출발식에 반복 표기했다. p는 소수, 손실·Y·기여는 bp다. lambda_cross는 p 고정 시의 전환 경계다. [전환표](switches.csv)는 유효한 기존 주문 18행만 표시한다.
- [전체 비교](comparison.csv) 1,440행. 7개 설정과 direct_aug·direct_may·direct_both를 포함한다. 월평균은 134개 기준이다. mae_gain은 원식 MAE에서 대안 MAE를 뺀 값, mean_vs_start는 대안에서 원식을 뺀 성과다. [사건](events.csv) 288행, [영향 분해](influence.csv) 432행. [재표집](bootstrap.csv) 3,456행은 예측을 고정했다.
- [한글 요약](summary_ko.csv) 144행, [한글 월물표](by_expiry.csv) 1,024행은 원식·50%·대체·기준 100%를 담았다. [그림](shrinkage.png), [요약문](../../outputs/R013.md). 향후 신규 신호와 동시 호가 자료를 통한 검증이 남아 있다.
