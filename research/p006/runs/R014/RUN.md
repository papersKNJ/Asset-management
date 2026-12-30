# R014 실행 기록 · 2026-12-30

P006 · [설계 v0.2](../../DESIGN.md) 실험 B · H011 · C040~C042 · [계획](PLAN.md) · [추가 대조](NOTES.md) · [보고서](REPORT.md) · [검증](../../reviews/R014.md)

## 표본과 코드

- R013에서 두 사건의 성과와 전환 비중을 확인한 뒤 하단과 상단의 보정 강도를 달리하는 탐색을 설계했다. 계획대로 네 RV 기간, 두 시점, 두 손실식과 방향별 6×6개 비중 조합을 계산했다. 주계산 뒤 추가한 잔여 신호별 재학습은 별도 결과로 남겼다.
- 입력 12개 (로컬 자료). R002 종가와 R010 신호·사전 예측·조기 및 지연 결과, R006 비용별 전량 교체와 부분 환매 수익을 사용했다. R011·R012 파일은 R013 공용 로더의 확인용이다. R013 원장·성과표와 직접 대조했다. 별도 검증은 지수 및 R010·R007 자료 (로컬 자료)를 사용했다. V/는 아래 $v 하위다.
- 2015-08-13~2026-10-08, KOSPI 200 완결 월물 134개. t 종가까지 관측하고 만기 < t인 과거 사례로 적합했다. RV 경계는 이전 초과·공통 체결 사례에서 구했다. E·L은 t+1·t+3 거래일이다. 비용과 제외 설정을 바꿀 때마다 R010부터 다시 계산했다. 기본 1bp·무제외는 고정 R010 입력을 쓰고 별도 산식으로 재현했다. 재표집 시드는 6014다.
- Windows PowerShell, Python 3.12.10, NumPy 2.5.4, pandas 3.1.1, pyarrow 24.0.0, SciPy 1.18.1, matplotlib 3.11.2, 맑은 고딕. 미커밋 상태이며 파일별 SHA-256 (로컬 자료)은 프로젝트 기준이다. 기존 모듈을 변경하지 않았다.

## 재현

P006_OTM_Covered_Call에서 아래 순서로 실행했다. 설정은 [신호 코드](../../src/r014.py)와 [평가 코드](../../src/r014_eval.py)의 상단에 있다.

~~~powershell
$v="$env:VOL_FORECAST_ROOT"
$python=Join-Path $v ".venv/Scripts/python.exe"
& $python -B -m src.r014 runs/R014 --small
& $python -B -m src.r014 runs/R014
& $python -B -m src.r014_eval runs/R014
& $python -B -m src.r014_loo runs/R014
& $python -B -m src.verify_r014 "$v" runs/R014
& $python -B -m src.r014_plot runs/R014
& $python -B -m unittest discover -s tests -p test_r014.py -v
~~~

합성 4건에서 RV가 9·10·20·21이고 과거 범위가 10~20일 때 두 끝값의 포함, 상·하단 가중합, 기대 손익 동률 환매를 대조했다. 전 명령 정상 종료. 최종 CSV 10개와 PNG 1개는 반복 실행 시 해시가 일치했다. [검산](verify.txt) 및 [테스트 9개](tests.txt) 통과. 그림의 한글과 수치 배치를 확인했다. 실패로 제외한 사양은 없다.

## 결과 위치와 단위

- 달력 (로컬 자료) 10,720행. 키는 scenario·stage·horizon·expiry다. base, aug·may·both 재학습, fee0·fee2·fee5, both_fee0·both_fee2·both_fee5로 각 134개 × 2시점 × 4기간이다. direction은 below·inside·above, 미평가는 inactive다. 판단 (로컬 자료) 86,400행은 source·low_pct·high_pct가 추가된다. 가중치와 확률은 소수, 이름에 pct가 붙은 값과 RV는 %, 손실·증분 손익은 bp다.
- [성과](performance.csv) 7,488행은 다른 선택을 고정한 direct_aug·direct_may·direct_both를 추가했다. mean_bp는 일률 환매 대비 134개 월평균, vs_original_bp는 같은 표본·시점·기간·출발식의 무보정 대비 차이다. [방향별 기여](by_direction.csv) 8,640행, [두 사건](events.csv) 1,152행, [영향 분해](influence.csv) 1,728행.
- [부트스트랩](bootstrap.csv) 2,304행은 전체·두 건 직접 제거·두 건 재학습에 대해 선택한 8개 대조 규칙을 3·6·12개월 블록으로 각각 5,000회 평가했다. [추가 제외](leave_one.csv) 1,792행은 남은 평가 신호를 하나씩 더 뺀 14회다.
- [한글 비교표](summary_ko.csv) 1,728행, [한글 월물표](by_expiry.csv) 3,840행, [그림](asymmetry.png), [요약](../../outputs/R014.md). 신규 만기와 실제 동시 호가에서의 확인은 남아 있다.
