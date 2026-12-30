# R001 · 정규장 행사가와 롤업 거래 기록 감사
2026-12-30 · [결과](REPORT.md) · [사전 기준](PLAN.md) · [자체 검증](../../reviews/R001.md) · [설계 v0.2](../../DESIGN.md) · C001~C003

기존 표본의 기술적 감사다. H001~H003을 위한 입력 가용성만 다룬다. P002/R004의 5% 행사가와 대조했으나 매매 판단에는 사용하지 않았다. 현물과 옵션 원시 파일은 읽기 전용으로 사용했다. 신규 검증 표본을 지정하거나 열지 않았다.

## 재현
P006_OTM_Covered_Call에서 PowerShell로 실행했다. Python 3.12.10, pandas 3.1.1, numpy 2.5.4, pyarrow 24.0.0, matplotlib 3.11.2, 맑은 고딕. 현재 작업 트리는 HEAD가 없으며 프로젝트 파일은 미커밋 상태다. 코드·상세 결과 SHA256 (로컬 자료)과 입력 SHA256 (로컬 자료)을 기록했다. 난수 없음.

~~~powershell
$v="$env:VOL_FORECAST_ROOT"
$python=Join-Path $v ".venv/Scripts/python.exe"
& $python -B -m src.r001 "$v" runs/R001 --small
& $python -B -m src.r001 "$v" runs/R001
& $python -B -m src.verify_r001 "$v" runs/R001 | Tee-Object -FilePath runs/R001/raw_checks.txt
& $python -B -m src.r001_quality runs/R001
& $python -B -m src.r001_chart runs/R001
& $python -B -m unittest discover -s tests -v 2>&1 | Tee-Object -FilePath runs/R001/tests.txt
~~~

최초 원자료 대조에서 지수 파일과 옵션 파일의 일자 집합이 달랐다. 지수에만 있는 177개 파일 모두 0행임을 확인해 빈 파일만 제외하도록 검증기를 수정했다. 이후 2,734개 일자가 일치했다. 본 집계 결과에는 변동이 없다. 최종 명령 모두 정상 종료, 테스트 11건 통과, CSV 10개 재생성 시 해시 일치.

## 자료와 처리 순서
- V/data/interim의 k200_ohlc, expiry_table, k200_options Parquet. 거래일은 한국 거래일, 지수·행사가·프리미엄은 pt, 거래량과 미결제약정은 계약, IV 원단위는 %다. 승수를 곱한 거래대금, 증거금과 손익은 계산하지 않는다. 2015-08~2026-11-06 자료 중 마지막 완결 만기는 2026-10-08이다.
- 월물 만기일 135개에서 인접한 134개 주기를 만든다. 만기일 당일은 새 월물의 선정일이다. 추출한 차월물/근월물 콜 276,194행의 날짜·코드와 날짜·행사가 유일성, 만기 내 행사가-코드 대응, 정규장 여부를 검사했다. 미래 거래량, 종가, IV로 계약을 재선정하지 않았다. 거래 시간의 개정 자료와 과거 공표 시점 이력은 확인할 수 없다.
- 거래량과 종가가 모두 유한한 양수일 때만 trade_ok다. iv_valid는 여기에 기존 volkit/flags.py의 iv_ok를 요구한다. IV 결측, 3% 이하, 32·64·128%, 200% 이상은 제외한다. 이 플래그는 자료 품질을 위한 기존 규칙이며 실제 IV가 잘못됐음을 확정하지 않는다.
- 원자료 검증은 V/data/raw의 idx__kospi_dd_trd와 drv__opt_bydd_trd 일자별 Parquet을 별도로 읽어 현물 종가, 이름에서 추출한 월물·행사가, ISU_CD, TDD_CLSPRC, ACC_TRDVOL, IMP_VOLT를 대조했다. [검증 로그](raw_checks.txt)의 집합 해시는 각 소스의 사용 날짜 파일명과 파일 SHA256 바이트를 날짜순으로 이어 해시한 값이다.
- 사후 추가한 src/r001_quality.py는 진입 가격순서·간격, 네 계약 전 조합, 재매도일 실제 OTM, 2026년 신호 구분을 보조 표에만 기록한다. 주판정 수정 없음. 일별 거래량은 잔량이나 동시성의 대용치로 보증되지 않는다.

## 결과 파일
| 표 | 단위·키 및 해석 |
|---|---|
| entries (로컬 자료) · [summary](summary.csv) | 기준일 base × 목표 m(%), 402행 및 목표별 집계. headroom은 최고 행사가−목표, entered는 익일 두 종목 통과. actual_otm은 선정일 평균 외가격도 |
| legs (로컬 자료) · daily (로컬 자료) | base × m × date × leg 또는 두 종목 묶음. step 0 선정, 1 진입, 만기일 제외. 미진입 월물의 관측도 남아 있으므로 보유기간 집계는 entered 및 step≥1 조건 필요 |
| events (로컬 자료) | base당 1행. signal은 최초 도달일, left는 만기일 제외 잔여 거래일, settle_only는 만기 종가에만 도달한 보조 표시 |
| orders (로컬 자료) | base × stage. E와 L은 독립된 가상 선택. old1·old2는 기존 콜, new1·new2는 신규 콜. all_ok는 일별 거래 조건. net_debit_pt는 두 교체 쌍의 단순 평균 가격차, 미체결 시 공란. 비용이나 성과로 사용하지 않음 |
| [volume](volume.csv) · [거래량 도표](roll_volume.png) | 네 종목 최솟값 기준 민감도와 25개 월물의 개별 종목 거래량 |
| price_flags (로컬 자료) · [sensitivity](sensitivity.csv) · [periods](periods.csv) | 가격 경고는 조합별 1행으로, 같은 사건이 중복될 수 있다. 건수는 날짜·정책별 집계. 기간은 신호일 기준 |
