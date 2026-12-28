# P001 · KOSPI 200 옵션 양매도와 세타 청산

[전체 연구](../../README.md) · [성과표와 그림](RESULTS.md) · [초기 국면 연구](../../docs/regime.md) · [R001–R020 찾아보기](#분석-이력)

**연구 종결 · R001–R020**　국면에 따라 진입을 제한하면 표본 내 낙폭은 줄었다. 세타 목표에 미달한 뒤 위험에 따라 손절 시점을 바꾸는 규칙이 단순한 손절보다 수익과 하방을 함께 개선한다는 근거는 부족했다.

[종결 보고서](FINAL.md) · [가설](HYPOTHESES.md) · [설계](DESIGN.md) · [주장별 근거](CLAIMS.md) · [연구 결과와 해석 수정](../../docs/theta-review.md) · [집계표](../../reports/theta) · [기존 패키지의 재현 절차](../../docs/reproduction.md)

## 공개 자료로 확인하기

저장소 루트에서 Python 3.12로 `python research/theta/review.py`를 실행한다. 표준 라이브러리만 사용한다. R002와 R007 기준 성과, R005 귀속 합계, R006 신호 분류 및 동률, R008 부족액 감소율을 교차 점검한다. R009~018은 신호 수, 조기 환매 귀속, 공통 대조군 성과, 예측 표본, 위험 예산, 회복 이익을 대조한다. R019~020은 초기 발동 시점 이동, 환매 격차, IV 기여 합계, Holm 보정과 연도별 예측 오차를 점검한다. 이 검사는 원시 가격을 재생하지 않는다.

## 분석 이력

|실행|검토할 코드|검토 내용|
|---|---|---|
|R001|[산식 점검](runs/R001/check.py)|진입·정산·세타 기준|
|R002|[입력](src/rebuild_inputs.py) · [청산](src/combined_exit.py) · [대조](src/compare.py)|진입·국면 청산·세타 청산 조합, [집계](../../reports/theta/R002_summary.csv)|
|R003|[노트북 생성기](runs/R003/build.py)|기존 연구 H002~012의 사후 진단. 파일 내 해석 문구는 당시 결과에 고정되어 있다.|
|R004|[자료 점검](runs/R004/audit.py)|시가·신호 종가의 IV 역산, 대체가 식별|
|R005|[H015](runs/R005/analyze.py)|시점별 Greeks 근사와 6순서 재평가|
|R006|[H016](runs/R006/analyze.py) · [IV 일치 검증](runs/R006/iv_check/check.py)|최초 신호 재계산, 시간 단독 실험의 해석 수정|
|R007|[백테스트](runs/R007/analyze.py) · [검증](runs/R007/verify.py)|목표 배율과 보유기간·노출·성과|
|R008|[H017](runs/R008/analyze.py)|신호 종가부터 다음 거래일 시가까지의 손익과 목표 미달|
|[R009](runs/R009/RUN.md)|[코드](runs/R009/analyze.py) · [주요 표](../../reports/theta/R009_summary.csv)|저거래량 가격과 1·5·10계약 유보|
|[R010](runs/R010/RUN.md)|[코드](runs/R010/analyze.py) · [주요 표](../../reports/theta/R010_greeks.csv)|환매 후 만기까지 가상 보유와 손익 귀속|
|[R011](runs/R011/RUN.md)|[코드](runs/R011/analyze.py) · [주요 표](../../reports/theta/R011_summary.csv)|기간·노출 일치 무작위 대조|
|[R012](runs/R012/RUN.md)|[코드](runs/R012/analyze.py) · [주요 표](../../reports/theta/R012_locked.csv)|보유 한도와 고정일 청산|
|[R013](runs/R013/RUN.md)|[코드](runs/R013/analyze.py) · [주요 표](../../reports/theta/R013_groups.csv)|미달 원인·회복과 유동성 경고|
|[R014](runs/R014/RUN.md)|[코드](runs/R014/analyze.py) · [주요 표](../../reports/theta/R014_strategies.csv)|거래량 급감과 7일째 경고|
|[R015](runs/R015/RUN.md)|[코드](runs/R015/analyze.py) · [주요 표](../../reports/theta/R015_performance.csv)|미달 폭과 동적 손절|
|[R016](runs/R016/RUN.md)|[코드](runs/R016/analyze.py) · [주요 표](../../reports/theta/R016_performance.csv)|진입 IV·예상 RV와 위험 예산|
|[R017](runs/R017/RUN.md)|[코드](runs/R017/analyze.py) · [주요 표](../../reports/theta/R017_scores.csv)|국면 정보의 추가 예측력과 노출 통제|
|[R018](runs/R018/RUN.md)|[코드](runs/R018/analyze.py) · [주요 표](../../reports/theta/R018_performance.csv)|실현변동성별 회복과 상태별 손절|
|[R019](runs/R019/RUN.md)|[코드](runs/R019/analyze.py) · [주요 표](../../reports/theta/R019_effects.csv)|초기 IV 재평가, 국면 환매와 신호 유보|
|[R020](runs/R020/RUN.md)|[코드](runs/R020/analyze.py) · [주요 표](../../reports/theta/R020_tests.csv)|국소투영, VAR, 최초 발동과 순차 예측|

R009~020 번호를 누르면 각 보고서와 공개 집계표를 볼 수 있다. 보고서에서 P001 루트는 이 디렉터리다. 내부 경로는 일반화했고 R009 사례의 세부 시세는 생략했다. 파일명이 언급된 자료 중 원장·일별 경로·훈련 입력·실행 로그는 공개하지 않는다. R012~020의 [검증 기록](reviews)과 [원자료 보유자용 대사 코드](tests)는 별도로 제공한다.

## 입력을 보유한 경우

이 디렉터리는 기존 연구 스크립트를 검토할 수 있도록 보관한다. 저장소의 strangle 패키지와 별도로 작성되어 입력 형식이 다르다. 전체 재실행에는 비공개 volkit 프로젝트와 정제 데이터가 필요하다. 시세, 거래별 원장, 내부 대조용 스프레드시트, 원본 노트북 및 논문은 배포하지 않는다. 공개 집계표만으로 개별 거래를 복원할 수 없다.

- R001~003에는 원 프로젝트의 volkit, 설정 파일, results/v7, side_rg2x2 집계, 내부 비교표 등이 필요하다. R003은 nbformat, nbclient 및 Python 커널을 사용하며 VOL_FORECAST 환경변수에 원 프로젝트의 절대 경로를 지정한다.
- R004 이후는 작업 폴더의 runs/R002 아래에 paths.csv, ledger.csv, summary.csv가 필요하다. paths는 roll·date별 행사가, 진입가, 평가액, 환매가, 거래 유보, CD 및 세타를 담는다. ledger는 mod·code·roll별 신호와 종료일, 대체가, 수익률을 담는다.
- 외부 프로젝트의 data/interim 아래 k200_options.parquet, k200_ohlc.parquet, rates.parquet가 필요하다. 옵션 키는 date·expiry·cp·strike이며 monthly만 쓴다. 원자료 IV와 CD는 %, 역산 IV와 수익률은 소수다. R007 verify는 data/raw/drv__opt_bydd_trd의 날짜별 정규장 원문도 읽는다.
- 실행 환경은 Python 3.12.10, pandas 3.1.1, NumPy 2.5.4, SciPy 1.18.1과 Parquet 엔진이다. 본문 결과는 동일 표본의 사후 분석이다. 작업 사본에서 실행해야 하며 같은 이름의 중간 결과는 다시 생성된다.

```bash
cd research/theta
# V는 원 프로젝트의 절대 경로다. R002 입력 3개가 준비된 경우에 실행한다.
python runs/R004/audit.py "$V"
python runs/R005/analyze.py "$V"
python runs/R006/analyze.py "$V"
python runs/R006/iv_check/check.py "$V"
python runs/R007/analyze.py "$V"
python runs/R007/verify.py "$V"
python runs/R008/analyze.py "$V"
```

## R009~018 재실행

R001~008에서 생성한 중간 파일을 유지한다. R016에는 R001의 cycles.csv와 data/interim/vkospi.parquet, R017에는 R002의 states.csv와 원 프로젝트 src/volkit/rg2x2.py가 추가로 필요하다. 원자료 접근 권한이 있는 경우에만 작업 사본에서 다음 명령을 실행한다.

```bash
# research/theta에서 실행
python runs/R009/analyze.py "$V"
python runs/R010/analyze.py "$V"
python runs/R011/analyze.py
python runs/R011/bootstrap.py
python runs/R012/analyze.py "$V"
python runs/R013/analyze.py
python runs/R014/analyze.py "$V"
python runs/R015/analyze.py
python runs/R016/analyze.py "$V"
python runs/R017/analyze.py "$V"
python runs/R018/analyze.py
```

R012~018 검사는 각 실행 이후 같은 폴더에서 `python tests/test_R018.py` 형식으로 실행한다. R014·016·017 검사에는 추가 인자 `"$V"`를 준다.

## R019·020 재실행

R019는 위 실행의 결과와 R002의 states.csv, R020은 R019의 months.csv와 data/interim의 vkospi.parquet 및 expiry_table.parquet도 사용한다. R020은 statsmodels 0.15.0, pyarrow 24.0.0, Matplotlib 3.11.2를 사용했다. 그림을 다시 그릴 때 한글 글꼴이 필요하다. [참고 문헌](literature/R020.md)

~~~bash
# research/theta에서 실행
python runs/R019/analyze.py "$V"
python tests/test_R019.py "$V"
python runs/R020/build.py "$V"
python runs/R020/analyze.py
python runs/R020/stress.py "$V"
python runs/R020/plot.py
python tests/test_R020.py "$V"
~~~

원자료용 검산 코드는 입력과 중간 자료를 직접 읽는다. 공개한 [집계 검토 코드](review.py)는 이들 없이 실행할 수 있다. R019 개별 시세와 원장, R020 일별 보간 자료·행별 예측, 입력 해시와 로그는 배포하지 않는다.

## 집계표 읽기

- R019의 obs·flatIV는 첫 이틀의 관측·IV 고정 발동 수다. hybrid는 이틀만 IV를 고정한 후 관측 경로로 복귀한 만기 전 발동 수다. comparison의 gap은 비용 전 B−SL-b, gapnet은 비용 후 차이다.
- R020 tests의 H048은 1시차 계수와 구간을 표시하고 p·holm은 두 시차 공동검정에 적용한다. stress는 주검정 이후 분석이다. forecast_scores에서 baseRMSE와 baseMAE는 거래량 위축을 제외한 모형의 오차다.

- R005의 A·B·C는 각각 시간·지수·IV 기여다. D·G·T·V·E는 Delta·Gamma·Theta·Vega·근사 잔차다. day3은 3거래일 이후다. 블록 구간은 133주기에서 월물 순서를 고려해 정상 블록 재표집했다.
- R006의 early는 첫 두 거래일을 뜻한다. IV 일치 검증에서 B_prior는 원 목표 금리까지 일치시킨 경우다.
- R007의 X는 전체 진입, A·B·C는 HL-RV·HL-MS·TC-VR 필터다. 노출은 매 보유 종가의 지수 1% 변화 감마손실 크기와 IV 1%p 상승 베가손실 크기를 bp로 합산했다. 하방편차가 0인 Sortino는 비워 두었다. ci의 finite는 유한한 비교 횟수다.
- R008의 all은 대체가 포함 원장이다. 귀속 열에는 가격 관측 건만 사용한다. resolved는 절대 근사잔차가 미달 폭보다 큰 사례를 뺀 집단이다. no_july는 저거래량 사건 한 건 제외, no_single은 한 다리라도 일 거래량 1 이하인 사례 제외다. 규모가 작은 집단의 순위를 일반화하지 않는다.

- R009~011의 환매 건수와 보유기간은 원래 무비용 경로다. R012 이후 main은 전일 양쪽 거래량 5계약 초과와 유효 시가를 적용한다. R013과 R018은 경제적 회복의 비교 시점이 다르다.
- R016~018의 후기 68개는 이미 열람한 표본이다. R017 joint는 사후 노출을 맞춘 진단이다. R018 main은 진입 전 비중을 고정하고 양쪽 편도 1틱을 차감한다. D는 단일 손절, M은 상태별 손절, F8은 8일 고정 청산이다.
- CAGR·MDD는 %, 순옵션 손익과 tail은 bp다. tail은 각 경로에서 가장 나쁜 5% 월물의 평균이며 개수는 올림한다. R018의 preserved 표에서 ref는 회복 기회를 측정하는 기준, share는 금액 기준 보존율(소수)이다.
