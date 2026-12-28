# P001 실험 기록과 검토 방법

[연구 결과와 해석 수정](../../docs/theta-review.md) · [집계표](../../reports/theta) · [기존 패키지의 재현 절차](../../docs/reproduction.md)

## 공개 자료로 확인하기

저장소 루트에서 Python 3.12로 `python research/theta/review.py`를 실행한다. 표준 라이브러리만 사용한다. R002와 R007 기준 성과, R005 귀속 합계, R006 신호 분류 및 동률, R008 부족액 감소율을 교차 점검한다. 이 검사는 원시 가격을 재생하지 않는다.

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

## 집계표 읽기

- R005의 A·B·C는 각각 시간·지수·IV 기여다. D·G·T·V·E는 Delta·Gamma·Theta·Vega·근사 잔차다. day3은 3거래일 이후다. 블록 구간은 133주기에서 월물 순서를 고려해 정상 블록 재표집했다.
- R006의 early는 첫 두 거래일을 뜻한다. IV 일치 검증에서 B_prior는 원 목표 금리까지 일치시킨 경우다.
- R007의 X는 전체 진입, A·B·C는 HL-RV·HL-MS·TC-VR 필터다. 노출은 매 보유 종가의 지수 1% 변화 감마손실 크기와 IV 1%p 상승 베가손실 크기를 bp로 합산했다. 하방편차가 0인 Sortino는 비워 두었다. ci의 finite는 유한한 비교 횟수다.
- R008의 all은 대체가 포함 원장이다. 귀속 열에는 가격 관측 건만 사용한다. resolved는 절대 근사잔차가 미달 폭보다 큰 사례를 뺀 집단이다. no_july는 저거래량 사건 한 건 제외, no_single은 한 다리라도 일 거래량 1 이하인 사례 제외다. 규모가 작은 집단의 순위를 일반화하지 않는다.
