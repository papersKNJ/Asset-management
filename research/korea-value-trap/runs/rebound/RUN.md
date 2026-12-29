# P002 · 반등과 가치 함정의 사전 식별 재현

> 아래는 원자료를 보유한 환경의 실행 기록이다. 공개본은 [집계표 검산](../../README.md#검산)을 제공한다.

[연구 결과](../../reports/REBOUND.md) · [검정 설계](DESIGN.md) · [코드](../../src/rebound_study.py) · [검사](../../tests/test_rebound.py)

프로젝트 루트에서 기존 Python 환경과 로컬 자료를 이용해 다음 두 명령을 실행한다. 네트워크 접속이나 데이터가이드 자료는 필요 없다. 첫 명령은 이 폴더의 계산 결과를 다시 쓴다.

```powershell
python -X utf8 src/rebound_study.py
python -X utf8 -m unittest discover -s tests
```

입력 목록 (로컬)은 4차 고정 표본과 결과, 공시 연결표, 원자료 목록, KRX 일별 시세의 SHA-256을 담는다. 기존 재무 추출 코드를 이용해 DART 자료를 다시 확인한다. 버전 기록 (로컬)은 이 입력 목록과 코드, 설계, 결과 CSV의 SHA-256이다. 모든 경로는 프로젝트 루트 기준이다.

## 표 읽는 법

- 전체 종목·월 (로컬)의 id는 6자리 문자열이다. 수익률과 확률은 소수다. deep=1은 업종 내 장부가/시가 상위 20%인 D, deep=0은 다음 20%인 S다. fall은 정보 마감일 기준 126거래일 누적 가격 하락을 뜻한다. [학습 이력](training.csv)에서 매월 학습에 포함된 결과의 마지막 사용 가능일 latest가 정보 마감일 cutoff보다 이른지 확인할 수 있다.
- A는 4분기 뒤 영업수익성 하락, B는 12개월 업종 하회다. decline은 A, cond는 A 발생 시 B, direct는 두 결과를 모두 확인한 경우의 함정 여부다. bounce는 양의 총수익, positive는 사전 하락 후 A가 발생한 사례의 bounce다. 실제 반등은 fall과 A를 만족하고 총수익이 양수이며 업종 이상이어야 한다. 결측은 0으로 처리하지 않는다.
- 예측 열 끝의 base는 과거 빈도, fund는 재무·가치·규모 모형, price는 가격·거래대금 추가 모형이다. combined는 decline과 cond 예측치의 곱이다. [오차표](scores.csv)와 [함정과 반등 기업의 지표 차이](differences.csv)를 함께 본다.
- 주 비교 (로컬)는 반등 22건과 함정 50건이다. 업종 내 쌍 (로컬)의 _1은 함정, _0은 반등이다. [순위표](ranking.csv)의 concordance는 쌍 안에서 결과가 1인 쪽의 점수가 더 높은 비율을 업종과 월 순으로 평균한 값이다. pooled_auc는 모든 달을 합친 값이다. [연도별 집계](coverage.csv)와 [중앙값](medians.csv)도 제공한다.
- [절대수익 순위](absolute_ranking.csv)와 [지표 차이](absolute_gaps.csv)는 양수와 0 이하를 비교한다. 실현 악화 폭이 비슷한 64쌍 (로컬)의 _1은 양수, _0은 0 이하다. similar는 실현 하락 폭 차이가 1%p 이내인 사후 조건이다.
- [사전 악화 위험 비교](prospective.csv)의 near는 decline_price 차이 10%p 이내, both_high는 양쪽 모두 50% 이상, near_high는 두 조건의 교집합이다. bounce 행은 양의 수익 쪽, direct 행은 함정 쪽의 지표가 높을 때 적중으로 센다. depth는 −r126이다. [사전 고저 점수 비교](initial_selection.csv), 재무 모형 선택 내역 (로컬), [민감도](selection_checks.csv)에서 hi와 lo는 각각 점수가 높은 종목과 낮은 종목이다. 기간별 추정 구간의 lo와 hi는 하한과 상한이다.
