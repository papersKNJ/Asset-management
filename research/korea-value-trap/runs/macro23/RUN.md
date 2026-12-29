# R023 재현 안내

> 아래는 원자료를 보유한 환경의 실행 기록이다. 공개본은 [집계표 검산](../../README.md#검산)을 제공한다.

[보고서](../../reports/MACRO23.md) · [검정 설계](DESIGN.md) · [분석](../../src/macro23.py) · [자료 조회](../../src/macro_source.py) · [전용 테스트](../../tests/test_macro23.py)

프로젝트 루트에서 Windows Python 3.12와 기존 .deps 환경을 사용한다. [패키지](../../requirements.txt)와 맑은 고딕을 사용했다. 아래 명령은 저장된 ECOS 자료와 이전 연구 결과만 읽는다.

```powershell
python -X utf8 src/macro23.py
python -X utf8 src/macro23_plot.py
python -X utf8 -m unittest discover -s tests
```

첫 명령은 현재 폴더의 결과 CSV와 해시 목록을 갱신한다. 입력 해시 (로컬)와 버전 목록 (로컬)을 별도로 보관하면 시점 간 대조가 가능하다. 프로그램은 이전 월별 원장 (로컬), 보유종목과 업종 자료를 해당 단계의 해시와 대조한다. ECOS 원본은 data/raw/ecos/wide/m_*.json이다. 공식 API의 통계 코드와 단위는 [출처 표](sources.csv)에 있다. 원본이 없는 경우 ECOS_API_KEY 환경변수를 설정한 환경에서 python -X utf8 src/macro_source.py data를 실행하면 항목 목록 (로컬)에 있는 미저장 파일만 받는다. 수집일이 달라지면 원자료가 개정될 수 있다.

## 결과 읽기

- [입력 변수](dictionary.csv)의 lag는 보유월에서 뺄 월수다. 학습 입력 (로컬)의 holding_month가 투자월이며 최초 행은 2008년 9월이다. [월별 적재량](loadings.csv)의 observed는 원자료 관측월이고 trained_through는 그 변수의 추정에 쓰인 마지막 관측월이다. w1~w3는 단위 고유벡터 계수, contribution은 PC1의 표준화 점수에 대한 기여다.
- [신호](signals.csv)의 wide는 15개 PC1, legacy는 기존 4개, same_start는 4개 지표의 추정 시작월을 새 모형과 맞춘 경우다. three_pc는 고정 방향 벡터의 상위 세 축 투영, equal은 같은 방향 벡터의 단순 합산이다. omit은 부문별 제외 검정이다.
- [전략 비교](comparisons.csv)는 universe=base, bp=10, lag=12, sample=all이 기준이다. binary는 75분위수 초과 시 축소, smooth는 연속식이다. ref=fixed는 Deep 50%, mean은 비교하는 정책 자체의 103개월 평균 Deep 비중, prior는 직전까지의 평균 비중이다. 첫 prior는 50%다. 부분기간을 제외할 때도 mean은 고정했다. annual, lo, hi는 소수 단위의 연환산 차이와 95% 구간이다.
- 종목별 거래를 합산한 월별 원장 (로컬)의 gross는 비용 전 총수익, turn은 매수·매도 합계다. 매월 gross에서 turn × bp ÷ 10,000을 빼면 순수익이 된다. 전기·전자 제외 (로컬)와 업종 동일 가중 (로컬)도 두 정책의 거래대금을 각각 다시 계산했다.
- [회귀](regressions.csv)는 stage=A가 월별 사전 신호 회귀, B가 정책 순격차에 대한 요인 회귀다. 표준오차는 잔차 영향함수를 달력에 정렬해 계산했다. A의 all은 109개월, common은 103개월, B의 all은 103개월이다. A의 blocks는 부문별 표준화 지표에 stress 부호를 곱한 단순평균이다. DDD는 수익성 상위 D−S에서 하위 D−S를 뺀 값이다. FF5M은 국내 5요인과 모멘텀을 넣고 차이 수익에 RF를 재차 차감하지 않는다.
- [구간별 점검](episodes.csv)의 sum_net은 고신호 구간에 관찰된 비용 후 차이의 산술합이다. omit_annual은 해당 구간의 관측치를 뺀 나머지의 연환산 차이다. [예측력](forecast_scores.csv)은 같은 월의 과거 평균 또는 기존 모형 대비 평균제곱오차 감소 비율을 쓴다.

전용 검증 6개를 포함해 105개 테스트가 통과했다. 미래 원자료 변경 불변성, 시차와 금리차, 직접 계산한 상관행렬의 고유방정식, 월별 비용과 구간 제외, 순차 예측 및 파일 해시를 점검했다. 최초 발표본의 보존 여부나 실체결은 별개의 제약이다.
