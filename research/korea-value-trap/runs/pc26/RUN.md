# R026 재현 안내

> 아래는 원자료를 보유한 환경의 실행 기록이다. 공개본은 [집계표 검산](../../README.md#검산)을 제공한다.

[보고서](../../reports/PC26.md) · [추정 전 설계](DESIGN.md) · [분석](../../src/pc26.py) · [그래프](../../src/pc26_plot.py) · [독립 검증](../../tests/test_pc26.py)

Korea_Value_Trap 폴더에서 기존 Python 3.12와 .deps로 실행한다. 인터넷이나 DataGuide가 필요 없다. 그림 글꼴은 맑은 고딕이다.

```powershell
python -X utf8 src/pc26.py
python -X utf8 src/pc26_plot.py
python -X utf8 -m unittest discover -s tests
```

첫 명령으로 이 폴더의 CSV와 해시 기록을 다시 쓴다. 재실행 전 입력 해시 (로컬)와 계산 코드·설계·CSV 해시 (로컬)를 별도로 보관하면 새 결과와 비교할 수 있다. R025의 선형 및 비대칭 예측과 일치하는지 계산 중 검사한다.

## 계산과 결과표

- 종목별 자료 (로컬)의 available과 date가 cutoff 이하이고 cutoff가 T보다 이른지 확인한다. 5,432건의 book/cap을 대조했다. DR·DW·SR·SW 각 바구니 내 weight의 합은 1이다. D와 S 안에서 수익성 상·하위를 각각 절반으로 가중한다. 격차 (로컬)의 gap은 두 가중 B/M 비율의 자연로그, geo는 로그 B/M의 가중평균 차이다. G는 이를 10배 한 값이다.
- [거시변수 사전](../macro23/dictionary.csv)과 보유월별 입력 (로컬)을 이용한다. 2016년 4월부터 PC를 다시 추정해 첫 보유월의 과거 12개월을 확보한다. 분포 경계 (로컬)의 through는 과거 분포의 마지막 적용월이다. 설명변수 (로컬)의 side는 하단 −1, 중간 0, 상단 1이고 mid는 중간 더미다. mid 계수는 중간과 양끝 평균의 차이다. mid 계수에 side 계수를 더하면 중간과 하단, 빼면 중간과 상단의 차이다.
- 종속변수 (로컬)는 R025와 동일한 계산 함수를 적용한다. [회귀](regressions.csv)에서 universe=base, sample=all, target=DS, lag=12가 기본이다. lag는 HAC의 시차다. gap_PCj는 (G−5) × PCj다. 주효과가 들어 있어 중심값을 바꾸어도 교호항 검정은 동일하다. [조건별 효과](contrasts.csv)는 다른 축이 0인 경우다. 계수와 수익은 소수 단위다.
- [검정](primary.csv)은 4개 기간과 6개 추가 항 묶음이다. [전체표](joint.csv)는 HAC 3·6·12·24시차와 민감도 결과를 포함한다. p_wild는 제한식의 HC2 조정 잔차에 연속 12개 표준정규 난수 합을 √12로 나눈 가중치를 곱해 부분 R²를 재계산한다. R025의 고정 난수와 4,999회 반복을 사용한다. 검정 24개에 각각 Holm을 적용한 열은 holm_wild와 holm_hac다. [미래 월별 반응](local.csv)과 [과거 신호 지연](scan.csv)은 각각 72개와 156개에 별도 보정했다. holm은 각 표본 또는 각 예측 기간 안에서, holm_all은 파일 전체에서 보정했다.
- 순차 예측 (로컬)은 결과 종료월이 t−2 이내인 자료로만 학습한다. 모든 교호항은 해당 학습 자료의 평균을 뺀 두 변수의 곱으로 새로 만든다. 설명변수를 학습 자료로 표준화하고 절편을 제외한 각 계수에 0.25 × n의 Ridge 벌점을 적용한다. [예측 점수](scores.csv)의 기본 조건은 universe=base, train=36, ref=history, sample=all이다. R²는 1에서 모형 제곱오차 합을 기준 예측 제곱오차 합으로 나눈 값을 뺀다.
- [성과](policies.csv)의 기본 조건은 universe=base, train=36, ref=fixed, bp=10, sample=all이다. annual은 비용 후 차이의 월평균 × 12다. 비중은 0.5 + 0.25 × clip((예측−과거평균)/과거표준편차, −1, 1)의 최근 h개월 평균이다. 초기에는 직전 미결정분을 0.5로 채운다. [월별 원장](ledger.csv)의 gap은 매수·매도 각 10bp 후 고정 50/50 대비 차이다. 종목 기여 (로컬)는 6개월 모형의 비용 전 월별 차이를 분해한다. 표본 변경 시 before2026과 no_feb26은 평가 필터다. ex_electronics와 equal_sector는 포트폴리오 구성부터 다시 추정한다.

## 사후 진단의 구분

[추가 검정](diagnostics.csv), [6개월 간격의 시작월 여섯 가지](nonoverlap.csv), [2026년 이전 반응](local_before2026.csv)과 term_only, credit_only, delay3, level_add_term, level_add_delay는 결과를 확인하면서 추가했다. level_add는 PC·절댓값·G, level_add_term은 이에 장단기차의 side와 mid를 더한 식이다. level_add_delay는 level_add에 3개월 전 세 PC를 더했다. 사후 조합에 독립된 검증 기간은 없다.

전용 7개 포함 전체 128개 테스트가 통과했다. 해시, 재무자료 기준일과 격차, 금리 경계와 PC 시차, 부분 R²와 HAC 통계량, Holm 보정, 순차 Ridge 재계산, 미래 수익 변경 불변성, 비중·비용·종목별 기여를 검증했다.
