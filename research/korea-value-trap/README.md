# 한국 가치주 연구 · Deep Value와 Shallow Value

KOSPI 비금융 보통주에서 같은 업종 안의 B/M 상위 약 20%를 Deep, 다음 20%를 Shallow로 분류했다. **어떤 할인 폭과 경기 여건에서 더 싼 주식이 반등하는가?** 2017년 5월~2026년 11월의 월별 포트폴리오와 개별 기업을 분석했다.

[**R028 성과 발생 경로**](reports/PC28.md) · [**R029 종목 상한 검정**](reports/PC29.md) · [R027 회귀분석](reports/PC27.md) · [분석 코드](src/) · [검산](#검산)

평가 격차와 금리차를 더한 모형은 기존 모형보다 연 1.12%p 앞섰다. 개선분 가운데 1.05%p가 2026년에 집중됐고, Deep 반등 6개월의 기여는 −0.18%p였다. 종목별 상한 10·15·20%를 적용해 다시 학습하면 세 경우 모두 과거 평균보다 6개월 예측오차가 컸다.

![비중 축소 대조군과 성과 경로, 종목 상한별 상대성과 및 예측력](runs/pc28/pc28.png)

## 결과를 읽는 순서

| 질문 | 보고서 | 근거 |
|---|---|---|
| 종목별 비중을 제한하면 예측력이 유지되나? | [R029 집중도 통제](reports/PC29.md) | [상한별 검정](runs/pc29/main.csv) · [순차 예측](runs/pc29/forecasts.csv) · [배분 성과](runs/pc28/policy.csv) |
| 추가 변수는 반등을 잡았나, 과도한 비중을 줄였나? | [R028 성과 발생 경로](reports/PC28.md) | [축소 대조군](runs/pc28/primary.csv) · [경로별 기여](runs/pc28/paths.csv) · [공통 설계](runs/pc28/DESIGN.md) |
| 위험요인을 조정하면 배분 성과가 얼마나 남는가? | [R027 Fama–French와 Fama–MacBeth](reports/PC27.md) | [알파](runs/pc27/alpha.csv) · [월별 횡단면 계수의 평균](runs/pc27/fmb.csv) · [고정효과](runs/pc27/fixed.csv) |
| 금리차와 평가 격차가 배분에 유용했나? | [R026 금융환경·시차·평가 격차](reports/PC26.md) | [예측](runs/pc26/scores.csv) · [비용 후 비교](runs/pc26/policies.csv) |
| 예측 기간과 비대칭성이 결과를 바꾸나? | [R025 비선형성](reports/PC25.md) · [R024 개별·동시 회귀](reports/PC24.md) | [R025 검정](runs/pc25/primary.csv) · [R024 회귀](runs/pc24/regressions.csv) |
| 거시 지표를 어떻게 구성했나? | [R023 지표 15개](reports/MACRO23.md) · [R022 금리 PCA](reports/ALLOCATION.md) | [변수 사전](runs/macro23/dictionary.csv) · [가중치](runs/macro23/summary_loadings.csv) |
| 실적 악화가 구조적인지 구분할 수 있나? | [투자 확대 이후](reports/SEQUENCE.md) · [악화 원인](reports/DRIVERS.md) · [지속성](reports/DURABILITY.md) | [반등](reports/REBOUND.md) · [사전 식별](reports/IDENTIFICATION.md) |
| 가치 함정과 수익률을 어떻게 측정했나? | [기초 분석](reports/CORE.md) · [총수익 복원](reports/CONTINUATION.md) · [체결 진단](reports/EXECUTION.md) | [기초 가설](HYPOTHESES.md) · [설계](DESIGN.md) |

고정 50/50과 비교한 사후 선택 모형의 51개월 비용 후 초과성과는 연 +1.68%p였다. 6요인 알파는 연 +1.10%p로 95% 구간이 −0.66~+2.86%p였고, 전기·전자 제외 시 +0.07%p로 낮아졌다. 업종 집중, 중첩 관측, 모형 선택과 공표자료 수정 가능성을 함께 고려해야 한다. [R027 설계](runs/pc27/DESIGN.md)와 [연구 한계](reports/PC27.md)를 참고할 수 있다.

## 검산

저장소 최상위에서 Python 3.12 표준 라이브러리로 실행한다.

```bash
python research/korea-value-trap/verify.py
```

[검산 코드](verify.py)는 집계된 월별 배분 수익과 비용에서 연 차이를 계산하고, 6요인 기여도 합계와 대조한다. 월별 횡단면 기울기에서 Fama–MacBeth 평균과 달력 기준 HAC 12시차 표준오차를 다시 구하고 주요 11개 검정의 Holm 보정값을 확인한다. R028의 비중 축소식과 손익 분해, R029의 상한 준수와 비교 표본 수, 모의검정의 다중비교 보정도 검산한다. 표의 수익률은 소수 단위다.

## 자료와 재현 범위

- KRX·KIND, DART 공시와 [DartLab 재무자료](https://huggingface.co/datasets/eddmpython/dartlab-data), 한국은행 [ECOS](https://ecos.bok.or.kr/), [Woo의 국내 주식 팩터](https://github.com/jihwanw/korea-fama-french-factors-)를 이용했다. DataGuide는 사용하지 않았다.
- 이 폴더에는 연구 보고서, 그림, 분석·검증 코드와 집계표를 담았다. 종목별 시세·공시 원본·기업 패널·개별 주문, 공급자 팩터 시계열, 인증정보는 제외했다. 문서에서 ‘로컬’은 원 연구 환경에서만 참조할 수 있는 항목이다.
- [R028·R029 실행 기록](runs/pc28/RUN.md), [의존성](requirements.txt), [전체 연구용 테스트](tests/)는 입력을 보유한 환경을 기준으로 한다. 공개 집계표만으로 원자료부터의 백테스트를 재실행할 수 없다. 초기 보고서는 각 단계 당시의 기록이며, 최근 판단은 R028과 R029에 담았다.
