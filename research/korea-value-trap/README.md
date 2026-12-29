# 한국 가치주 연구 · Deep Value와 Shallow Value

KOSPI 비금융 보통주에서 같은 업종 안의 B/M 상위 약 20%를 Deep, 다음 20%를 Shallow로 분류했다. **어떤 할인 폭과 경기 여건에서 더 싼 주식이 반등하는가?** 2017년 5월~2026년 11월의 월별 포트폴리오와 개별 기업을 분석했다.

[**R027 회귀분석 보고서**](reports/PC27.md) · [**R026 비중배분 연구**](reports/PC26.md) · [주요 11개 검정](runs/pc27/primary.csv) · [분석 코드](src/) · [검산](#검산)

![국내 가치주 전략의 위험조정 성과와 수익성별 상대수익](runs/pc27/pc27.png)

## 결과를 읽는 순서

| 질문 | 보고서 | 근거 |
|---|---|---|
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

[검산 코드](verify.py)는 집계된 월별 배분 수익과 비용에서 연 차이를 계산하고, 6요인 기여도 합계와 대조한다. 월별 횡단면 기울기에서 Fama–MacBeth 평균과 달력 기준 HAC 12시차 표준오차를 다시 구하고 주요 11개 검정의 Holm 보정값을 확인한다. 표의 수익률은 소수 단위다.

## 자료와 재현 범위

- KRX·KIND, DART 공시와 [DartLab 재무자료](https://huggingface.co/datasets/eddmpython/dartlab-data), 한국은행 [ECOS](https://ecos.bok.or.kr/), [Woo의 국내 주식 팩터](https://github.com/jihwanw/korea-fama-french-factors-)를 이용했다. DataGuide는 사용하지 않았다.
- 이 폴더에는 연구 보고서, 그림, 분석·검증 코드와 집계표를 담았다. 종목별 시세·공시 원본·기업 패널·개별 주문, 공급자 팩터 시계열, 인증정보는 제외했다. 문서에서 ‘로컬’은 원 연구 환경에서만 참조할 수 있는 항목이다.
- [원 연구 실행 기록](runs/pc27/RUN.md), [의존성](requirements.txt), [전체 연구용 테스트](tests/)는 입력을 보유한 환경을 기준으로 한다. 공개 집계표만으로 원자료부터의 백테스트를 재실행할 수 없다. 초기 보고서는 각 단계 당시의 기록이며, 최근 판단은 R027에 담았다.
