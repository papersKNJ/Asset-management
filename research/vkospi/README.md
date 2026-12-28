# VKOSPI · 변동성 예측을 이용한 옵션 양매도

[전체 연구](../../README.md) · [분석 보고서](../../docs/vkospi.md) · [요약 성과표](../../reports/vkospi/summary.csv) · [재현 절차](../../docs/reproduction.md)

KOSPI 200 외가격 콜과 풋을 한 계약씩 매도한다. 외부에서 생성한 VKOSPI 예측을 주문으로 바꿨을 때의 성과를 평가했다. 예측 모형의 학습 과정은 이 연구의 검증 범위에서 제외했다.

| 의사결정 | 무엇을 비교했나 | 원표 |
|---|---|---|
| 월물 선택 | 21일 예측이 상승을 가리킬 때 해당 월물을 건너뛰는 DIFF | [월물 선택](../../reports/vkospi/monthly.csv) |
| 개장 전 환매 | 1일 예측 변화가 클 때의 청산과 재진입 여부를 나눈 PRE | [개장 전 거래](../../reports/vkospi/preopen.csv) |
| 사후 점검 | 반전 조건을 추가한 비교 | [사후 대조군](../../reports/vkospi/reversal_posthoc.csv) |

## P001과 기준 수익률이 다른 이유

두 옵션 연구의 평가 범위는 2015-08-17 롤일부터 2026-10-08 만기까지다. 둘 다 별도 델타 헤지가 없다. 5% 외가격에서 **항상 매도**의 연복리 수익률이 달라지는 이유는 행사가를 고르는 방식에 있다.

| 연구 | 미체결 월물 처리 | 5% 표본 | 10% 표본 | 5% 항상 매도 |
|---|---|---:|---:|---:|
| [VKOSPI](../../docs/vkospi.md) | 거래 가능한 최근방 행사가로 대체 | 134 | 134 | −1.04% |
| [P001 초기 국면 연구](../../docs/regime.md) | 미체결 월물을 제외한 선정 결과 사용 | 133 | 131 | −1.72% |

겹치는 5% 표본 133개에서 기준 수익률은 일치했다. 각 규칙의 효과는 각 연구 안에서 동일한 월물의 기준 전략과 비교한다. [P001 원표](../../reports/regime/summary.csv) · [VKOSPI 원표](../../reports/vkospi/summary.csv)

## 구현 확인 순서

[행사가 선정](../../src/strangle/vkospi/selection.py) → [신호 생성](../../src/strangle/vkospi/signals.py) → [환매와 재진입](../../src/strangle/vkospi/preopen.py) → [연구 실행](../../src/strangle/vkospi/study.py)

원본 입력과 예측 시계열은 공개 범위에서 제외했다. [입력 명세와 옵션 테스트](../../docs/reproduction.md)에서 재실행 조건을 확인할 수 있다.
