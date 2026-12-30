# 국내 주식과 옵션 운용 연구

국내 주식과 KOSPI 200 옵션을 대상으로 위험을 언제 부담하고 언제 줄일지 연구한다. **주식의 하방위험 프리미엄은 P004**, **옵션의 진입과 청산은 P001 또는 VKOSPI**에서 다룬다.

## 연구별 보고서

| 연구 | 핵심 질문 | 보고서 | 표·코드·검증 |
|---|---|---|---|
| **KOSPI 200 · 커버드콜** | 5% 외가격 콜 매도 시 손실 한도와 꼬리손실을 얼마나 정확히 예측하는가? | [VaR와 ES 연구](research/kospi200-covered-call/README.md) | [모형 비교](research/kospi200-covered-call/tables/R004/summary.csv) · [신호등](research/kospi200-covered-call/tables/R005/summary.csv) |
| **P006 · OTM 커버드 콜** | 행사가와 매도 비율, 롤업 시점에 따라 상승 참여와 하방위험이 어떻게 달라지는가? | [R001–R017 연구 안내](research/p006/README.md) | [양쪽 위험과 선택](research/p006/runs/R017/REPORT.md) · [성과표](research/p006/runs/R017/summary_ko.csv) |
| **P002 · 가치주** | 저평가 폭과 수익성에 따라 Deep과 Shallow의 상대성과가 달라지는가? | [성과 발생 경로](research/korea-value-trap/reports/PC28.md) · [종목 상한 검정](research/korea-value-trap/reports/PC29.md) | [연구 안내](research/korea-value-trap/README.md) · [회귀분석](research/korea-value-trap/reports/PC27.md) |
| **P004 · 주식** | 하락장에서 더 잃는 주식은 평소에 더 버는가? | [하방 베타와 위험 인수의 대가](research/p004/REPORT.md) | [R001–R024 근거](research/p004/EVIDENCE.md) · [작성 안내](research/p004/README.md) |
| **P001 · 옵션** | 국면에 따라 매도를 쉬거나 세타 목표로 청산하면 손실이 줄어드는가? | [국면과 세타 청산 종결 보고서](research/theta/FINAL.md) | [성과표와 그림](research/theta/RESULTS.md) · [R001–R020 검증](research/theta/README.md) |
| **VKOSPI · 옵션** | 변동성 예측으로 월물 진입과 개장 전 환매를 결정할 수 있는가? | [21일·1일 예측 규칙 비교](docs/vkospi.md) | [예측 연구 안내](research/vkospi/README.md) · [성과표](reports/vkospi/summary.csv) |

## 주요 결과

- **P002**　가치주 동적 배분은 고정 50/50 대비 비용 후 연 +1.68%p였다. 종목별 비중을 10%로 제한해 다시 학습하면 같은 상한의 50/50 대비 연 +0.31%p로 줄었다. [상한별 비교](research/korea-value-trap/reports/PC29.md)

- **P004**　107회 월별 진입에서 하방 베타 상위와 하위 집단의 비용 전 손익 차이는 월평균 +25.48bp였다. 일반 베타를 직접 추정해 헤지하면 −37.85bp였다. 두 월평균의 95% 신뢰구간이 모두 0을 포함해 독립적인 보상은 확인하기 어려웠다. [헤지별 원표](research/p004/runs/R022/grid.csv)
- **P001**　세타 목표에 3거래일 연속 미달한 65개 월물에서 100bp 이상 추가 손실 12건은 모두 실현변동성이 높고 미달 폭이 큰 집단에 집중됐다. 이 집단도 32건 중 19건은 더 보유하는 편이 유리했다. [회복과 손실](reports/theta/R018_recovery_risk.csv)
- **VKOSPI**　5% 외가격 옵션의 134개 월물에서 항상 매도의 연복리 수익률은 −1.04%, 21일 예측으로 진입을 제한하면 −2.00%, 1일 예측으로 조기 청산하면 +0.76%였다. 두 규칙 모두 원 연구의 개선 기준을 통과하지 못했다. [비교 기준](docs/reproduction.md#검정과-해석)

## 자료 찾기

[연구별 폴더와 검산 명령](research/README.md) · [P004 주식 연구 검산](research/p004/CHECKS.md) · [옵션 패키지 재현](docs/reproduction.md)

실행 번호는 연구마다 다시 시작한다. 예를 들어 [P001/R020](research/theta/runs/R020/RUN.md)은 옵션 내재변동성 예측, [P004/R020](research/p004/runs/R020/RUN.md)은 주식 정산 검증이다. 인용할 때는 연구 ID와 실행 번호를 함께 쓴다.
