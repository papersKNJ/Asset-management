# KOSPI 200 월물 옵션 양매도 연구

**언제 매도를 쉬고, 이미 판 옵션은 언제 되사야 할까?** 같은 질문을 기초자산의 국면과 VKOSPI 예측으로 나누어 살펴본다. 두 연구 모두 외가격 콜과 풋을 한 계약씩 매도한다. 별도 델타 헤지는 없다.

| 연구 | 비교 설계 | 평가 월물 | 검토 자료 |
|---|---|---:|---|
| 기초자산 국면 | 진입 필터 × 국면 전환 청산 또는 세타 청산 | 5% OTM 133개, 10% OTM 131개 | [설계와 해석](docs/regime.md) · [성과표](reports/regime/summary.csv) · [실행 순서](src/strangle/regime/study.py) |
| VKOSPI 예측 | 21일 예측으로 월물 선택, 1일 예측으로 개장 전 청산·재진입 | 5%와 10% OTM 각 134개 | [설계와 해석](docs/vkospi.md) · [성과표](reports/vkospi/summary.csv) · [실행 순서](src/strangle/vkospi/study.py) |

평가 기간은 2015-08-17 롤일부터 2026-10-08 만기까지다. 국면 연구는 미체결 월물을 제외한 선정 결과를 받는다. VKOSPI 연구는 최근방 거래 행사가로 대체한다. 그래서 같은 5% OTM이라도 항상 매도 기준의 연복리 수익률이 각각 −1.72%와 −1.04%다. **전략은 각 연구 안에서 같은 월물의 기준 전략과 비교한다.**

## 먼저 볼 결과

- **국면 연구**에서 실현변동성 필터와 세타 청산을 함께 적용하면 133개 중 41개 월물에 진입한다. 연복리 수익률은 2.79%, 현금은 2.11%다. 현금보다 수익률이 낮았던 월물이 2개뿐이라 Sortino 7.51은 소수의 관측치에 크게 좌우된다. [청산별 비교](reports/regime/theta.csv)와 [비용 변화](reports/regime/costs.csv)를 함께 본다.
- **VKOSPI 연구**에서 Ridge 21일 예측으로 매도를 쉬는 규칙의 5% OTM 연복리 수익률은 −2.00%였다. 1일 예측의 상위 5%에서 청산하고 재진입하지 않으면 0.76%였다. 두 규칙 모두 [원 연구의 개선 기준](docs/reproduction.md#검정과-해석)을 충족하지 못했다.

기본 결과는 거래비용 0의 탐색적 백테스트다. 모델 선택과 평가 구간이 겹치며 일부 체결 가정은 당일 거래 여부를 사후에 사용한다. 실시간 운용 가능성이나 미관측 기간 성과를 입증하지 않는다.

## 세타 청산 후속 연구

**[P001 종결 보고서 · R001~R018](research/theta/FINAL.md)** · [R009~R018 연구별 결과와 코드](research/theta/README.md#분석-이력) · [최종 전략 비교](reports/theta/R018_performance.csv)

3거래일 연속 목표에 미달한 65개 중 100bp 이상 추가 손실 12건이 모두 실현변동성이 높고 미달 폭이 큰 집단에 속했다. 후기 68개 월물에서 같은 사전 비중으로 비교하면 상태별 손절은 8일 고정 청산보다 최악 4개 평균 손익을 60.77bp 개선했지만 일률적 손절보다는 4.96bp 낮았다. [상세 결과와 한계](research/theta/runs/R018/RUN.md)를 함께 본다.

[5% OTM 133주기 분석](docs/theta-review.md)에서 시간가치와 IV 기여, 목표 산출 기준, 익일 환매 손익을 비교했다. 목표와 재평가의 IV를 일치시키자 시간만 경과한 가상 경로의 첫날 발동은 115건에서 54건으로 줄었다. 실제 시장가격으로 목표만 바꾸면 전체 발동은 89건에서 82건으로 바뀐다. [실험별 코드](research/theta/README.md)와 [공개 집계표](reports/theta)를 함께 검토할 수 있다.

```bash
python research/theta/review.py
```

## 데이터 없이 실행하기

Python 3.12 가상환경에서 저장소 루트를 기준으로 실행한다.

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
python examples/one_cycle.py
python -m pytest -q
```

[5거래일 예제](examples/one_cycle.py)는 가상 시세로 실제 선정·체결 함수를 호출한다. 두 다리를 2포인트에 팔고 만기 지급액이 5라면 손익은 −3이다. 중간에 0.9에 되사면 +1.1, 이후 3에 다시 팔면 최종 손익은 −0.9다. 이 계산으로 신호 발생일과 실제 체결일, 재진입에 따른 추가 노출을 확인할 수 있다.

## 코드 검토 순서

1. [행사가와 현금흐름](src/strangle/portfolio.py)에서 월물 손익과 일별 NAV가 연결되는 방식을 확인한다.
2. [국면 신호](src/strangle/regime/signals.py)와 [예측 신호](src/strangle/vkospi/signals.py)에서 주문 직전에 사용 가능한 정보를 확인한다.
3. [국면 전환](src/strangle/regime/execution.py), [세타 청산](src/strangle/regime/theta.py), [개장 전 청산](src/strangle/vkospi/preopen.py)에서 주문과 결측 호가 처리를 비교한다.
4. [성과 지표](src/strangle/metrics.py), [통계 검정](src/strangle/inference.py), [테스트](tests)에서 현금 대비 초과수익과 위험, 재표집 방식을 확인한다.

[전체 재현 절차와 입력 명세](docs/reproduction.md)에는 원본 노트북에서 CSV를 한 번 추출하는 방법과 재실행·검증 명령을 정리했다. 공개 저장소에는 입력 시세, 예측 시계열, 원본 노트북과 월물별 거래 기록을 포함하지 않는다. [공개 결과표](reports)는 집계치만 담는다.
