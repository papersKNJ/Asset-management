# P004  |  보고서 표와 연구 이력

[보고서](REPORT.md) · [숫자 대조와 정정](CHECKS.md) · [가설 H001–H017](HYPOTHESES.md) · [주장 C001–C021](CLAIMS.md)

## 보고서 수치를 원표에서 찾는 법

| 위치 | 원표와 행 선택 | 읽을 열 |
|---|---|---|
| 실현 노출 | [R021 exposure](runs/R021/exposure.csv) expanded | q1_down, q5_down, gap |
| 표 1 | [R021 tests](runs/R021/tests.csv) block=6, expanded / historical / confirmation | raw 전체, hedged 종목별 헤지, spread 완전표본, delta 상대 하방 계수. estimate, low, high |
| 가설별 판정 | [R021 holm](runs/R021/holm.csv)와 [R022 holm](runs/R022/holm.csv) expanded, block=6 | adj1, adj2. R022는 H001을 보강한 별도 검정군이다. adj13은 과잉 헤지 개선 |
| 표 2 | [R022 grid](runs/R022/grid.csv)와 [tails](runs/R022/tails.csv) expanded, raw 0배 / ols252·direct252 1배, frac=0.05 | beta, mean_bp, mean_low, mean_high 및 normal, win, crash, loss_share |
| 그림 1 | [R021 tests](runs/R021/tests.csv) hedged, [R022 tests](runs/R022/tests.csv) raw와 controlled, block=6 | normal_bp는 그대로, crash_loss_bp는 손실을 손익으로 바꿔 부호와 구간 양끝을 반전 |
| 표 3 | [R023 lp](runs/R023/lp.csv) month, main, h=0과 3 | foreign, institution, individual, margin, credit의 effect. raw와 controlled 비교 |
| 업종 동행 | [R023 sectors](runs/R023/sectors.csv) joint, controlled, h=0, industry | effect, adj. 주도 업종의 사후 비교 |
| 표 4와 그림 2 | [R024 lp](runs/R024/lp.csv) base, hhi, h=6 | universe는 지표, portfolio는 보유 범위. both 양사 제외, common 업종 확인, neutral 산업 중립. 차이의 구간은 [paired](runs/R024/paired.csv) |
| 표 5 | [R024 dl](runs/R024/dl.csv) both, neutral, hhi, lags=6, current=False 및 [state](runs/R024/state.csv) both_hhi, neutral, h=6, pnl | effect, low, high. up_minus_down은 상승과 그 외 국면 사이 차이 |
| 보유·거래 변화 | [R024 reallocation](runs/R024/reallocation.csv) both, h=6 | turn 거래대금, cap 시총, util 한도소진율. 단위 %p |

## R001–R024 실행별 찾아보기

실행명은 당시 기록으로 연결된다. 최신 수치가 필요한 경우 R021~R024를 먼저 사용한다. R007~R019의 실측·보완 표본은 서로 겹치며 최종 장기 표본과 다르다.

| 실행 | 맡은 질문과 핵심 결과 | 근거 |
|---|---|---|
| [R001](runs/R001/RUN.md) | 공개 자료로 시세와 지수 이력을 어디까지 얻을 수 있는가 | [검토](reviews/R001.md) |
| [R002](runs/R002/RUN.md) | 공지·보도로 과거 구성 후보 25개월을 시범 복원 | [검토](reviews/R002.md) |
| [R003](runs/R003/RUN.md) | 192개월의 월말 후보 38,432건, 코드 384개로 확대 | [검토](reviews/R003.md) |
| [R004](runs/R004/FINAL.md) | 배당과 기업행동 공시 점검. 계좌 현금흐름과 구분 | [검토](reviews/R004.md) |
| [R005](runs/R005/RUN.md) | 정지와 권리를 반영한 종목 총수익률 구성 | [로직](src/returns5.py) |
| [R006](runs/R006/RUN.md) | 초기 시장 총수익률 실측·보완 분리, 월말 베타 추정 | [로직](src/beta6.py) |
| [R007](runs/R007/RUN.md) | 하방 베타 5분위 동일가중, 초기 59개월의 음의 격차 | [결과](runs/R007/result.csv) |
| [R008](runs/R008/RUN.md) | 기업 특성 통제, 초기 하방 베타 기울기 불확실 | [회귀표](runs/R008/results.csv) |
| [R009](runs/R009/RUN.md) | 급락일 손실 집중은 시장 헤지에 민감 | [분해](runs/R009/summary.csv) |
| [R010](runs/R010/RUN.md) | 변동성·모멘텀·거래대금에 따른 차이는 표본에 민감 | [검정](runs/R010/tests.csv) |
| [R011](runs/R011/RUN.md) | 충격 방향·강도별 1~60일 경로, 극단 사례 부족 | [경로](runs/R011/summary.csv) |
| [R012](runs/R012/RUN.md) | 사후 반전과 추가 하락의 격차가 헤지 후 축소 | [비교](runs/R012/summary.csv) |
| [R013](runs/R013/RUN.md) | 하락 확산 지표가 반전 예측을 안정적으로 개선하지 못함 | [오차](runs/R013/scores.csv) |
| [R014](runs/R014/RUN.md) | 트리 평균의 표본 외 오차가 과거 평균보다 큼 | [예측 비교](runs/R014/tests.csv) |
| [R015](runs/R015/RUN.md) | 5일 변동성·손실확률·분위수·ES 예측 비교 | [이중 기준](runs/R015/tests.csv) |
| [R016](runs/R016/RUN.md) | 위험예산별 비중 조절의 순샤프 개선 근거 부족 | [비교](runs/R016/tests.csv) |
| [R017](runs/R017/RUN.md) | 규모·유동성·재무·모멘텀별 이질성 탐색 | [검정](runs/R017/tests.csv) |
| [R018](runs/R018/RUN.md) | 모멘텀 × 하방 베타 25개 조합의 산업 중립화 | [행렬](runs/R018/matrix.csv) |
| [R019](runs/R019/RUN.md) | 기존 모멘텀 대비 추가 가치와 손익 집중 | [검정](runs/R019/tests.csv) |
| [R020](runs/R020/RUN.md) | 청산 제약·정산 차액과 표본 제외 효과 분리 | [재검정](runs/R020/tests.csv) |
| [R021](runs/R021/RUN.md) | KRX 공식 TR 확장, 107개월 주표본에서 두 가설 재검정 | [검산](reviews/R021.md) |
| [R022](runs/R022/RUN.md) | 직접 추정으로 과잉 헤지 완화, 보험형 손익 재검토 | [검산](reviews/R022.md) |
| [R023](runs/R023/RUN.md) | 수급·신용·산업 순환과 손익의 동행과 시차 분리 | [검산](reviews/R023.md) |
| [R024](runs/R024/RUN.md) | 삼성전자·SK하이닉스 및 산업 효과, 자금 재배분 검증 | [검산](reviews/R024.md) |

## 자주 나오는 질문

**시장 헤지를 하면 원하는 하방 노출도 사라지는가?** 일반 베타와 하방 베타는 서로 관련된다. 헤지 전후 차이는 시장 노출을 함께 부담할 때와 줄일 때의 비교다. 어떤 성분이 보상을 만든다는 인과 분해에는 추가 식별이 필요하다.

**헤지 후 평균이 음수인데 역방향 전략은 유효한가?** 주표본의 직접 추정 헤지 구간은 양수도 포함한다. 반대 방향의 사전 가설, 차입 가능성, 비용을 따로 검증하지 않았다.

**집중도가 오른 뒤 6개월 수익이 양수인데 왜 재배분으로 단정하지 않는가?** 시가총액 변화와 순매수는 다르다. 산업 중립 추정 구간이 0을 포함하며 고정 종목들의 거래와 외국인 보유 지표도 한 방향으로 움직이지 않았다.
