# KOSPI 200 월물 5% 외가격 커버드콜의 VaR와 ES

콜 매도 포지션의 감마를 반영하면 하루 손실 한도를 넘는 날이 얼마나 줄어드는가? 등가중 방식에서 99% 한도를 넘은 날은 **델타 정규 89일에서 델타 감마 75일로 감소**했다. 두 모형 모두 목표 초과율 1%를 웃돌았다.

이명준의 「옵션리스크(VaR) 측정기법 및 적정성 평가에 관한 연구」에서 사용한 비선형 모형 네 가지를 커버드콜에 적용했다. 원 연구는 스트랭글을 다룬다. 델타 정규 비교와 ES 평가는 여기서 추가했다.

## 표본과 운용

2015년 8월 13일부터 2026년 11월 6일까지 2,754거래일에 걸쳐 135회 구성했다. 월물 만기일 KOSPI 200 종가의 105%에 가장 가까운 외가격 콜 두 종목을 같은 수량으로 매도한다. 총 명목은 현물의 100%다. 최초 1,000포인트에서 시작해 프리미엄은 전일 CD 91일물 금리로 경과일만큼 적립하고 만기 정산 후 현물에 재투자한다.

주 분석은 가격지수와 거래 종가를 사용한다. 두 콜 중 하나라도 종가가 없는 49일은 평가액을 비웠다. 250일 추정창, 일별 손익 결측, 초기 적률 추정 조건을 적용해 **2016년 8월 24일부터 2026년 11월 6일까지 2,426일**을 공통 검증했다. 종가 확정 뒤 같은 종가에 매도한다고 가정한다. 거래비용·증거금·정수 계약 제약을 생략했고 2026년에 결측이 집중됐다.

## 1일 99% 결과

| 모형 | 등가중 초과율 | EWMA 초과율 | EWMA 평균 ES |
|---|---:|---:|---:|
| Delta-Normal | 3.67% | 3.42% | 2.71% |
| Delta-Gamma | 3.09% | 2.76% | 3.03% |
| Cornish-Fisher | 1.81% | 1.65% | 5.28% |
| Partial Monte Carlo | 3.01% | 2.68% | 3.06% |
| Full Monte Carlo | 3.30% | 2.89% | 2.96% |

EWMA는 λ=0.94다. ES는 일별 예측치를 당시 순자산으로 나눈 비율의 평균이다. EWMA Cornish-Fisher의 초과 건수는 40건으로 가장 적지만 2026년 평균 ES가 18.15%로 상승했다. 초과 빈도와 한도 크기를 함께 볼 필요가 있다.

[바젤 MAR32](https://www.bis.org/committees/bcbs/basel-framework/standard/mar/32/inforce/2023-01-01/published/2020-03-27) 구간을 연구용 단일 손익에 적용했다. 마지막 250거래일에는 손익 결측만 50건이다. 유효 손익 250개로 기간을 늘려도 열 조합 모두 10회 이상 초과했다. ES는 99%와 97.5% 모두 하루 기준이다.

## 분석별 자료

| 단계 | 코드와 집계표 | 해석 |
|---|---|---|
| R003 | [일별 노출](src/empirical.py) · [대조표](tables/R003/summary.csv) | 공표 지수 손익을 사용한 초기 비교 |
| R004 | [종가 원장](src/close_only.py) · [VaR](tables/R004/summary.csv) · [구간](tables/R004/ci.csv) | 주 분석. PF는 비율, 평균 한도는 % |
| R005 | [신호등](tables/R005/summary.csv) · [분기 말](tables/R005/quarterly.csv) | 거래일 기준과 유효 손익 기준, 논문식 환산을 구분 |
| R006 | [ES](tables/R006/summary.csv) · [민감도](tables/R006/sensitivity.csv) | hit 열은 각 모형의 초과일에 한정. gap은 VaR에 실제 초과손실을 꼬리확률로 나눠 더한 뒤 ES를 차감한 값의 순자산 대비 평균 |
| R007 | [손익 분해](tables/R007/summary.csv) | EWMA Cornish-Fisher 초과일의 사후 분류 |
| R008 | [성과](tables/R008/summary.csv) · [손익 원천](tables/R008/sources.csv) | 별도 총수익지수 분석. P0 현물, P1 전액 매도, P2 절반 매도, P3 변동성을 맞춘 현물·현금 조합. P3의 전체 표본 비중은 사후 추정 |

## 검산과 실행

이 폴더에서 Python 3.12로 실행한다. 첫 명령은 표준 라이브러리만 사용한다. 공개 테스트에서는 비공개 원장 대신 합성 사례를 사용한다.

~~~sh
python verify.py
python -m pip install -r requirements.txt
python -m unittest discover -s tests
~~~

실증 분석에는 별도 KRX 및 한국은행 ECOS 정제 자료가 필요하다. 원시 시세, 계약별 원장, 일별 예측, 문헌 PDF는 배포하지 않는다. 아래 명령은 정제본이 준비된 경우에만 실행한다. 작업 디렉터리의 runs 폴더에 새 결과가 생성된다. 배포된 집계표는 tables에 있다.

- 입력 루트의 data/interim 아래에 k200_ohlc.parquet, cc_index.parquet, rates.parquet, k200_options.parquet을 둔다. R008은 aux_index.parquet도 사용한다.
- [입력 처리](src/empirical.py)의 prepare에서 열 이름과 필터를 확인할 수 있다. 현물과 금리의 인덱스는 거래일, IV와 금리는 퍼센트 단위다. 월물 콜 키는 date, expiry, strike다. R003에서 대용 평가가는 표시하며 R004는 거래 종가만 남긴다.
- R004에서 R003의 동일 시나리오 손익을 수량에 맞춰 환산하고 새 원장의 손실률로 Cornish-Fisher 적률을 다시 구한다. MC는 10만 경로, 시드 42, IV 고정, 배당률 0이다.

~~~sh
python -c "from pathlib import Path; [Path(f'runs/R{i:03}').mkdir(parents=True, exist_ok=True) for i in range(3,9)]"
python -m src.empirical INPUT_ROOT runs/R003
python -m src.review runs/R003
python -m src.close_only runs/R003 runs/R004
python -m src.traffic_light runs/R004 runs/R005
python -m src.risk.es runs/R004 runs/R006
python -m src.risk.es_checks runs/R006
python -m src.attribution INPUT_ROOT runs/R007
python -m src.strategy INPUT_ROOT runs/R008
~~~
## 후속 분석 R009–R014

선도와 IV 위험을 추가했을 때의 차이는 IV 보완일에 집중됐다. 전체 2,426일에서 EWMA Full MC의 초과는 R011의 68건에서 R012의 62건으로 줄었다. 이 중 5건이 IV 보완일이다. 두 콜 모두 거래소 IV가 있는 2,378일에서는 54건에서 53건으로 줄었다.

### 예측일 두 콜 모두 거래소 IV가 있는 표본

아래는 1일 99% EWMA VaR 초과 건수다. 1%에 해당하는 기대 건수는 23.78건이다. R013은 같은 날짜에서 세 버전을 비교하며 R014는 R012의 추정창까지 필터링한다.

| 방법 | R004 현물 | R011 내재 선도 | R012 결합 위험 | R014 공동 추정만 제외 | R014 전체 제외 |
|---|---:|---:|---:|---:|---:|
| Delta-normal | 65 | 64 | 58 | 58 | 56 |
| Delta-gamma | 53 | 52 | 51 | 51 | 49 |
| Cornish–Fisher | 26 | 24 | 20 | 20 | 20 |
| Partial MC | 51 | 50 | 50 | 50 | 49 |
| Full MC | 54 | 54 | 53 | 53 | 52 |

R011 Cornish–Fisher의 1.01%가 목표에 가장 가깝다. R014에서 공동 추정만 필터링하면 EWMA 다섯 방법의 초과 날짜는 R012와 같다. 전체 제외 시 Full MC의 평균 분위 손실은 4.244→4.237bp로 변했다. 차이의 95% 블록 구간은 [−0.071, +0.050]bp다. 점수는 (손실−한도)×(초과지표−0.01)를 예측일 순자산으로 나눠 bp로 환산한 평균이며 작을수록 좋다.

IV 보완일 48일을 제외하면 현물이 평균 행사가를 5% 넘게 웃도는 Deep ITM 56일 중 35일이 빠진다. 만기 사례 5건도 모두 제외된다. 동일 표본에서 진행한 사후 분석이므로 보완 자체의 인과 효과나 표본 밖의 우월성을 추론하기 어렵다.

| 단계 | 공개 자료 | 비교 방법 |
|---|---|---|
| R009 | [매칭](tables/R009/matched.csv) · [재평가](tables/R009/repricing.csv) | Deep ITM 56일과 대조일을 비교하고 기존 한도에서 평가가격을 교체했다. |
| R010 | [만기 사례 집계](tables/R010/summary.csv) | 사후 선택한 5건의 현물 1단위당 평균 손실과 초과 건수다. 무배당 IV 이론가에서 0건, 선도 Black과 풋콜 패리티에서 각각 5건이다. |
| R011 | [그릭스](tables/R011/greeks_comparison.csv) · [VaR](tables/R011/comparison.csv) | 보유 행사가를 제외한 월물 콜·풋 3~5쌍으로 선도를 추정하고 당일 내재 보유비용을 고정했다. 이후 손익은 R004 종가로 유지했다. |
| R012 | [모형별 성과](tables/R012/comparison.csv) · [차이 구간](tables/R012/intervals.csv) | 현물 수익률, 할인선도 베이시스 혁신, 두 콜의 로그 IV 변화에 결합 정규 충격을 적용했다. 만기 정산 시 추가 충격은 0이다. |
| R013 | [표본별 성과](tables/R013/comparison.csv) · [짝비교](tables/R013/paired.csv) | 기존 예측을 유지하고 예측일에 두 콜 모두 거래소 IV가 있는 날을 골랐다. |
| R014 | [추정창 비교](tables/R014/comparison.csv) · [CF 분해](tables/R014/cf_bridge.csv) | 250거래일 내 변화율의 양 끝에서 보완 IV를 제외했다. cov_only는 공동 추정만, strict는 현물과 CF 손실률까지 필터링했다. |

### 후속 분석 실행 순서

위 R003–R008 실행 후 시작한다. 추가 입력은 INPUT_ROOT/data/interim 아래의 k200_futures.parquet과 동일 만기 풋이 포함된 옵션 체인이다. R009와 R010은 새 출력 경로가 필요하다. 나머지 단계는 기존 실행 결과를 덮어쓸 수 있으므로 별도 작업 폴더를 사용한다. 원자료 없이 실행 가능한 검사는 verify.py, 기존 단위 테스트, 아래 첫 두 명령이다.

~~~sh
python src/r009/R009_A.py --self-test
python src/r009/test_v2.py
python src/r009/reproduce.py INPUT_ROOT/data/interim/k200_options.parquet runs/R009
python -m src.expiry_bridge INPUT_ROOT runs/R010/tables
python -m src.verify_expiry
python -c "from pathlib import Path; [Path(f'runs/R{i:03}').mkdir(parents=True, exist_ok=True) for i in range(11,15)]"
python -m src.forward_risk INPUT_ROOT
python -m src.compare_forward
python -m src.joint_risk
python -m src.compare_joint
python -m src.verify_joint
python -m src.krx_only
python -m src.filtered_joint
python -m src.compare_filtered
python -m src.check_filtered
~~~
