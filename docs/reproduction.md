# KOSPI 200 옵션 연구 · 재현과 확장

[P001 국면 필터·세타 청산](../research/theta/README.md)과 [VKOSPI 예측](../research/vkospi/README.md)이 공유하는 옵션 패키지의 사용법이다. 주식 연구는 [P004 검산 안내](../research/p004/CHECKS.md)를 따른다.

[전체 연구](../README.md) · [입력 처리](../src/strangle/data.py) · [명령줄](../src/strangle/cli.py) · [환경 고정](../requirements.txt)

## 입력 없이 확인하기

저장소 루트에서 Python 3.12 가상환경을 활성화하고 실행한다. 아래 테스트와 예제에는 외부 데이터가 필요 없다.

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pytest -q
ruff check src/strangle tests examples
ruff format --check src/strangle tests examples
python examples/one_cycle.py
```

[테스트](../tests)는 행사가 동률·미체결, 시가 대체, 만기 정산, 전일 신호, 연속 확인, 청산 이월·재진입, 비용, 일별 복리, IV 역산, 하방편차, 짝 표본 추출, 요인 분해와 데이터 입출력을 검증한다.

[5거래일 예제](../examples/one_cycle.py)는 가상 시세로 실제 선정·체결 함수를 호출한다. 두 다리를 2포인트에 팔고 만기 지급액이 5라면 손익은 −3이다. 중간에 0.9에 되사면 +1.1, 이후 3에 다시 팔면 최종 손익은 −0.9다. 이 계산으로 신호 발생일과 실제 체결일, 재진입에 따른 추가 노출을 확인할 수 있다.

## 코드 검토 순서

1. [행사가와 현금흐름](../src/strangle/portfolio.py)에서 월물 손익과 일별 NAV가 연결되는 방식을 확인한다.
2. [국면 신호](../src/strangle/regime/signals.py)와 [예측 신호](../src/strangle/vkospi/signals.py)에서 주문 직전에 사용 가능한 정보를 확인한다.
3. [국면 전환](../src/strangle/regime/execution.py), [세타 청산](../src/strangle/regime/theta.py), [개장 전 청산](../src/strangle/vkospi/preopen.py)에서 주문과 결측 호가 처리를 비교한다.
4. [성과 지표](../src/strangle/metrics.py), [통계 검정](../src/strangle/inference.py), [테스트](../tests)에서 현금 대비 초과수익과 위험, 재표집 방식을 확인한다.

## 원본 입력이 있을 때

두 입력 묶음은 공개하지 않는다. 로컬에 원본 단독 실행 노트북이 있으면 `private/` 아래에 두고 다음 명령을 한 번씩 실행한다. 이미 같은 형식의 CSV가 있다면 이 단계는 생략한다.

```bash
strangle extract regime "private/regime_2x2_standalone(5).ipynb" data/regime
strangle extract vkospi "private/vk_strategy_side_standalone.ipynb" data/vkospi
```

추출기는 지정된 데이터 사전만 읽는다. 노트북 코드를 실행하지 않는다. 기존 입력 파일은 덮어쓰지 않는다. 추출 뒤에는 CSV와 패키지만 필요하다.

```bash
strangle run regime data/regime --out runs/regime --figures
strangle run vkospi data/vkospi --out runs/vkospi --figures
strangle verify regime runs/regime
strangle verify vkospi runs/vkospi
python examples/review_tables.py runs --out runs/aggregate
```

출력은 매번 새 디렉터리를 사용한다. `--figures`를 생략하면 그림을 만들지 않는다. 한글 그림에는 맑은 고딕, Apple SD Gothic Neo, Noto Sans CJK KR 등을 사용할 수 있다.

| 폴더 또는 파일 | 용도 |
|---|---|
| `tables/` | 원 연구의 전체 결과표와 확인 항목 |
| `paths/` | 월물별 손익, 신호, 종목 선정 또는 비용별 청산 기록. 연구별 열 구성이 다르다. |
| `figures/` | 선택적으로 생성하는 PNG 10개와 5개 |
| `run.json` | 설정, 직접 의존 패키지 버전, 입력 CSV별 SHA-256과 확인 항목 수 |
| `runs/aggregate/` | [공개 집계 코드](../examples/review_tables.py)가 기본 실행 결과에서 만든 요약과 선별 표. 공개본의 PRE는 Ridge 95분위 기준이다. |

## 입력 명세

UTF-8 CSV, 날짜는 `YYYY-MM-DD`다. `j`는 월물 식별자이며 달력 위치 `i_roll`과 `i_exp`는 0부터 시작한다. 지수·옵션 가격은 포인트, 수익률과 금리는 소수, 원자료 IV 및 VKOSPI는 % 단위다. `daily.csv`는 연구마다 구성이 다르므로 디렉터리를 분리한다.

| 국면 연구 파일 | 행 수 | 내용 |
|---|---:|---|
| `daily.csv` | 4,146 | date, close, cash, r_kp, [설정](../src/strangle/configs/regime.json)의 두 발표 지수 수준 |
| `cycles.csv` | 202 | j, code, prev_expiry, roll, expiry, nominal, i_roll, i_exp, h, complete, holiday_adjusted |
| `ev.csv` / `ev10.csv` | 133 / 131 | 선정 결과, 지수·행사가, 두 다리 진입가·공시 IV·만기 지급액, 수익률 및 평가 진단. 5% 표에 cd_prev, vk_prev, pi_v7 포함 |
| `panel.csv` / `panel10.csv` | 2,714 / 2,676 | j, date, S와 콜 C·풋 P 각각의 o(시가), c(종가), m(평가가), v(거래량) |
| `miss10.csv` | 2 | j, roll, expiry, status |

| VKOSPI 연구 파일 | 내용 |
|---|---|
| `px.csv` / `daily.csv` | date와 지수 OHLC / date, vk, cash, vk_open, vk_close |
| `cyc.csv` | 국면 연구의 cycles와 같은 월물 달력 |
| `opt.csv` | date, cp, expiry_code, strike, open, close, next_base, volume, iv. 롤일 전 행사가와 선정 종목의 시세 부분집합 37,136행 |
| `fc1.csv` / `fc21.csv` | date, x(현재 로그 VKOSPI), [모형별](../src/strangle/configs/vkospi.json) 1일 또는 21일 평균 로그 수준 예측 |
| `main7.csv` / `sig7.csv` | j, ret / roll, VK rest. 이전 연구의 대조용 수익률과 휴식 판단 |

달력과 월물의 정렬, 중복 종목 시세, 일별 패널의 연속성을 검사한다. 옵션 전체 체인과 예측 모델 학습 자료는 원본 두 노트북에도 없다. 다른 행사가 폭이나 예측 모형으로 확장하려면 해당 종목의 보유 기간 시세나 새 예측 열도 갖춰야 한다.

## 검정과 해석

월물 손익은 두 옵션의 매도 프리미엄 합에서 만기 내재가치 또는 매입 청산가를 뺀 값이다. 월물 수익률은 다음과 같다.

$$r_j = \frac{\Pi_j}{K_{p,j}} + r_{CD,j}$$

전액 휴식하면 현금 수익률만 남는다. 분모는 풋 행사가이며 실제 증거금 대비 수익률과 구분한다. 연율화는 12주기 기준이다. 월물 말 MDD는 최초 자산 1을 포함한다. 하방편차는 현금 초과수익의 음수 부분을 제곱해 **전체 월물 수**로 나눈 뒤 연율화한다. 평균 초과수익이 음수일 때는 하방편차가 작아지면 Sortino가 더 낮아질 수 있다.

짝 표본 정상 부트스트랩은 평균 블록 길이 3주기, 2,000회, 90% 구간이다. 같은 재표집 인덱스를 전략·기준·현금에 적용한다. 원 연구의 ‘개선’은 기준 대비 Sortino 차이의 구간 하한이 0을 넘고 무작위 대조군 p가 0.05 미만일 때다. 세타 단독에는 무작위 진입 판단이 없어 해당 p가 비어 있다. 발동일과 국면 수열의 원형 이동은 1,000회다. 월물 휴식은 가능한 원형 이동과 10,000회 순열 중 큰 p를 사용한다. 다중 비교 보정은 적용하지 않았다.

## 재현 검증 기록

Python 3.12.16 Linux 환경에서 원본 셀을 순서대로 실행해 표를 수집했다. 패키지를 wheel로 빌드하고 다시 설치한 뒤 별도 폴더에서 입력 추출과 분석을 반복했다.

| 검증 대상 | 국면 | VKOSPI |
|---|---:|---:|
| 원본과 일치한 CSV | 48 / 48 | 20 / 20 |
| 표 내부 데이터 셀 | 6,061 | 2,832 |
| 원본 내 확인 항목 통과 | 38 / 38 | 7 / 7 |
| 생성한 그림 | 10 | 5 |

`verify`는 [원본 CSV 해시](../reports/checksums.json)와 파일 바이트를 대조한다. 순서, 인덱스, 부동소수점 문자열도 비교 대상이다. 운영체제와 수치 라이브러리에 따른 마지막 자릿수 차이도 불일치로 잡힐 수 있다. 그림은 생성 여부를 확인했다. 픽셀 일치 검사는 포함하지 않는다.

## 후속 연구에서 바꿀 곳

[기본 설정 폴더](../src/strangle/configs)를 복사하고 `common.json`과 대상 연구 JSON을 수정한 뒤 `--config-dir`로 지정한다. 예를 들어 HL-RV의 `quantile`을 바꾸면 기존 기간과 진입·청산 규칙은 고정한 채 임계값만 바꿀 수 있다. 설정을 바꾼 실행은 원본 일치 검사가 실패할 수 있으므로 새 출력 폴더의 `run.json`과 해당 확인표를 함께 본다.

새로운 신호를 먼저 시험하려면 전체 분석을 반복하지 않아도 된다. 아래 코드는 직전 63일 변동성으로 진입을 정하고 월물 말 손익을 계산한다.

```python
from pathlib import Path
from strangle.data import by_cycle, load_tables
from strangle.regime.execution import cell_detail, prep_cycles, span
from strangle.regime.signals import log_returns, rv_regime

data = load_tables("regime", Path("data/regime"))
daily = data["daily"]
cycles = prep_cycles(data["ev"], by_cycle(data["panel"]), daily.index)
flag = rv_regime(log_returns(daily["close"]), window=63, q=0.5)["bad"]
start, end = span(cycles)
assert flag.iloc[start:end + 1].notna().all()
trades = cell_detail(cycles, flag.to_numpy(), start, entry=True, unwind=False)
print(trades[["rest", "pnl", "ret"]].head())
```

새 설정과 원본의 비교는 같은 월물 식별자로 맞춘다. 데이터 범위가 바뀔 때는 누수 점검일, 구간별 표본, 기준값과 예측 이력도 함께 검토한다.
