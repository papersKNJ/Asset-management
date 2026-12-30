# 연구별 자료 위치

[전체 연구와 핵심 결론](../README.md)

| 연구 | 읽기 시작할 문서 | 분석 코드 | 집계표 | 검토 방법 |
|---|---|---|---|---|
| KOSPI 200 · 커버드콜 | [연구 안내](kospi200-covered-call/README.md) | [분석 코드](kospi200-covered-call/src/) | [실행별 집계](kospi200-covered-call/tables/) | [검산](kospi200-covered-call/verify.py) |
| P006 · OTM 커버드 콜 | [연구 안내](p006/README.md) | [분석 코드](p006/src/) | [R001–R017](p006/runs/) | [실행별 검증](p006/reviews/) |
| P002 · 한국 가치주 | [연구 안내](korea-value-trap/README.md) | [회귀와 배분](korea-value-trap/src/) | [실행별 결과](korea-value-trap/runs/) | [성과 분해](korea-value-trap/reports/PC28.md) · [집중도 검정](korea-value-trap/reports/PC29.md) · [검산](korea-value-trap/verify.py) |
| P004 · 주식 하방위험 | [보고서 작성 안내](p004/README.md) | [종목·시장 분석](p004/src/) | [실행별 원표](p004/runs/) | [표별 근거](p004/EVIDENCE.md) · [검산](p004/CHECKS.md) |
| P001 · 옵션 국면과 청산 | [종결 보고서](theta/FINAL.md) | [국면](../src/strangle/regime/) · [세타](theta/src/) · [후속 실험](theta/runs/) | [국면](../reports/regime/) · [세타](../reports/theta/) | [검증 기록](theta/reviews/) |
| VKOSPI · 옵션 예측 규칙 | [분석 보고서](../docs/vkospi.md) | [예측 거래 규칙](../src/strangle/vkospi/) | [전략별 결과](../reports/vkospi/) | [표본과 기준 전략](vkospi/README.md) |

## 실행 범위

저장소 최상위에서 Python 3.12로 실행한다. 다음 세 명령은 표준 라이브러리로 공개 집계표를 확인한다. 전체 백테스트에 필요한 시세·체결 자료는 공개하지 않는다.

~~~bash
# P002 · 배분 성과와 회귀 집계표 검산
python research/korea-value-trap/verify.py

# P004 · 종합 보고서 표와 원표 대조
python research/p004/verify.py

# P001 · 실험 단계 사이의 집계 수치 대조
python research/theta/review.py
~~~

[옵션 구현과 테스트](../docs/reproduction.md)는 P001 초기 분석과 VKOSPI가 공유한다. 최상위의 src/strangle, examples, tests, [reports](../reports)는 이 옵션 연구들에 속한다. P004의 코드·결과·문헌·검산은 모두 [p004](p004/) 안에 있다.

## 새 연구를 추가할 때

1. 연구별로 research 아래에 전용 폴더를 두고, 첫 문서에 질문·표본·대표 보고서·검산 방법을 적는다. 새 번호가 있으면 폴더 이름에 소문자 연구 ID를 쓴다.
2. [첫 화면](../README.md)에는 연구별 대표 보고서와 근거 링크를, 이 목록에는 코드와 집계표 위치를 추가한다. 같은 실행 번호를 다른 연구에서 인용할 때는 P004/R020처럼 연구 ID를 붙인다.
3. 기존 보고서 주소는 유지한다. 원자료, 인증정보, 개별 거래 원장은 공개 파일에서 제외한다.
