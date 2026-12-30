# P006 · OTM 커버드 콜의 동적 위험노출과 옵션 매도 의사결정

KOSPI 200 월물 134개에서 최초 행사가, 매도 비율, 롤업 시점이 상승 참여와 하방위험에 미치는 영향을 비교했다. R006부터는 신호일 순델타를 맞춘 부분 환매와 롤업을 비교한다.

**[R017 결과](runs/R017/REPORT.md)** · 하단 미달과 상단 초과 위험을 함께 보정해도 부분 환매 대비 월평균은 조기 −0.560bp, 지연 −0.475bp였다. 2024년 9·12월을 제외하고 재학습하면 양수로 바뀌었지만, 두 손실을 직접 제거한 뒤의 추가 이익은 2025년 10월 한 건에서 나왔다. 기존 표본의 모의 거래 결과다.

[연구 설계](DESIGN.md) · [가설](HYPOTHESES.md) · [주장과 근거](CLAIMS.md) · [문헌 검토](literature/LITERATURE.md) · [분석 코드](src/) · [테스트](tests/)

## 실행별 보고서와 결과

| 실행 | 보고서 | 주요 표 | 기록 |
|---|---|---|---|
| R001 | [KOSPI 200 월물 콜의 진입과 롤업 가능성](runs/R001/REPORT.md) | [대표 집계표](runs/R001/summary.csv) · [전체 표와 그림](runs/R001/) | [실행](runs/R001/RUN.md) · [검증](reviews/R001.md) |
| R002 | [5% OTM의 수익률 우위는 매도한 월물에 따라 달라졌다](runs/R002/REPORT.md) | [대표 집계표](runs/R002/performance.csv) · [전체 표와 그림](runs/R002/) | [실행](runs/R002/RUN.md) · [검증](reviews/R002.md) |
| R003 | [5% OTM에 진입할 때 현물 상승분을 얼마나 따라가는가](runs/R003/REPORT.md) | [대표 집계표](runs/R003/profiles.csv) · [전체 표와 그림](runs/R003/) | [실행](runs/R003/RUN.md) · [검증](reviews/R003.md) |
| R004 | [5% OTM에서 전량 대신 절반을 매도하면 무엇이 바뀌나](runs/R004/REPORT.md) | [대표 집계표](runs/R004/summary.csv) · [전체 표와 그림](runs/R004/) | [실행](runs/R004/RUN.md) · [검증](reviews/R004.md) |
| R005 | [5%에서 8%로 롤업하면 같은 하락 참여율에서 얼마나 더 오르는가](runs/R005/REPORT.md) | [대표 집계표](runs/R005/comparison.csv) · [전체 표와 그림](runs/R005/) | [실행](runs/R005/RUN.md) · [검증](reviews/R005.md) |
| R006 | [순델타를 같게 맞춘 롤업과 부분 환매](runs/R006/REPORT.md) | [대표 집계표](runs/R006/policy.csv) · [전체 표와 그림](runs/R006/) | [실행](runs/R006/RUN.md) · [검증](reviews/R006.md) |
| R007 | [신호일에 롤업과 부분 환매의 우열을 구분할 수 있는가](runs/R007/REPORT.md) | [대표 집계표](runs/R007/performance.csv) · [전체 표와 그림](runs/R007/) | [실행](runs/R007/RUN.md) · [검증](reviews/R007.md) |
| R008 | [같은 IV√T와 순델타에서 순감마가 주는 추가 정보](runs/R008/REPORT.md) | [대표 집계표](runs/R008/performance.csv) · [전체 표와 그림](runs/R008/) | [실행](runs/R008/RUN.md) · [검증](reviews/R008.md) |
| R009 | [얼마나 더 오를 때 롤업이 유리했는가](runs/R009/REPORT.md) | [대표 집계표](runs/R009/performance.csv) · [전체 표와 그림](runs/R009/) | [실행](runs/R009/RUN.md) · [검증](reviews/R009.md) |
| R010 | [신호일에 추정한 롤업 우위 구간과 선택 성과](runs/R010/REPORT.md) | [대표 집계표](runs/R010/performance.csv) · [전체 표와 그림](runs/R010/) | [실행](runs/R010/RUN.md) · [검증](reviews/R010.md) |
| R011 | [어떤 신호가 롤업 우위 구간의 상단 초과와 손실을 예고했나](runs/R011/REPORT.md) | [대표 집계표](runs/R011/scores.csv) · [전체 표와 그림](runs/R011/) | [실행](runs/R011/RUN.md) · [검증](reviews/R011.md) |
| R012 | [10일 실현변동성의 롤업 선택 이득은 얼마나 안정적인가](runs/R012/REPORT.md) | [대표 집계표](runs/R012/performance.csv) · [전체 표와 그림](runs/R012/) | [실행](runs/R012/RUN.md) · [검증](reviews/R012.md) |
| R013 | [상단 초과 손실을 R010 기준값으로 되돌리면 선택이 나아지는가](runs/R013/REPORT.md) | [대표 집계표](runs/R013/summary_ko.csv) · [전체 표와 그림](runs/R013/) | [실행](runs/R013/RUN.md) · [검증](reviews/R013.md) |
| R014 | [실현변동성이 학습 범위를 벗어난 방향에 따라 손실을 다르게 보정하면](runs/R014/REPORT.md) | [대표 집계표](runs/R014/summary_ko.csv) · [전체 표와 그림](runs/R014/) | [실행](runs/R014/RUN.md) · [검증](reviews/R014.md) |
| R015 | [실현변동성 이탈 방향으로 롤업 우위 구간의 상단 초과를 예측할 수 있는가](runs/R015/REPORT.md) | [대표 집계표](runs/R015/summary_ko.csv) · [전체 표와 그림](runs/R015/) | [실행](runs/R015/RUN.md) · [검증](reviews/R015.md) |
| R016 | [추세와 변동성을 통제해도 실현변동성 하단 이탈이 유용한가](runs/R016/REPORT.md) | [대표 집계표](runs/R016/summary_ko.csv) · [전체 표와 그림](runs/R016/) | [실행](runs/R016/RUN.md) · [검증](reviews/R016.md) |
| R017 | [롤업 우위 구간 하단 미달을 추정하면 선택 성과가 개선되는가](runs/R017/REPORT.md) | [대표 집계표](runs/R017/summary_ko.csv) · [전체 표와 그림](runs/R017/) | [실행](runs/R017/RUN.md) · [검증](reviews/R017.md) |

## 공개 자료와 재현 범위

- R001~R017의 보고서, 연구 계획과 검증 기록, 그림 18개, 집계 및 분석 결과 CSV 164개, 분석·테스트 Python 파일 98개를 수록했다. 월물별 분석표에서 직접적인 시장 가격과 개별 옵션 원시 입력 열은 제외했다.
- 시세 원자료, 일별 입력 패널, 중간 계산 원장, 원문 PDF는 배포하지 않는다. 문서의 ‘로컬 자료’ 표시는 연구 환경에만 있는 참조다. 문서에 기재된 파일 개수와 해시는 원래 실행 시점의 기록이다.
- 전체 재실행에는 별도 시장 자료와 선행 연구 입력이 필요하다. Python 3.12 환경에서 VOL_FORECAST_ROOT를 해당 자료의 상위 폴더로 설정하고 각 실행의 RUN.md와 src 코드를 참조한다. 공개 파일만으로 전체 백테스트를 재현할 수 없다.
- [공개본 파일 목록과 SHA-256](PUBLIC.sha256)은 이 폴더 기준이다. UTF-8 텍스트의 줄바꿈은 LF로 통일했다.
