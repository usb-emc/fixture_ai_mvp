# Fixture AI Designer MVP — 실행 및 검증 기록

## 1. 구현 범위

- Python 단독 실행형 프로그램
- 2-port 균일 마이크로스트립 Fixture의 간략화 모델
- 입력: 선로 폭/길이, 기판 높이/유전율, 동박 두께, 손실 탄젠트
- 출력: 주파수별 복소 S11/S21 및 dB magnitude
- AI: StandardScaler + MLPRegressor (은닉층 96, 64)
- 추가 기능: 선로 폭 후보 7개를 평균 |S11| 기준으로 정렬
- 수동성 후처리: 예측된 2-port 응답에서 |S11|^2 + |S21|^2 > 1인 경우 두 응답을 함께 축소

## 2. 합성 데이터 생성

- Fixture geometry: 1,000개
- Geometry별 주파수 샘플: 48개 (10 MHz–3 GHz, 로그 간격)
- 전체 데이터: 48,000행
- 학습: 38,400행
- 테스트: 9,600행
- 분할 방식: geometry_id 단위 GroupShuffleSplit

학습 정답은 마이크로스트립의 준정적 특성 임피던스/유효 유전율 근사와 손실 전송선로 ABCD 모델로 생성하였다. AI 입력에는 원 설계 변수 외에 특성 임피던스, 유효 유전율, 전기적 길이의 sin/cos 특성을 포함하였다.

## 3. 독립 테스트 세트 결과

| 지표 | 결과 |
|---|---:|
| S11 magnitude MAE | 0.004984 |
| S21 magnitude MAE | 0.004127 |
| 복소 성분 RMSE | 0.007477 |
| 학습 시간 | 8.335 s |
| MLP 반복 횟수 | 78 |

테스트 세트는 학습에 포함되지 않은 Fixture geometry로 구성하였다. 위 오차는 합성 정답과의 비교 결과이며 실제 측정 정확도를 의미하지 않는다.

## 4. 미학습 형상 추가 확인

별도의 Fixture 조건 (폭 0.93 mm, 길이 42 mm, 기판 높이 0.62 mm, 유전율 3.7, 동박 35 um, 손실 탄젠트 0.012)을 입력하고 181개 주파수 지점에서 AI 출력과 동일한 분석식의 합성 기준 응답을 비교하였다.

- S11 magnitude MAE: 0.002770
- S21 magnitude MAE: 0.002795

비교 그래프: `holdout_geometry_comparison.png`

이 비교 역시 동일한 합성 기준 모델과의 비교이며 HFSS 또는 VNA와의 교차 검증이 아니다.

## 5. 후보 폭 비교 예시

기본 입력 조건 (폭 0.80 mm, 길이 30 mm, 기판 높이 0.80 mm, 유전율 4.2, 동박 35 um, 손실 탄젠트 0.015)에서 폭 후보를 비교하였다.

| 순위 | 폭 (mm) | 평균 S11 (dB) | 평균 S21 (dB) |
|---:|---:|---:|---:|
| 1 | 1.35 | -33.58 | -0.075 |
| 2 | 1.20 | -31.36 | -0.083 |
| 3 | 1.05 | -31.14 | -0.111 |
| 4 | 0.90 | -27.89 | -0.154 |
| 5 | 0.75 | -25.12 | -0.216 |
| 6 | 0.60 | -22.75 | -0.294 |
| 7 | 0.45 | -21.11 | -0.414 |

이는 해당 단순 모델과 탐색 범위 내에서 평균 |S11|을 기준으로 정렬한 결과일 뿐, 실제 PCB Fixture의 최적 설계로 해석하면 안 된다.

## 6. 실행 및 증빙 파일

- 프로그램: `../fixture_mvp.py`
- 사전 학습 모델: `../model/fixture_mlp.joblib`
- 합성 데이터: `../model/synthetic_fixture_dataset.csv`
- 실행 로그: `demo_console.txt`
- 예측 결과: `demo_prediction.csv`
- 예측 그래프: `demo_sparameters.png`
- 후보 비교: `candidate_comparison.csv`
- 미학습 형상 비교: `holdout_geometry_comparison.csv`, `holdout_geometry_comparison.png`
- 테스트 지표 원본: `training_metrics.json`, `holdout_geometry_metrics.json`

## 7. 제한사항 및 후속 검증

1. 현재는 균일 전송선로 기반의 단순화된 2-port Fixture만 대상으로 한다.
2. 커넥터, 패드, 비아, 접지 귀환 경로, 불연속 구조 및 실제 PCB 형상을 직접 모델링하지 않는다.
3. 준정적 근사식과 단순 손실 모델을 사용하며 분산/고차 모드 및 제조 편차를 반영하지 않는다.
4. 합성 데이터 기반 학습/테스트만 수행하였다. HFSS, Ansys Circuit 또는 VNA 결과와의 검증은 수행하지 않았다.
5. De-embedding은 현재 MVP 구현 범위에 포함하지 않는다.

따라서 현재 단계는 **L1 MVP 구현**을 보여주는 기술 PoC로 한정한다. L2 외부 수요자 검증은 실제 타겟 고객에게 프로그램을 시연하고 사용성/도입 의향을 확인한 뒤 별도 증빙을 확보해야 한다.
