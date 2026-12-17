# Fixture AI Designer — MVP

## 1. 목적

간략화된 2-port 균일 마이크로스트립 Fixture를 대상으로, 합성 데이터로 학습한 MLP 회귀 모델이 주파수별 S11/S21 복소 응답을 예측하는 Python MVP입니다.

**중요한 범위 제한:** 학습 정답은 마이크로스트립 준정적 근사식과 손실 전송선로 ABCD 모델로 생성한 합성 데이터입니다. 실제 HFSS, Ansys Circuit, VNA 측정 데이터와 비교 검증한 결과가 아닙니다. 따라서 이 프로그램은 동작 가능한 PoC이며, 실제 설계 승인이나 De-embedding 정확도를 보증하지 않습니다.

## 2. 입력 / 출력

입력 변수:
- Trace width: 0.20–2.00 mm
- Line length: 5–60 mm
- Substrate height: 0.10–1.60 mm
- Relative permittivity: 2.2–4.8
- Copper thickness: 18–70 um
- Loss tangent: 0.001–0.025
- Frequency: 10 MHz–3 GHz

출력:
- S11, S21 complex values (real/imaginary)
- S11, S21 magnitude (dB)
- Width 후보를 평균 |S11| 기준으로 정렬한 비교표

## 3. 실행 방법 (Windows)

1. Python 3.13 권장 (학습된 모델과 동일한 scikit-learn 버전 사용을 위해 제공된 requirements.txt 설치 권장)
2. 압축 해제 후 해당 폴더에서 명령 프롬프트 실행
3. 패키지 설치:

```bash
python -m pip install -r requirements.txt
```

4. GUI 실행:

```bash
python fixture_mvp.py
```

5. 합성 데이터 재생성 및 모델 재학습:

```bash
python fixture_mvp.py --retrain
```

6. GUI 없이 재현 가능한 데모 실행:

```bash
python fixture_mvp.py --demo
```

처음 실행 시 제공된 사전 학습 모델을 불러옵니다. 모델이 없을 때는 합성 데이터를 생성하고 학습합니다. GUI의 Predict 버튼은 `evidence` 폴더에 CSV와 PNG를 저장합니다. `run_mvp.bat`을 더블클릭해 GUI를 실행하거나 `run_demo.bat`으로 콘솔 데모를 실행할 수 있습니다.

## 4. 모델 및 데이터 생성

- 합성 데이터 생성: 무작위 Fixture 기하/재료 변수와 로그 간격 주파수 48점 샘플
- 근사 물리 모델: Hammerstad-Jensen 계열의 준정적 마이크로스트립 Z0/유효 유전율 근사 + 손실 전송선로 ABCD 변환
- AI: StandardScaler + MLPRegressor (96, 64 hidden units) with effective permittivity, characteristic impedance and electrical phase features
- 검증 분할: geometry_id 단위 GroupShuffleSplit (테스트에는 학습에서 보지 않은 Fixture geometry만 포함)
- 예측 목표: Re/Im(S11), Re/Im(S21)
- 수동성 후처리: 예측 응답의 |S11|² + |S21|²가 1을 초과하면 두 응답을 함께 스케일링

## 5. 증빙 파일

`evidence/` 폴더에 다음이 포함됩니다.
- `training_metrics.json`: 독립 geometry 테스트 셋의 오차와 학습 조건
- `demo_prediction.csv`: 데모 입력에 대한 예측 주파수 응답
- `demo_sparameters.png`: 예측 S-parameter 그래프
- `candidate_comparison.csv`: 폭 후보 비교 결과
- `demo_console.txt`: 데모 실행 로그
- `holdout_geometry_comparison.png/csv`: 미학습 형상에서 MLP 예측과 합성 기준 응답 비교
- `holdout_geometry_metrics.json`: 추가 형상 비교 지표
- `verification_report.md`: 구현 범위, 테스트 결과, 제한사항 정리
- `environment_versions.txt`: 학습 및 테스트 환경 버전

## 6. 보고서에 사용할 수 있는 정확한 표현

"간략화된 마이크로스트립 전송선로 모델로 생성한 합성 데이터에 대해 MLP 회귀 모델을 학습하고, 학습에 포함되지 않은 Fixture geometry의 S-parameter를 예측하는 소프트웨어 MVP를 구현하였다. 본 단계에서는 합성 데이터 내 예측 성능과 프로그램 동작을 확인하였으며, 실제 EM 해석 및 VNA 측정 기반 검증은 후속 단계로 남겨두었다."
