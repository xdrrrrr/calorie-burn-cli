# 운동 칼로리 소모량 예측 및 건강 관리 CLI 서비스

데이터 기반 회귀 예측 모델을 활용하여 사용자의 운동 데이터를 바탕으로 칼로리 소모량을 예측하고, 일상적인 체중·식단 관리를 돕는 Python CLI 프로그램입니다.

## 주요 기능
1. **기능 A — 운동 칼로리 소모량 예측 및 운동 강도 분석**: 신체 정보와 운동 데이터(시간, 심박수, 체온)를 입력받아 `GradientBoostingRegressor` 모델로 소모 칼로리를 예측하고, 최대 심박수 대비 운동 강도 구간을 판별합니다.
2. **기능 B — 음식 칼로리 환산 및 체중 감량 기간 예측**: 예측된 소모 칼로리를 일상 음식(공기밥, 달걀, 라면 등) 단위로 환산하고, 주당 운동 횟수와 목표 감량 체중을 기반으로 예상 소요 기간을 산출합니다.
3. **기능 C — 일일 대사량(BMR/TDEE) 및 식단 영양 가이드**: Mifflin-St Jeor 공식으로 기초대사량(BMR)을 계산하고, 모델이 예측한 운동 소모량을 반영해 운동일 총 소비 열량(TDEE), 감량 권장 칼로리, 일일 단백질 권장 섭취량을 제시합니다.

## 프로젝트 구조
- `data/calories.csv`: Kaggle 공개 운동 칼로리 데이터셋
- `train.py`: 데이터 전처리, EDA, 다중 회귀 모델 비교, `GridSearchCV` 하이퍼파라미터 튜닝 및 `joblib` 모델 저장
- `calorie_model.joblib`: 전처리(`ColumnTransformer`)와 최적 회귀 모델이 통합된 `Pipeline` 파일
- `app.py`: 저장된 모델을 `joblib.load()`로 불러와 실행하는 CLI 응용 프로그램
- `outputs/`: EDA 상관관계 히트맵(`eda_heatmap.png`) 및 모델 평가 차트(`model_eval.png`)

## 실행 방법
```bash
# 1. 가상환경 생성 및 활성화 (Windows PowerShell 기준)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. 필수 패키지 설치
pip install -r requirements.txt

# 3. 모델 학습 및 저장 (선택 사항: 이미 학습된 .joblib 포함)
python train.py

# 4. CLI 프로그램 실행
python app.py# calorie-burn-cli