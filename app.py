import os
import sys
import joblib
import pandas as pd

MODEL_PATH = "calorie_model.joblib"

FOOD_ITEMS = [
    ("공기밥 (1공기, 210g)", 300.0),
    ("삶은 달걀 (1개)", 75.0),
    ("바나나 (1개)", 105.0),
    ("카페라떼 (1잔)", 180.0),
    ("치킨 (1조각)", 250.0),
    ("라면 (1봉지)", 500.0),
]


def load_model():
    if not os.path.exists(MODEL_PATH):
        print(f"[오류] 모델 파일({MODEL_PATH})을 찾을 수 없습니다. 먼저 train.py를 실행하세요.")
        sys.exit(1)
    return joblib.load(MODEL_PATH)


def input_gender() -> str:
    while True:
        val = input("성별 입력 (male/female 또는 남/여): ").strip().lower()
        if val in ("male", "m", "남", "남자", "남성"):
            return "male"
        if val in ("female", "f", "여", "여자", "여성"):
            return "female"
        print("  -> 올바른 성별을 입력해 주세요. (예: male, female, 남, 여)")


def input_float(prompt: str, min_val: float, max_val: float) -> float:
    while True:
        try:
            val = float(input(prompt).strip())
            if min_val <= val <= max_val:
                return val
            print(f"  -> {min_val} ~ {max_val} 사이의 값을 입력해 주세요.")
        except ValueError:
            print("  -> 숫자로 입력해 주세요.")


def input_int(prompt: str, min_val: int, max_val: int) -> int:
    while True:
        try:
            val = int(input(prompt).strip())
            if min_val <= val <= max_val:
                return val
            print(f"  -> {min_val} ~ {max_val} 사이의 정수를 입력해 주세요.")
        except ValueError:
            print("  -> 정수로 입력해 주세요.")


def classify_intensity(age: float, heart_rate: float) -> tuple[float, float, str]:
    max_hr = 220.0 - age
    hr_ratio = (heart_rate / max_hr) * 100.0
    if hr_ratio < 60:
        zone = "준비/회복 구간 (저강도)"
    elif hr_ratio < 70:
        zone = "지방 연소 구간 (중저강도 유산소)"
    elif hr_ratio < 80:
        zone = "유산소 지구력 구간 (중강도)"
    elif hr_ratio < 90:
        zone = "무산소 역치 구간 (고강도)"
    else:
        zone = "최대 강도 구간 (초고강도, 주의 필요)"
    return max_hr, hr_ratio, zone


def feature_a_predict_calories(model, session: dict):
    """기능 A: 사용자 운동 데이터 기반 칼로리 소모량 예측 및 운동 강도 분석"""
    print("\n" + "=" * 56)
    print(" [기능 A] 운동 칼로리 소모량 예측 및 운동 강도 분석")
    print("=" * 56)

    gender = input_gender()
    age = input_float("나이 (세, 예: 22): ", 10, 100)
    height = input_float("키 (cm, 예: 180): ", 100, 230)
    weight = input_float("체중 (kg, 예: 70): ", 30, 200)
    duration = input_float("운동 시간 (분, 예: 30): ", 1, 300)
    heart_rate = input_float("운동 중 평균 심박수 (bpm, 예: 110): ", 50, 220)
    body_temp = input_float("운동 중 체온 (°C, 예: 39.5): ", 35.0, 42.5)

    input_df = pd.DataFrame(
        [
            {
                "Gender": gender,
                "Age": age,
                "Height": height,
                "Weight": weight,
                "Duration": duration,
                "Heart_Rate": heart_rate,
                "Body_Temp": body_temp,
            }
        ]
    )

    predicted_kcal = max(0.0, float(model.predict(input_df)[0]))
    kcal_per_min = predicted_kcal / duration
    max_hr, hr_ratio, zone = classify_intensity(age, heart_rate)

    session.update(
        {
            "gender": gender,
            "age": age,
            "height": height,
            "weight": weight,
            "duration": duration,
            "heart_rate": heart_rate,
            "body_temp": body_temp,
            "calories": predicted_kcal,
        }
    )

    print("\n--- [예측 결과] ---")
    print(f"• 예상 칼로리 소모량 : {predicted_kcal:.1f} kcal")
    print(f"• 분당 소모 효율     : {kcal_per_min:.2f} kcal/min")
    print(f"• 추정 최대 심박수   : {max_hr:.0f} bpm (현재 강도: {hr_ratio:.1f}%)")
    print(f"• 운동 강도 등급     : {zone}")


def feature_b_food_and_weight_loss(model, session: dict):
    """기능 B: 예측 칼로리 기반 음식 환산 및 목표 체중 감량 기간 계산"""
    print("\n" + "=" * 56)
    print(" [기능 B] 음식 칼로리 환산 및 체중 감량 기간 예측")
    print("=" * 56)

    if "calories" in session:
        reuse = input(
            f"최근 예측된 소모 칼로리({session['calories']:.1f} kcal)를 사용하시겠습니까? (y/n): "
        ).strip().lower()
        if reuse != "y":
            feature_a_predict_calories(model, session)
    else:
        print("저장된 예측 기록이 없어 먼저 1회 운동 칼로리를 예측합니다.")
        feature_a_predict_calories(model, session)

    burned_kcal = session["calories"]
    if burned_kcal <= 0:
        print("[안내] 예측된 소모 칼로리가 0 kcal이므로 계산을 진행할 수 없습니다.")
        return

    print(f"\n--- [음식 칼로리 환산] (기준: {burned_kcal:.1f} kcal) ---")
    for food_name, food_kcal in FOOD_ITEMS:
        amount = burned_kcal / food_kcal
        print(f"• {food_name:<20}: 약 {amount:.2f} 단위")

    print("\n--- [목표 체중 감량 기간 계산] (체지방 1 kg ≈ 7,700 kcal 기준) ---")
    sessions_per_week = input_int("주당 운동 횟수 (회, 예: 4): ", 1, 14)
    target_kg = input_float("목표 감량 체중 (kg, 예: 3.0): ", 0.5, 50.0)

    weekly_kcal = burned_kcal * sessions_per_week
    total_needed_kcal = target_kg * 7700.0
    weeks_needed = total_needed_kcal / weekly_kcal
    months_needed = weeks_needed / 4.345

    print("\n--- [감량 계획 분석 결과] ---")
    print(f"• 주간 예상 운동 소모량 : {weekly_kcal:,.1f} kcal / 주")
    print(f"• 목표 달성에 필요한 열량: {total_needed_kcal:,.0f} kcal")
    print(f"• 예상 소요 기간        : 약 {weeks_needed:.1f}주 (약 {months_needed:.1f}개월)")
    print("  ※ 식단 섭취량이 유지된다는 가정하의 추정치입니다.")


def main():
    model = load_model()
    session = {}

    while True:
        print("\n" + "=" * 56)
        print("   운동 칼로리 예측 및 건강 관리 CLI 서비스")
        print("=" * 56)
        print(" 1. [기능 A] 운동 칼로리 소모량 예측 및 운동 강도 분석")
        print(" 2. [기능 B] 음식 칼로리 환산 및 체중 감량 기간 예측")
        print(" 0. 프로그램 종료")
        print("=" * 56)

        choice = input("메뉴를 선택하세요: ").strip()
        if choice == "1":
            feature_a_predict_calories(model, session)
        elif choice == "2":
            feature_b_food_and_weight_loss(model, session)
        elif choice == "0":
            print("프로그램을 종료합니다.")
            break
        else:
            print("올바른 메뉴 번호를 입력해 주세요.")


if __name__ == "__main__":
    main()