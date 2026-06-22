"""
rule_engine.py
---------------
Rule-Based Medical Analysis Engine.

Calculates a total risk score (0-12) based on standard healthcare
threshold values for Blood Pressure, Blood Sugar, Cholesterol, Heart Rate,
BMI, Age, and Family History. Also derives the risk classification,
health score, and per-parameter status indicators.
"""

from src.bmi_calculator import calculate_bmi, classify_bmi

MAX_RISK_SCORE = 12  # 2+2+2+1+2+2+1


def blood_pressure_points(bp: float) -> int:
    if bp >= 140:
        return 2
    elif 130 <= bp < 140:
        return 1
    return 0


def blood_sugar_points(sugar: float) -> int:
    if sugar >= 126:
        return 2
    elif 100 <= sugar < 126:
        return 1
    return 0


def cholesterol_points(chol: float) -> int:
    if chol >= 240:
        return 2
    elif 200 <= chol < 240:
        return 1
    return 0


def heart_rate_points(hr: float) -> int:
    if hr < 60 or hr > 100:
        return 1
    return 0


def bmi_points(bmi: float) -> int:
    if bmi >= 30:
        return 2
    elif 25 <= bmi < 30:
        return 1
    return 0


def age_points(age: float) -> int:
    if age >= 60:
        return 2
    elif 45 <= age < 60:
        return 1
    return 0


def family_history_points(family_history: str) -> int:
    return 1 if str(family_history).strip().lower() == "yes" else 0


def calculate_risk_score(age, bmi, blood_pressure, heart_rate,
                          blood_sugar, cholesterol, family_history) -> dict:
    """
    Calculate the total rule-based risk score and a breakdown of
    points contributed by each parameter.

    Returns
    -------
    dict with keys: total_score, breakdown (dict)
    """
    breakdown = {
        "BloodPressure": blood_pressure_points(blood_pressure),
        "BloodSugar": blood_sugar_points(blood_sugar),
        "Cholesterol": cholesterol_points(cholesterol),
        "HeartRate": heart_rate_points(heart_rate),
        "BMI": bmi_points(bmi),
        "Age": age_points(age),
        "FamilyHistory": family_history_points(family_history),
    }
    total_score = sum(breakdown.values())
    return {"total_score": total_score, "breakdown": breakdown}


def classify_risk(total_score: int) -> str:
    """
    Convert total risk score into a risk category.

    0-3   -> Safe
    4-7   -> Medium
    8-10  -> High
    11+   -> Critical
    """
    if total_score <= 3:
        return "Safe"
    elif total_score <= 7:
        return "Medium"
    elif total_score <= 10:
        return "High"
    else:
        return "Critical"


def calculate_health_score(total_score: int) -> int:
    """
    Health Score = 100 - (Risk Score x 10), clipped to [0, 100].
    """
    score = 100 - (total_score * 10)
    return max(0, min(100, score))


def health_score_label(health_score: int) -> str:
    if health_score >= 90:
        return "🌟 Excellent Health Condition"
    elif health_score >= 70:
        return "✅ Good Health Condition"
    elif health_score >= 40:
        return "⚠️ Moderate Health Condition"
    else:
        return "🚨 Poor Health Condition"


def parameter_status_icon(value: float, normal_max: float, borderline_max: float) -> str:
    """
    Generic helper to produce 🟢 / 🟡 / 🔴 indicators for a parameter
    based on normal and borderline thresholds.
    """
    if value <= normal_max:
        return "🟢"
    elif value <= borderline_max:
        return "🟡"
    else:
        return "🔴"


def run_rule_engine(age, gender, height, weight, blood_pressure,
                     heart_rate, blood_sugar, cholesterol, family_history) -> dict:
    """
    Full rule-based pipeline: BMI -> Risk Score -> Classification -> Health Score.
    """
    bmi = calculate_bmi(weight, height)
    bmi_category = classify_bmi(bmi)

    risk = calculate_risk_score(
        age=age, bmi=bmi, blood_pressure=blood_pressure,
        heart_rate=heart_rate, blood_sugar=blood_sugar,
        cholesterol=cholesterol, family_history=family_history
    )

    risk_level = classify_risk(risk["total_score"])
    health_score = calculate_health_score(risk["total_score"])

    return {
        "bmi": bmi,
        "bmi_category": bmi_category,
        "risk_score": risk["total_score"],
        "max_score": MAX_RISK_SCORE,
        "breakdown": risk["breakdown"],
        "risk_level": risk_level,
        "health_score": health_score,
        "health_score_label": health_score_label(health_score),
    }


if __name__ == "__main__":
    result = run_rule_engine(
        age=58, gender="Male", height=170, weight=85,
        blood_pressure=145, heart_rate=92, blood_sugar=130,
        cholesterol=250, family_history="Yes"
    )
    print(result)
