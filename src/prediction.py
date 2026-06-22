"""
prediction.py
---------------
Combines the Rule-Based Prediction and the Decision Tree (ML) Prediction
into a single Final Prediction using a "higher risk wins" priority rule:

    Critical > High > Medium > Safe

If both predictions agree, that result is used directly.
"""

import os
import pickle

from src.rule_engine import run_rule_engine
from src.data_preprocessing import prepare_single_input

MODEL_PATH = os.path.join("models", "decision_tree.pkl")

RISK_PRIORITY = {
    "Safe": 0,
    "Medium": 1,
    "High": 2,
    "Critical": 3,
}


def load_trained_model(path: str = MODEL_PATH):
    """Load the trained Decision Tree model from disk."""
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def ml_predict(model, age, bmi, blood_pressure, heart_rate,
                blood_sugar, cholesterol, family_history) -> str:
    """Predict risk level using the trained Decision Tree model."""
    input_df = prepare_single_input(
        age=age, bmi=bmi, blood_pressure=blood_pressure,
        heart_rate=heart_rate, blood_sugar=blood_sugar,
        cholesterol=cholesterol, family_history=family_history
    )
    prediction = model.predict(input_df)[0]
    return prediction


def resolve_final_prediction(rule_based_level: str, ml_level: str) -> str:
    """
    Apply the "higher risk wins" rule to resolve the final prediction
    when the rule-based and ML predictions disagree.
    """
    if rule_based_level == ml_level:
        return rule_based_level

    if RISK_PRIORITY[rule_based_level] >= RISK_PRIORITY[ml_level]:
        return rule_based_level
    return ml_level


def generate_full_prediction(age, gender, height, weight, blood_pressure,
                              heart_rate, blood_sugar, cholesterol,
                              family_history, model=None) -> dict:
    """
    Run the full prediction pipeline:
      1. Rule-based analysis (BMI, risk score, health score)
      2. ML prediction (if a trained model is available)
      3. Final combined prediction

    Returns a dictionary with all relevant results for the dashboard.
    """
    rule_result = run_rule_engine(
        age=age, gender=gender, height=height, weight=weight,
        blood_pressure=blood_pressure, heart_rate=heart_rate,
        blood_sugar=blood_sugar, cholesterol=cholesterol,
        family_history=family_history
    )

    ml_level = None
    if model is not None:
        try:
            ml_level = ml_predict(
                model, age=age, bmi=rule_result["bmi"],
                blood_pressure=blood_pressure, heart_rate=heart_rate,
                blood_sugar=blood_sugar, cholesterol=cholesterol,
                family_history=family_history
            )
        except Exception:
            ml_level = None

    rule_level = rule_result["risk_level"]

    if ml_level is not None:
        final_level = resolve_final_prediction(rule_level, ml_level)
    else:
        final_level = rule_level

    rule_result["rule_based_prediction"] = rule_level
    rule_result["ml_prediction"] = ml_level
    rule_result["final_prediction"] = final_level

    return rule_result


if __name__ == "__main__":
    model = load_trained_model()
    result = generate_full_prediction(
        age=58, gender="Male", height=170, weight=85,
        blood_pressure=145, heart_rate=92, blood_sugar=130,
        cholesterol=250, family_history="Yes", model=model
    )
    print(result)
