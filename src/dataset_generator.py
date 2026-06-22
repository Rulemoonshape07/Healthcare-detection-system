"""
dataset_generator.py
---------------------
Generates a synthetic healthcare dataset of patient records and saves it
to data/healthcare_data.csv. The RiskLevel target is derived using the
same rule-based engine used elsewhere in the app, so the dataset is
internally consistent with the application's medical logic.

Run directly:
    python -m src.dataset_generator
"""

import os
import numpy as np
import pandas as pd

from src.bmi_calculator import calculate_bmi
from src.rule_engine import calculate_risk_score, classify_risk

NUM_RECORDS = 2500
RANDOM_SEED = 42


def generate_dataset(num_records: int = NUM_RECORDS, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """
    Generates a synthetic population made up of two blended sub-groups:
    a "general" population (mostly healthy/lower-risk) and an "at-risk"
    population (older, higher BP/sugar/cholesterol). Blending the two
    ensures every risk category (Safe/Medium/High/Critical) is well
    represented in the final dataset, instead of being dominated by a
    single class.
    """
    rng = np.random.default_rng(seed)

    # Population mix: 58% general (low risk), 30% at-risk (moderate/high),
    # 12% severe (drives Critical-risk cases). Blending three tiers ensures
    # every risk category is meaningfully represented in the dataset.
    tier_roll = rng.random(num_records)
    is_severe = tier_roll < 0.12
    is_at_risk = (~is_severe) & (tier_roll < 0.42)
    is_general = ~(is_severe | is_at_risk)

    age = np.select(
        [is_severe, is_at_risk, is_general],
        [rng.integers(55, 90, num_records),
         rng.integers(40, 80, num_records),
         rng.integers(18, 65, num_records)]
    )

    gender = rng.choice(["Male", "Female"], num_records)

    # Height correlated loosely with gender (cm)
    height = np.where(
        gender == "Male",
        rng.normal(172, 7, num_records),
        rng.normal(160, 6, num_records),
    ).round(1)
    height = np.clip(height, 140, 210)

    # Weight (kg) - severe/at-risk groups skew heavier on average
    weight = np.select(
        [is_severe, is_at_risk, is_general],
        [rng.normal(95, 18, num_records),
         rng.normal(82, 15, num_records),
         rng.normal(66, 11, num_records)]
    )
    weight = np.clip(weight, 40, 150).round(1)

    blood_pressure = np.select(
        [is_severe, is_at_risk, is_general],
        [rng.normal(168, 14, num_records),
         rng.normal(140, 12, num_records),
         rng.normal(114, 11, num_records)]
    )
    blood_pressure = np.clip(blood_pressure, 90, 215).round(0)

    heart_rate = np.select(
        [is_severe, is_at_risk, is_general],
        [rng.normal(102, 16, num_records),
         rng.normal(82, 13, num_records),
         rng.normal(74, 9, num_records)]
    )
    heart_rate = np.clip(heart_rate, 45, 150).round(0)

    blood_sugar = np.select(
        [is_severe, is_at_risk, is_general],
        [rng.normal(185, 35, num_records),
         rng.normal(135, 25, num_records),
         rng.normal(94, 13, num_records)]
    )
    blood_sugar = np.clip(blood_sugar, 70, 300).round(0)

    cholesterol = np.select(
        [is_severe, is_at_risk, is_general],
        [rng.normal(265, 30, num_records),
         rng.normal(220, 28, num_records),
         rng.normal(178, 22, num_records)]
    )
    cholesterol = np.clip(cholesterol, 120, 340).round(0)

    family_history = np.select(
        [is_severe, is_at_risk, is_general],
        [rng.choice(["Yes", "No"], num_records, p=[0.7, 0.3]),
         rng.choice(["Yes", "No"], num_records, p=[0.5, 0.5]),
         rng.choice(["Yes", "No"], num_records, p=[0.18, 0.82])],
        default="No"
    )

    records = []
    for i in range(num_records):
        bmi = calculate_bmi(weight[i], height[i])
        risk = calculate_risk_score(
            age=age[i], bmi=bmi, blood_pressure=blood_pressure[i],
            heart_rate=heart_rate[i], blood_sugar=blood_sugar[i],
            cholesterol=cholesterol[i], family_history=family_history[i]
        )
        risk_level = classify_risk(risk["total_score"])

        records.append({
            "Age": int(age[i]),
            "Gender": gender[i],
            "Height": round(height[i], 1),
            "Weight": round(weight[i], 1),
            "BMI": bmi,
            "BloodPressure": int(blood_pressure[i]),
            "HeartRate": int(heart_rate[i]),
            "BloodSugar": int(blood_sugar[i]),
            "Cholesterol": int(cholesterol[i]),
            "FamilyHistory": family_history[i],
            "RiskLevel": risk_level,
        })

    df = pd.DataFrame.from_records(records)
    return df


def save_dataset(df: pd.DataFrame, path: str = "data/healthcare_data.csv") -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    print(f"Dataset saved to {path} ({len(df)} records)")
    print(df["RiskLevel"].value_counts())


if __name__ == "__main__":
    dataset = generate_dataset()
    save_dataset(dataset)
