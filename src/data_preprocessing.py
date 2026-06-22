"""
data_preprocessing.py
-----------------------
Loads the raw healthcare dataset and prepares it for model training:
encodes categorical variables, separates features/target, and performs
the train/test split.
"""

import pandas as pd
from sklearn.model_selection import train_test_split

FEATURE_COLUMNS = [
    "Age", "BMI", "BloodPressure", "HeartRate",
    "BloodSugar", "Cholesterol", "FamilyHistory"
]
TARGET_COLUMN = "RiskLevel"


def load_dataset(path: str = "data/healthcare_data.csv") -> pd.DataFrame:
    return pd.read_csv(path)


def encode_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encode categorical columns into numeric form for the ML model.
    FamilyHistory: Yes -> 1, No -> 0
    """
    df = df.copy()
    df["FamilyHistory"] = df["FamilyHistory"].map({"Yes": 1, "No": 0})
    return df


def get_train_test_split(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    df_encoded = encode_features(df)

    X = df_encoded[FEATURE_COLUMNS]
    y = df_encoded[TARGET_COLUMN]

    # Stratified split keeps class proportions balanced between train/test,
    # but falls back to a plain split if any class has too few members
    # (e.g. very rare "Critical" cases) to be stratified.
    min_class_count = y.value_counts().min()
    stratify_arg = y if min_class_count >= 2 else None

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify_arg
    )
    return X_train, X_test, y_train, y_test


def prepare_single_input(age, bmi, blood_pressure, heart_rate,
                          blood_sugar, cholesterol, family_history) -> pd.DataFrame:
    """
    Prepare a single patient's data (as entered in the Streamlit form)
    into the same format expected by the trained model.
    """
    family_history_encoded = 1 if str(family_history).strip().lower() == "yes" else 0

    data = {
        "Age": [age],
        "BMI": [bmi],
        "BloodPressure": [blood_pressure],
        "HeartRate": [heart_rate],
        "BloodSugar": [blood_sugar],
        "Cholesterol": [cholesterol],
        "FamilyHistory": [family_history_encoded],
    }
    return pd.DataFrame(data)


if __name__ == "__main__":
    df = load_dataset()
    X_train, X_test, y_train, y_test = get_train_test_split(df)
    print("Train shape:", X_train.shape)
    print("Test shape:", X_test.shape)
