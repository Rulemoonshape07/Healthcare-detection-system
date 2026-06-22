"""
train_model.py
----------------
Trains a Decision Tree Classifier on the healthcare dataset to predict
RiskLevel, evaluates its accuracy, and saves the trained model to
models/decision_tree.pkl using pickle.

Run directly:
    python -m src.train_model
"""

import os
import pickle

from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from src.data_preprocessing import load_dataset, get_train_test_split

MODEL_PATH = "models/decision_tree.pkl"


def train_decision_tree(X_train, y_train, max_depth: int = 6, random_state: int = 42) -> DecisionTreeClassifier:
    model = DecisionTreeClassifier(
        max_depth=max_depth,
        random_state=random_state,
        criterion="gini",
        class_weight="balanced"
    )
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test) -> dict:
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)
    matrix = confusion_matrix(y_test, y_pred)
    return {"accuracy": acc, "report": report, "confusion_matrix": matrix}


def save_model(model, path: str = MODEL_PATH) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(model, f)
    print(f"Model saved to {path}")


def load_model(path: str = MODEL_PATH) -> DecisionTreeClassifier:
    with open(path, "rb") as f:
        return pickle.load(f)


def main():
    print("Loading dataset...")
    df = load_dataset()

    print("Splitting train/test sets...")
    X_train, X_test, y_train, y_test = get_train_test_split(df)

    print("Training Decision Tree Classifier...")
    model = train_decision_tree(X_train, y_train)

    print("Evaluating model...")
    results = evaluate_model(model, X_test, y_test)
    print(f"\nAccuracy: {results['accuracy']:.4f}\n")
    print("Classification Report:")
    print(results["report"])
    print("Confusion Matrix:")
    print(results["confusion_matrix"])

    save_model(model)


if __name__ == "__main__":
    main()
