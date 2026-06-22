"""
visualization.py
------------------
Generates the standard set of charts used in the dashboard and analysis
notebook:
    1. Age Distribution
    2. BMI Distribution
    3. Blood Sugar Distribution
    4. Cholesterol Distribution
    5. Risk Level Distribution
    6. Correlation Heatmap

Each function returns a Matplotlib Figure object so it can be rendered
directly inside Streamlit using st.pyplot(fig).
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

sns.set_style("whitegrid")

RISK_COLORS = {
    "Safe": "#2ecc71",
    "Medium": "#f1c40f",
    "High": "#e67e22",
    "Critical": "#e74c3c",
}
RISK_ORDER = ["Safe", "Medium", "High", "Critical"]


def plot_age_distribution(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.histplot(df["Age"], bins=20, kde=True, color="#3498db", ax=ax)
    ax.set_title("Age Distribution")
    ax.set_xlabel("Age")
    ax.set_ylabel("Count")
    fig.tight_layout()
    return fig


def plot_bmi_distribution(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.histplot(df["BMI"], bins=20, kde=True, color="#9b59b6", ax=ax)
    ax.set_title("BMI Distribution")
    ax.set_xlabel("BMI")
    ax.set_ylabel("Count")
    fig.tight_layout()
    return fig


def plot_blood_sugar_distribution(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.histplot(df["BloodSugar"], bins=20, kde=True, color="#e67e22", ax=ax)
    ax.set_title("Blood Sugar Distribution")
    ax.set_xlabel("Blood Sugar (mg/dL)")
    ax.set_ylabel("Count")
    fig.tight_layout()
    return fig


def plot_cholesterol_distribution(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.histplot(df["Cholesterol"], bins=20, kde=True, color="#e74c3c", ax=ax)
    ax.set_title("Cholesterol Distribution")
    ax.set_xlabel("Cholesterol (mg/dL)")
    ax.set_ylabel("Count")
    fig.tight_layout()
    return fig


def plot_risk_level_distribution(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(6, 4))
    order = [r for r in RISK_ORDER if r in df["RiskLevel"].unique()]
    colors = [RISK_COLORS[r] for r in order]
    sns.countplot(x="RiskLevel", data=df, order=order, palette=colors, ax=ax)
    ax.set_title("Risk Level Distribution")
    ax.set_xlabel("Risk Level")
    ax.set_ylabel("Number of Patients")
    fig.tight_layout()
    return fig


def plot_correlation_heatmap(df: pd.DataFrame):
    numeric_cols = ["Age", "Height", "Weight", "BMI", "BloodPressure",
                     "HeartRate", "BloodSugar", "Cholesterol"]
    corr = df[numeric_cols].corr()

    fig, ax = plt.subplots(figsize=(7, 5.5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Correlation Heatmap")
    fig.tight_layout()
    return fig
