"""
app.py
-------
Healthcare Risk Detection System
Streamlit Web Application Entry Point

Run with:
    streamlit run app.py
"""

import os
import sys
import streamlit as st
import pandas as pd

# Ensure src/ is importable when running via `streamlit run app.py`
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.dataset_generator import generate_dataset, save_dataset
from src.train_model import main as train_model_main
from src.prediction import load_trained_model, generate_full_prediction
from src.recommendation import get_recommendation
from src.bmi_calculator import bmi_status_icon
from src.rule_engine import parameter_status_icon
from src import visualization as viz

DATA_PATH = "data/healthcare_data.csv"
MODEL_PATH = "models/decision_tree.pkl"

RISK_THEME = {
    "Safe":     {"color": "#1e8e5a", "bg": "#e7f7ee", "border": "#34c77c"},
    "Medium":   {"color": "#9a6b00", "bg": "#fff6e0", "border": "#f1c40f"},
    "High":     {"color": "#b04a00", "bg": "#fff0e3", "border": "#e67e22"},
    "Critical": {"color": "#a31515", "bg": "#fde8e8", "border": "#e74c3c"},
}

# -----------------------------------------------------------------------
# PAGE CONFIG
# -----------------------------------------------------------------------
st.set_page_config(
    page_title="Healthcare Risk Detection System",
    page_icon="🏥",
    layout="wide",
)

# -----------------------------------------------------------------------
# GLOBAL STYLE
# -----------------------------------------------------------------------
st.markdown(
    """
    <style>
    .block-container { padding-top: 2rem; padding-bottom: 3rem; }
    h1, h2, h3 { font-weight: 700; }
    div[data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #eaecef;
        border-radius: 12px;
        padding: 0.6rem 0.8rem;
        box-shadow: 0 1px 2px rgba(0,0,0,0.04);
    }
    .section-title {
        font-size: 1.25rem;
        font-weight: 700;
        margin-bottom: 0.6rem;
    }
    .result-banner {
        border-radius: 18px;
        padding: 1.6rem 1.8rem;
        margin-bottom: 1.4rem;
        border: 1px solid;
    }
    .result-banner .emoji { font-size: 3rem; line-height: 1; }
    .result-banner .label { font-size: 1.6rem; font-weight: 800; }
    .result-banner .sub { font-size: 0.95rem; opacity: 0.85; }
    .tip-pill {
        display: inline-block;
        background: #f3f5f8;
        border-radius: 999px;
        padding: 0.4rem 0.9rem;
        margin: 0.2rem 0.3rem 0.2rem 0;
        font-size: 0.92rem;
    }
    .report-card {
        font-family: "Courier New", monospace;
        background: #0f1115;
        color: #e8eaed;
        border-radius: 14px;
        padding: 1.4rem 1.6rem;
        font-size: 0.95rem;
        line-height: 1.55;
        white-space: pre-wrap;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------
# ENSURE DATASET & MODEL EXIST (first-run setup)
# -----------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def ensure_assets_ready():
    if not os.path.exists(DATA_PATH):
        df = generate_dataset()
        save_dataset(df, DATA_PATH)
    if not os.path.exists(MODEL_PATH):
        train_model_main()
    return True


with st.spinner("Preparing dataset and model (first run only)..."):
    ensure_assets_ready()

model = load_trained_model(MODEL_PATH)
dataset_df = pd.read_csv(DATA_PATH)

# -----------------------------------------------------------------------
# HEADER
# -----------------------------------------------------------------------
st.title("🏥 Healthcare Risk Detection System")
st.caption("Rule-Based Medical Analysis combined with Decision Tree Machine Learning Prediction")

# -----------------------------------------------------------------------
# PATIENT INFORMATION FORM — main page, top of the dashboard
# -----------------------------------------------------------------------
with st.container(border=True):
    st.markdown('<div class="section-title">📝 Patient Information Form</div>', unsafe_allow_html=True)

    with st.form("patient_form"):
        f1, f2, f3, f4 = st.columns(4)
        with f1:
            name = st.text_input("Patient Name (optional)", value="")
            age = st.number_input("Age", min_value=1, max_value=120, value=28, step=1)
        with f2:
            gender = st.selectbox("Gender", ["Male", "Female"])
            height = st.number_input("Height (cm)", min_value=80.0, max_value=230.0, value=165.0, step=0.5)
        with f3:
            weight = st.number_input("Weight (kg)", min_value=20.0, max_value=250.0, value=58.0, step=0.5)
            blood_pressure = st.number_input("Blood Pressure (Systolic, mmHg)", min_value=70, max_value=250, value=118, step=1)
        with f4:
            heart_rate = st.number_input("Heart Rate (BPM)", min_value=30, max_value=200, value=72, step=1)
            blood_sugar = st.number_input("Blood Sugar - Fasting (mg/dL)", min_value=50, max_value=400, value=92, step=1)

        f5, f6, f7 = st.columns(3)
        with f5:
            cholesterol = st.number_input("Cholesterol (mg/dL)", min_value=80, max_value=500, value=180, step=1)
        with f6:
            family_history = st.selectbox("Family History of Chronic Illness", ["No", "Yes"])
        with f7:
            st.markdown("<br>", unsafe_allow_html=True)
            submitted = st.form_submit_button("🔍 Analyze Patient", use_container_width=True)

    st.caption(
        "ℹ️ This tool is for educational/demo purposes only and is **not** a substitute "
        "for professional medical advice."
    )

# -----------------------------------------------------------------------
# MAIN DASHBOARD — single continuous flow (no tabs)
# -----------------------------------------------------------------------
if submitted:
    result = generate_full_prediction(
        age=age, gender=gender, height=height, weight=weight,
        blood_pressure=blood_pressure, heart_rate=heart_rate,
        blood_sugar=blood_sugar, cholesterol=cholesterol,
        family_history=family_history, model=model
    )

    final_level = result["final_prediction"]
    rec = get_recommendation(final_level)
    theme = RISK_THEME[final_level]

    # ---------------- RESULT BANNER (instant headline result) ----------------
    st.markdown(
        f"""
        <div class="result-banner" style="background:{theme['bg']}; border-color:{theme['border']};">
            <div style="display:flex; align-items:center; gap:1.2rem;">
                <div class="emoji">{rec['emoji']}</div>
                <div>
                    <div class="label" style="color:{theme['color']};">{rec['title']}</div>
                    <div class="sub">Health Score: {result['health_score']}/100 &nbsp;•&nbsp;
                    Risk Score: {result['risk_score']}/{result['max_score']} &nbsp;•&nbsp;
                    {result['health_score_label']}</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ============================================================
    # SECTION 1 — PATIENT DETAILS
    # ============================================================
    with st.container(border=True):
        st.markdown('<div class="section-title">👤 Patient Details</div>', unsafe_allow_html=True)
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.metric("Age", f"{age} yrs")
        with c2:
            st.metric("Gender", gender)
        with c3:
            st.metric("Height / Weight", f"{height} cm / {weight} kg")
        with c4:
            st.metric("BMI", f"{result['bmi']} {bmi_status_icon(result['bmi'])}", help="Weight(kg) / Height(m)^2")

    # ============================================================
    # SECTION 2 — BMI & RISK ANALYSIS
    # ============================================================
    with st.container(border=True):
        st.markdown('<div class="section-title">📊 BMI &amp; Risk Analysis</div>', unsafe_allow_html=True)

        col1, col2 = st.columns([1, 2])
        with col1:
            st.metric("BMI", result["bmi"])
            st.write(f"**Category:** {result['bmi_category']} {bmi_status_icon(result['bmi'])}")
        with col2:
            st.caption("BMI scale (0 - 40)")
            st.progress(min(result["bmi"] / 40, 1.0))

        st.markdown("##### 🩺 Parameter Breakdown")
        params = [
            ("🩸 Blood Pressure", blood_pressure, "mmHg", 129, 139),
            ("🫀 Heart Rate", heart_rate, "BPM", 100, 100),
            ("🍬 Blood Sugar", blood_sugar, "mg/dL", 99, 125),
            ("🥚 Cholesterol", cholesterol, "mg/dL", 199, 239),
        ]
        p1, p2, p3, p4 = st.columns(4)
        for col, (label, value, unit, normal_max, borderline_max) in zip([p1, p2, p3, p4], params):
            icon = parameter_status_icon(value, normal_max, borderline_max)
            with col:
                st.write(f"{label}")
                st.write(f"**{value} {unit}** {icon}")

        st.markdown("##### 🎯 Risk Score Meter")
        score = result["risk_score"]
        max_score = result["max_score"]
        st.write(f"**Risk Score: {score}/{max_score}**")
        st.progress(score / max_score)

        with st.expander("View detailed point breakdown"):
            risk_breakdown_df = pd.DataFrame(
                list(result["breakdown"].items()), columns=["Parameter", "Points"]
            )
            st.dataframe(risk_breakdown_df, use_container_width=True, hide_index=True)

    # ============================================================
    # SECTION 3 — HEALTH SCORE  (directly below the sections above)
    # ============================================================
    with st.container(border=True):
        st.markdown('<div class="section-title">💯 Health Score</div>', unsafe_allow_html=True)
        hc1, hc2 = st.columns([1, 2])
        with hc1:
            st.metric("Health Score", f"{result['health_score']} / 100")
        with hc2:
            st.caption(result["health_score_label"])
            st.progress(result["health_score"] / 100)

    # ============================================================
    # SECTION 4 — FINAL PREDICTION & REPORT CARD
    # ============================================================
    with st.container(border=True):
        st.markdown('<div class="section-title">🧾 Final Prediction &amp; Report Card</div>', unsafe_allow_html=True)

        c1, c2, c3 = st.columns(3)
        c1.metric("Rule-Based Prediction", result["rule_based_prediction"])
        c2.metric("ML (Decision Tree) Prediction", result["ml_prediction"] or "N/A")
        c3.metric("Final Combined Prediction", final_level)

        if final_level == "Safe":
            st.success(f"{rec['emoji']} {rec['title']}")
        elif final_level == "Medium":
            st.warning(f"{rec['emoji']} {rec['title']}")
        else:
            st.error(f"{rec['emoji']} {rec['title']}")

        st.markdown("##### 📋 Health Report Card")

        report_text = f"""╔══════════════════════════════╗
   {rec['emoji']} HEALTH REPORT
╚══════════════════════════════╝

👤 Name: {name if name else "N/A"}
👤 Age: {age}
⚧ Gender: {gender}

📏 Height: {height} cm
⚖ Weight: {weight} kg

📊 BMI: {result['bmi']} {bmi_status_icon(result['bmi'])}

🩸 Blood Pressure: {blood_pressure} {parameter_status_icon(blood_pressure, 129, 139)}

🫀 Heart Rate: {heart_rate} {parameter_status_icon(heart_rate, 100, 100)}

🍬 Blood Sugar: {blood_sugar} {parameter_status_icon(blood_sugar, 99, 125)}

🥚 Cholesterol: {cholesterol} {parameter_status_icon(cholesterol, 199, 239)}

🧬 Family History: {family_history}

{rec['emoji']} {final_level.upper()}

💯 Health Score: {result['health_score']}/100

{result['health_score_label']}"""

        st.markdown(f'<div class="report-card">{report_text}</div>', unsafe_allow_html=True)

    # ============================================================
    # SECTION 5 — RECOMMENDATIONS
    # ============================================================
    with st.container(border=True):
        st.markdown('<div class="section-title">💡 Recommendations</div>', unsafe_allow_html=True)
        st.write(f"##### {rec['emoji']} {rec['title']}")
        st.write(rec["summary"])
        tips_html = "".join(f'<span class="tip-pill">{tip}</span>' for tip in rec["tips"])
        st.markdown(tips_html, unsafe_allow_html=True)

else:
    st.info("👆 Fill in the Patient Information Form above and click **Analyze Patient** to begin.")

# -----------------------------------------------------------------------
# DATASET VISUALIZATIONS (always visible, below everything else)
# -----------------------------------------------------------------------
st.markdown("---")
st.header("📈 Population Health Analytics")
st.caption(f"Based on the synthetic dataset of {len(dataset_df)} patient records.")

with st.expander("View Dataset Visualizations", expanded=False):
    v1, v2 = st.columns(2)
    with v1:
        st.pyplot(viz.plot_age_distribution(dataset_df))
        st.pyplot(viz.plot_blood_sugar_distribution(dataset_df))
        st.pyplot(viz.plot_risk_level_distribution(dataset_df))
    with v2:
        st.pyplot(viz.plot_bmi_distribution(dataset_df))
        st.pyplot(viz.plot_cholesterol_distribution(dataset_df))
        st.pyplot(viz.plot_correlation_heatmap(dataset_df))

st.markdown("---")
st.caption("⚕️ Healthcare Risk Detection System | Built with Python, Scikit-Learn & Streamlit | For educational purposes only.")
