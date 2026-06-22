# 🏥 Healthcare Risk Detection System

**Healthcare Risk Detection System Using Rule-Based Analysis and Decision Tree Classification**

A Python-based healthcare analytics web app that predicts a patient's overall
health risk (😊 Safe / 😐 Medium / 😟 High / 😨 Critical) by combining:

1. **Rule-Based Medical Analysis** — standard clinical threshold scoring.
2. **Machine Learning Prediction** — a Decision Tree Classifier trained on
   a synthetic patient dataset.

This project is built entirely with **free and open-source tools** — there is
no paid API, license, or subscription required anywhere in the stack.

---

## ✨ Features

- Interactive Streamlit dashboard with a patient intake form
- Automatic BMI calculation and classification
- Rule-based risk scoring (0–12) across 7 clinical parameters
- Decision Tree ML prediction trained on a 1,500-record synthetic dataset
- Combined "higher-risk-wins" final prediction logic
- Color-coded 🟢🟡🔴 parameter indicators
- Emoji-based health report card
- Health Score (0–100) with qualitative label
- Personalized recommendations per risk level
- Population-level visualizations (distributions + correlation heatmap)

---

## 🧰 Technology Stack (100% Free & Open Source)

| Purpose            | Library         |
|---------------------|------------------|
| App framework       | Streamlit        |
| Data handling        | Pandas, NumPy    |
| Visualization        | Matplotlib, Seaborn |
| Machine Learning      | Scikit-Learn (Decision Tree) |
| Model persistence    | Pickle           |

No paid services, no API keys, and no cloud billing are required to build or
run this project locally.

---

## 📁 Project Structure

```
Healthcare_Risk_Detection/
├── data/
│   └── healthcare_data.csv        # Auto-generated synthetic dataset
├── models/
│   └── decision_tree.pkl          # Auto-trained Decision Tree model
├── notebooks/
│   └── analysis.ipynb             # Exploratory data analysis notebook
├── src/
│   ├── dataset_generator.py       # Synthetic dataset generation
│   ├── bmi_calculator.py          # BMI calculation & classification
│   ├── rule_engine.py             # Rule-based risk scoring engine
│   ├── data_preprocessing.py      # Feature encoding & train/test split
│   ├── train_model.py             # Decision Tree training & evaluation
│   ├── prediction.py              # Combined rule + ML prediction logic
│   ├── recommendation.py          # Risk-based recommendations
│   └── visualization.py           # Charts (Matplotlib/Seaborn)
├── app.py                         # Streamlit web application
├── requirements.txt
└── README.md
```

---

## 🚀 Setup Instructions (Run Locally for Free)

### 1. Install Python
Make sure you have **Python 3.9+** installed.

### 2. Create a virtual environment (recommended)
```bash
python -m venv venv
source venv/bin/activate      # On Windows: venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. (Optional) Generate the dataset and train the model manually
The app will auto-generate these on first run, but you can also do it
explicitly:
```bash
python -m src.dataset_generator
python -m src.train_model
```

### 5. Run the Streamlit app
```bash
streamlit run app.py
```

The app will open automatically in your browser at `http://localhost:8501`.

---

## ☁️ Deploying for Free (No Hosting Cost)

You can host this project online at **zero cost** using:

- **[Streamlit Community Cloud](https://streamlit.io/cloud)** — free tier,
  connect your GitHub repo and deploy directly. Best option for this project.
- **[Hugging Face Spaces](https://huggingface.co/spaces)** — free Streamlit
  SDK space.
- **[Render](https://render.com)** free web service tier (with some sleep
  limitations on the free plan).

Steps for Streamlit Community Cloud:
1. Push this project to a public (or private) GitHub repository.
2. Go to share.streamlit.io and sign in with GitHub.
3. Select the repo, branch, and `app.py` as the entry point.
4. Click **Deploy** — you'll get a free public URL.

No credit card or payment is required for any of the steps above.

---

## 🧪 How the Risk Logic Works

### Rule-Based Risk Score (0–12)
| Parameter | Threshold | Points |
|---|---|---|
| Blood Pressure | ≥140 / 130–139 | +2 / +1 |
| Blood Sugar | ≥126 / 100–125 | +2 / +1 |
| Cholesterol | ≥240 / 200–239 | +2 / +1 |
| Heart Rate | <60 or >100 | +1 |
| BMI | ≥30 / 25–29.9 | +2 / +1 |
| Age | ≥60 / 45–59 | +2 / +1 |
| Family History | Yes | +1 |

### Risk Classification
| Score | Status |
|---|---|
| 0–3 | 😊 Safe |
| 4–7 | 😐 Medium Risk |
| 8–10 | 😟 High Risk |
| 11+ | 😨 Critical |

### Health Score
```
Health Score = 100 - (Risk Score × 10)
```

### Final Prediction
The app generates both a **rule-based** prediction and a **Decision Tree**
prediction. If they disagree, the higher-risk category wins
(`Critical > High > Medium > Safe`).

---

## ⚠️ Disclaimer

This project is for **educational and portfolio purposes only**. It is **not**
a certified medical device and must not be used for real clinical diagnosis
or treatment decisions. Always consult a licensed healthcare professional.

---

## 👤 Author Notes

This project is well-suited for a **PGDBDA / CDAC** portfolio, resume
project, or interview demonstration of applied data science and ML skills
(rule engines, feature engineering, classification modeling, and dashboard
development) — built entirely with free, open-source tooling.
