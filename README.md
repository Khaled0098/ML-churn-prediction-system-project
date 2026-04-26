# Churn Prediction System

An end-to-end machine learning system that predicts customer churn for a telecom company. Built as a portfolio project covering the full ML lifecycle: data exploration → feature engineering → model training → REST API deployment → monitoring dashboard.

---

## Project Architecture

```
Data (CSV)
    │
    ▼
EDA Notebook          ← Exploratory analysis, hypothesis validation
    │
    ▼
Feature Pipeline      ← Cleaning, encoding, scaling (sklearn ColumnTransformer)
    │
    ▼
Model Training        ← 3 models compared, logged to MLflow, SHAP explainability
    │
    ▼
FastAPI REST API      ← Serves predictions, containerized with Docker
    │
    ▼
Streamlit Dashboard   ← CRM-style customer lookup with risk scoring
```

---

## Results

| Model | ROC-AUC | F1 Score | Recall (Churn) |
|---|---|---|---|
| Logistic Regression | 0.8417 | 0.614 | 0.783 |
| **Random Forest** ✓ | **0.8434** | **0.631** | **0.765** |
| XGBoost | 0.8390 | 0.623 | 0.757 |

**Random Forest selected** as the production model. All experiments tracked in MLflow.

**Key findings from SHAP analysis:**
- `tenure` — customers with < 12 months are highest risk
- `Contract` — month-to-month customers churn 3x more than two-year contracts
- `MonthlyCharges` — higher bills increase churn probability
- `InternetService` — fiber optic customers churn more than DSL

---

## Tech Stack

| Layer | Technology |
|---|---|
| Data & EDA | pandas, matplotlib, seaborn |
| ML Models | scikit-learn, XGBoost |
| Explainability | SHAP |
| Experiment Tracking | MLflow |
| Class Imbalance | class_weight='balanced', scale_pos_weight |
| API | FastAPI + Pydantic + uvicorn |
| Containerization | Docker |
| Testing | pytest + FastAPI TestClient |
| Dashboard | Streamlit |
| Drift Detection | Evidently |

---

## Project Structure

```
├── data/
│   └── raw/telco_churn.csv       # IBM Telco dataset (7,043 customers)
├── notebooks/
│   └── 01_eda.ipynb              # Exploratory data analysis
├── src/
│   ├── data_loader.py            # CSV loading with logging
│   ├── pipeline.py               # Feature engineering & preprocessing
│   └── train.py                  # Model training & MLflow logging
├── api/
│   └── main.py                   # FastAPI prediction service
├── monitoring/
│   ├── app.py                    # Model performance dashboard
│   └── customer_lookup.py        # CRM-style customer risk lookup
├── models/                       # Saved model artifacts (pickle)
├── outputs/                      # SHAP plots (PNG)
├── tests/
│   └── test_api.py               # 11 API tests (pytest)
├── Dockerfile
├── requirements.txt
└── conftest.py
```

---

## Dataset

**IBM Telco Customer Churn** — 7,043 customers, 21 features, 26.5% churn rate.

Features include: contract type, internet service, tenure, monthly charges, payment method, and 15 additional service/demographic attributes.

**Key challenge:** Class imbalance (73.5% no churn vs 26.5% churn) — handled with `class_weight='balanced'` for sklearn models and `scale_pos_weight` for XGBoost.

---

## Quick Start

### 1. Clone & setup

```bash
git clone <your-repo-url>
cd ML-churn-prediction-system-project

python3.11 -m venv churn-prediction
source churn-prediction/bin/activate
pip install -r requirements.txt
```

### 2. Train models

```bash
python -m src.train
```

This trains 3 models, logs all metrics and SHAP plots to MLflow, and saves the best model to `models/`.

### 3. View MLflow experiment tracking

```bash
mlflow ui --port 5001
# Open http://127.0.0.1:5001
```

### 4. Run the prediction API

```bash
uvicorn api.main:app --port 8000
# Swagger UI at http://127.0.0.1:8000/docs
```

### 5. Run tests

```bash
pytest tests/test_api.py -v
```

### 6. Run the monitoring dashboard

```bash
# Terminal 1 — API must be running
uvicorn api.main:app --port 8000

# Terminal 2 — Dashboard
streamlit run monitoring/customer_lookup.py
# Open http://localhost:8501
```

### 7. Run with Docker

```bash
docker build -t churn-api .
docker run -p 8000:8000 churn-api
```

---

## API Reference

### `POST /predict`

Predict churn probability for a single customer.

**Request body:**
```json
{
  "gender": "Male",
  "SeniorCitizen": 0,
  "Partner": "Yes",
  "Dependents": "No",
  "tenure": 12,
  "PhoneService": "Yes",
  "MultipleLines": "No phone service",
  "InternetService": "Fiber optic",
  "OnlineSecurity": "No",
  "OnlineBackup": "Yes",
  "DeviceProtection": "No",
  "TechSupport": "No",
  "StreamingTV": "No",
  "StreamingMovies": "No",
  "Contract": "Month-to-month",
  "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check",
  "MonthlyCharges": 70.35,
  "TotalCharges": 844.20
}
```

**Response:**
```json
{
  "churn_probability": 0.7704,
  "churn_prediction": true,
  "risk_level": "High"
}
```

### `GET /health`

```json
{"status": "ok", "model": "RandomForest", "version": "1.0.0"}
```

---

## Key Design Decisions

**Why stratified train/test split?**
Without stratification, a random split could produce a test set with only 20% churn instead of 26.5%. This would make accuracy look artificially higher and mislead evaluation.

**Why fit the preprocessor only on train data?**
If the scaler learned mean/std from the test set, the model would have "seen" test data during training — this is data leakage. The test set must remain completely unseen until final evaluation.

**Why ROC-AUC and F1 over accuracy?**
A model that always predicts "no churn" gets 73.5% accuracy but is completely useless. ROC-AUC measures ranking ability; F1 balances precision and recall for the minority class.

**Why Random Forest over XGBoost here?**
On smaller datasets (~7K rows), Random Forest often matches or beats XGBoost. XGBoost's advantage grows with data size and when hyperparameter tuning is applied.

---

## Author

Built as a portfolio project demonstrating end-to-end ML engineering skills.
