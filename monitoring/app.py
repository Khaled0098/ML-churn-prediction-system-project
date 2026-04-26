"""
Churn Prediction Monitoring Dashboard
--------------------------------------
A Streamlit app that shows:
  1. Model performance metrics on the test set
  2. Churn probability distribution
  3. Feature importance (top 15 features)
  4. Data drift report using Evidently (train vs test)

Run:
    streamlit run monitoring/app.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.metrics import (
    roc_auc_score, f1_score, accuracy_score,
    precision_score, recall_score, confusion_matrix,
    ConfusionMatrixDisplay,
)
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset
from evidently import ColumnMapping

from src.data_loader import load_raw_data
from src.pipeline import prepare_data, NUMERIC_COLS, BINARY_COLS, MULTI_CAT_COLS

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Churn Prediction Monitor",
    page_icon="📊",
    layout="wide",
)

# ── Load artifacts (cached so they only load once) ────────────────────────────
@st.cache_resource
def load_artifacts():
    with open("models/rf_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("models/preprocessor.pkl", "rb") as f:
        preprocessor = pickle.load(f)
    with open("models/feature_names.pkl", "rb") as f:
        feature_names = pickle.load(f)
    return model, preprocessor, feature_names


@st.cache_data
def load_data():
    df = load_raw_data()
    X_train, X_test, y_train, y_test, preprocessor, feature_names = prepare_data(df)
    return df, X_train, X_test, y_train, y_test


model, preprocessor, feature_names = load_artifacts()
df, X_train, X_test, y_train, y_test = load_data()

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# ── Header ────────────────────────────────────────────────────────────────────
st.title("📊 Churn Prediction Monitoring Dashboard")
st.caption("Random Forest model trained on IBM Telco dataset · Phase 6 of 6")

st.divider()

# ── Section 1: Key Metrics ────────────────────────────────────────────────────
st.subheader("Model Performance on Test Set")

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("ROC-AUC",   f"{roc_auc_score(y_test, y_prob):.4f}")
col2.metric("F1 Score",  f"{f1_score(y_test, y_pred):.4f}")
col3.metric("Accuracy",  f"{accuracy_score(y_test, y_pred):.4f}")
col4.metric("Precision", f"{precision_score(y_test, y_pred):.4f}")
col5.metric("Recall",    f"{recall_score(y_test, y_pred):.4f}")

st.divider()

# ── Section 2: Confusion Matrix + Probability Distribution ────────────────────
st.subheader("Predictions Analysis")

col_left, col_right = st.columns(2)

with col_left:
    st.markdown("**Confusion Matrix**")
    fig, ax = plt.subplots(figsize=(4, 3))
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=["No Churn", "Churn"])
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title("Confusion Matrix")
    st.pyplot(fig)
    plt.close()

with col_right:
    st.markdown("**Churn Probability Distribution**")
    fig, ax = plt.subplots(figsize=(4, 3))
    ax.hist(y_prob[y_test == 0], bins=30, alpha=0.6, label="No Churn", color="steelblue")
    ax.hist(y_prob[y_test == 1], bins=30, alpha=0.6, label="Churn", color="tomato")
    ax.set_xlabel("Predicted Probability of Churn")
    ax.set_ylabel("Count")
    ax.set_title("Probability Distribution by True Label")
    ax.legend()
    st.pyplot(fig)
    plt.close()

st.divider()

# ── Section 3: Feature Importance ────────────────────────────────────────────
st.subheader("Top 15 Feature Importances")

importances = model.feature_importances_
indices = np.argsort(importances)[::-1][:15]
top_features = [feature_names[i] for i in indices]
top_importances = importances[indices]

fig, ax = plt.subplots(figsize=(8, 4))
ax.barh(top_features[::-1], top_importances[::-1], color="steelblue")
ax.set_xlabel("Importance Score")
ax.set_title("Random Forest Feature Importances (Top 15)")
plt.tight_layout()
st.pyplot(fig)
plt.close()

st.divider()

# ── Section 4: Evidently Data Drift Report ────────────────────────────────────
st.subheader("Data Drift Report (Train vs Test)")
st.caption("Evidently checks whether the statistical distribution of features has shifted between train and test. In production, you would compare train vs live data.")

ALL_FEATURE_COLS = NUMERIC_COLS + BINARY_COLS + MULTI_CAT_COLS

# Rebuild raw train/test splits (before preprocessing) for Evidently
# Evidently needs original DataFrames, not numpy arrays
from sklearn.model_selection import train_test_split
from src.pipeline import clean_raw, TARGET, DROP_COLS

df_clean = clean_raw(df)
X_raw = df_clean.drop(columns=[TARGET])
y_raw = df_clean[TARGET]
X_train_raw, X_test_raw, _, _ = train_test_split(
    X_raw, y_raw, test_size=0.2, random_state=42, stratify=y_raw
)

column_mapping = ColumnMapping(
    target=None,
    numerical_features=NUMERIC_COLS,
    categorical_features=BINARY_COLS + MULTI_CAT_COLS,
)

if st.button("Generate Drift Report"):
    with st.spinner("Running Evidently drift analysis..."):
        report = Report(metrics=[DataDriftPreset()])
        report.run(
            reference_data=X_train_raw[ALL_FEATURE_COLS],
            current_data=X_test_raw[ALL_FEATURE_COLS],
            column_mapping=column_mapping,
        )
        report.save_html("monitoring/drift_report.html")

    st.success("Drift report generated!")
    with open("monitoring/drift_report.html", "r") as f:
        html = f.read()
    st.components.v1.html(html, height=600, scrolling=True)
