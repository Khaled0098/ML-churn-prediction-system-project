"""
Customer Churn Risk — Professional CRM Dashboard
-------------------------------------------------
Simulates how a real company would use the churn prediction API.

Usage:
    streamlit run monitoring/customer_lookup.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import requests
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import streamlit as st

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Churn Risk CRM",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* Main background */
.stApp { background-color: #0f1117; }

/* Card style */
.card {
    background: #1e2130;
    border-radius: 12px;
    padding: 20px 24px;
    margin-bottom: 16px;
    border: 1px solid #2d3250;
}

/* Risk gauge text */
.risk-high   { color: #ff4b4b; font-size: 2rem; font-weight: 700; }
.risk-medium { color: #ffa500; font-size: 2rem; font-weight: 700; }
.risk-low    { color: #21c45d; font-size: 2rem; font-weight: 700; }

/* Metric overrides */
[data-testid="stMetricValue"] { font-size: 1.6rem !important; font-weight: 700; }
[data-testid="stMetricLabel"] { font-size: 0.85rem !important; color: #9ca3af; }

/* Sidebar */
[data-testid="stSidebar"] { background-color: #161925; border-right: 1px solid #2d3250; }

/* Divider */
hr { border-color: #2d3250; }

/* Table */
[data-testid="stDataFrame"] { border-radius: 8px; overflow: hidden; }

/* Hide streamlit branding */
#MainMenu, footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

API_URL = "http://127.0.0.1:8000/predict"

# ── Load the "database" ───────────────────────────────────────────────────────
@st.cache_data
def load_database():
    df = pd.read_csv("data/raw/telco_churn.csv")
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)
    return df

df = load_database()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📡 Churn Risk CRM")
    st.markdown("*Powered by Random Forest · IBM Telco Dataset*")
    st.divider()

    st.markdown("### Search Customer")
    customer_id = st.text_input(
        "",
        placeholder="e.g. 7590-VHVEG",
        label_visibility="collapsed",
    )
    search = st.button("Analyze Churn Risk", type="primary", use_container_width=True)

    st.divider()
    st.markdown("### Sample Customer IDs")
    sample_df = df[["customerID", "Contract", "Churn"]].sample(8, random_state=7)
    for _, r in sample_df.iterrows():
        churn_icon = "🔴" if r["Churn"] == "Yes" else "🟢"
        st.markdown(f"`{r['customerID']}` {churn_icon} {r['Contract'][:10]}")

    st.divider()
    st.caption("🔴 = churned  🟢 = stayed")
    st.caption(f"Database: {len(df):,} customers")

# ── Main area header ──────────────────────────────────────────────────────────
st.markdown("# Customer Churn Risk Dashboard")
st.markdown("Enter a Customer ID in the sidebar to get a full AI-powered churn risk analysis.")

# ── Dataset overview (shown before any search) ────────────────────────────────
if not search or not customer_id:
    st.divider()
    st.markdown("### 📊 Dataset Overview")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Customers", f"{len(df):,}")
    c2.metric("Churn Rate", f"{(df['Churn']=='Yes').mean()*100:.1f}%")
    c3.metric("Avg Monthly Charges", f"${df['MonthlyCharges'].mean():.2f}")
    c4.metric("Avg Tenure", f"{df['tenure'].mean():.0f} months")

    st.divider()
    st.markdown("### 🏆 High-Risk Customers (Month-to-month, tenure < 12)")
    high_risk = df[
        (df["Contract"] == "Month-to-month") &
        (df["tenure"] < 12)
    ][["customerID", "tenure", "MonthlyCharges", "InternetService", "Churn"]].head(10)
    high_risk.columns = ["Customer ID", "Tenure", "Monthly Charges", "Internet", "Churned"]
    st.dataframe(high_risk, use_container_width=True, hide_index=True)
    st.stop()

# ── Lookup ────────────────────────────────────────────────────────────────────
customer_id = customer_id.strip()
row = df[df["customerID"] == customer_id]

if row.empty:
    st.error(f"Customer ID **{customer_id}** not found. Try one of the sample IDs from the sidebar.")
    st.stop()

row = row.iloc[0]

payload = {
    "gender":           row["gender"],
    "SeniorCitizen":    int(row["SeniorCitizen"]),
    "Partner":          row["Partner"],
    "Dependents":       row["Dependents"],
    "tenure":           int(row["tenure"]),
    "PhoneService":     row["PhoneService"],
    "MultipleLines":    row["MultipleLines"],
    "InternetService":  row["InternetService"],
    "OnlineSecurity":   row["OnlineSecurity"],
    "OnlineBackup":     row["OnlineBackup"],
    "DeviceProtection": row["DeviceProtection"],
    "TechSupport":      row["TechSupport"],
    "StreamingTV":      row["StreamingTV"],
    "StreamingMovies":  row["StreamingMovies"],
    "Contract":         row["Contract"],
    "PaperlessBilling": row["PaperlessBilling"],
    "PaymentMethod":    row["PaymentMethod"],
    "MonthlyCharges":   float(row["MonthlyCharges"]),
    "TotalCharges":     float(row["TotalCharges"]),
}

try:
    with st.spinner("Calling prediction API..."):
        response = requests.post(API_URL, json=payload, timeout=5)
    result = response.json()
except requests.exceptions.ConnectionError:
    st.error("API is offline. Run: `uvicorn api.main:app --port 8000`")
    st.stop()

prob       = result["churn_probability"]
prediction = result["churn_prediction"]
risk       = result["risk_level"]
actual     = row["Churn"]

# ── Risk banner ───────────────────────────────────────────────────────────────
risk_color = {"High": "#ff4b4b", "Medium": "#ffa500", "Low": "#21c45d"}[risk]
risk_emoji = {"High": "🔴", "Medium": "🟡", "Low": "🟢"}[risk]
risk_label = {"High": "HIGH RISK", "Medium": "MEDIUM RISK", "Low": "LOW RISK"}[risk]

st.markdown(f"""
<div style="background:{risk_color}18; border:2px solid {risk_color};
     border-radius:12px; padding:20px 28px; margin-bottom:24px;">
  <span style="font-size:2rem; font-weight:800; color:{risk_color};">
    {risk_emoji} {risk_label} — {prob*100:.1f}% Churn Probability
  </span><br>
  <span style="color:#9ca3af; font-size:0.9rem;">
    Customer {customer_id} · Analyzed by Random Forest ML Model
  </span>
</div>
""", unsafe_allow_html=True)

# ── Row 1: Gauge + Metrics + Verdict ─────────────────────────────────────────
col_gauge, col_metrics, col_verdict = st.columns([1, 1.2, 1])

with col_gauge:
    st.markdown("#### Churn Probability")
    fig, ax = plt.subplots(figsize=(3.5, 2.2), subplot_kw=dict(aspect="equal"))
    fig.patch.set_facecolor("#1e2130")
    ax.set_facecolor("#1e2130")

    # Background arc
    theta = np.linspace(np.pi, 0, 100)
    ax.plot(np.cos(theta), np.sin(theta), color="#2d3250", linewidth=18, solid_capstyle="round")

    # Filled arc
    fill = np.linspace(np.pi, np.pi - prob * np.pi, 100)
    color = risk_color
    ax.plot(np.cos(fill), np.sin(fill), color=color, linewidth=18, solid_capstyle="round")

    # Center text
    ax.text(0, -0.15, f"{prob*100:.0f}%", ha="center", va="center",
            fontsize=28, fontweight="bold", color=color)
    ax.text(0, -0.48, risk_label, ha="center", va="center",
            fontsize=9, color="#9ca3af")
    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-0.6, 1.2)
    ax.axis("off")
    plt.tight_layout(pad=0)
    st.pyplot(fig, use_container_width=True)
    plt.close()

with col_metrics:
    st.markdown("#### Customer Details")
    details = {
        "Contract":     row["Contract"],
        "Tenure":       f"{row['tenure']} months",
        "Monthly":      f"${row['MonthlyCharges']:.2f}",
        "Lifetime":     f"${row['TotalCharges']:.2f}",
        "Internet":     row["InternetService"],
        "Payment":      row["PaymentMethod"][:22],
        "Security":     row["OnlineSecurity"],
        "Tech Support": row["TechSupport"],
    }
    for k, v in details.items():
        cols = st.columns([1, 1.5])
        cols[0].markdown(f"<span style='color:#9ca3af;font-size:0.85rem'>{k}</span>", unsafe_allow_html=True)
        cols[1].markdown(f"<span style='font-weight:600'>{v}</span>", unsafe_allow_html=True)

with col_verdict:
    st.markdown("#### Model Verdict")

    model_says = "Will Churn" if prediction else "Will Stay"
    actual_outcome = "Churned" if actual == "Yes" else "Stayed"

    st.metric("Model Prediction", model_says)
    st.metric("Actual Outcome", actual_outcome)

    correct = (actual == "Yes") == prediction
    if correct:
        st.success("✓ Model was correct")
    else:
        label = "False Negative — missed churner" if actual == "Yes" else "False Positive — wrong flag"
        st.warning(f"✗ {label}")

    st.markdown("<br>", unsafe_allow_html=True)
    lifetime_value = float(row["TotalCharges"])
    monthly = float(row["MonthlyCharges"])
    st.metric("Est. Revenue at Risk", f"${monthly * 12:.0f}/yr")

# ── Row 2: Risk factors + Recommended actions ─────────────────────────────────
st.divider()
col_factors, col_actions = st.columns(2)

with col_factors:
    st.markdown("#### ⚠️ Risk Factors Detected")

    factors = []
    if row["Contract"] == "Month-to-month":
        factors.append(("Contract Type", "Month-to-month — easiest to cancel", "high"))
    if row["tenure"] < 12:
        factors.append(("Short Tenure", f"Only {row['tenure']} months — low switching cost", "high"))
    if row["InternetService"] == "Fiber optic":
        factors.append(("Fiber Optic", "Fiber customers churn more often", "medium"))
    if row["OnlineSecurity"] == "No":
        factors.append(("No Online Security", "Missing add-on — less product stickiness", "medium"))
    if row["TechSupport"] == "No":
        factors.append(("No Tech Support", "Missing add-on — less product stickiness", "medium"))
    if row["PaymentMethod"] == "Electronic check":
        factors.append(("Payment Method", "Electronic check is correlated with churn", "low"))
    if row["PaperlessBilling"] == "Yes":
        factors.append(("Paperless Billing", "Slightly correlated with churn", "low"))

    if not factors:
        st.success("No major risk factors detected for this customer.")
    else:
        for name, desc, level in factors:
            icon = {"high": "🔴", "medium": "🟡", "low": "🔵"}[level]
            st.markdown(f"{icon} **{name}** — {desc}")

with col_actions:
    st.markdown("#### 💡 Recommended Actions")

    if risk == "High":
        st.markdown("""
🚨 **Immediate Retention Intervention**

1. **Call within 24 hours** — assign to senior retention specialist
2. **Offer contract upgrade** — Month-to-month → 1-year at 15% discount
3. **Bundle add-ons** — free OnlineSecurity + TechSupport for 3 months
4. **Loyalty credit** — apply $20 account credit immediately
5. **Escalation flag** — add to daily retention team review queue
        """)
    elif risk == "Medium":
        st.markdown("""
🟡 **Proactive Engagement**

1. **Email campaign** — personalized loyalty rewards within 48h
2. **Service upgrade offer** — discounted bundle at next billing cycle
3. **Check-in call** — schedule for next week
4. **NPS survey** — send to understand satisfaction level
        """)
    else:
        st.markdown("""
✅ **Standard Care**

1. **No immediate action needed** — customer is stable
2. **Include in quarterly NPS** — monitor satisfaction
3. **Upsell opportunity** — consider premium tier upgrade offer
4. **Review at next monthly cycle**
        """)

# ── Row 3: Similar customers ──────────────────────────────────────────────────
st.divider()
st.markdown("#### 👥 Similar Customers (same contract type)")
similar = df[
    (df["Contract"] == row["Contract"]) &
    (df["customerID"] != customer_id)
][["customerID", "tenure", "MonthlyCharges", "InternetService", "TechSupport", "Churn"]].sample(
    min(8, len(df)), random_state=42
)
similar.columns = ["Customer ID", "Tenure", "Monthly $", "Internet", "Tech Support", "Churned"]
st.dataframe(similar, use_container_width=True, hide_index=True)
churn_rate = (similar["Churned"] == "Yes").mean()
st.caption(f"Churn rate among similar customers: **{churn_rate*100:.0f}%** — "
           f"{'above' if churn_rate > 0.265 else 'below'} the overall 26.5% average")
