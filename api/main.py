"""
FastAPI Churn Prediction Service
---------------------------------
Exposes two endpoints:
  GET  /health        — liveness check (used by Docker/k8s)
  POST /predict       — takes one customer's features, returns churn probability

Run locally:
    uvicorn api.main:app --reload --port 8000
"""

import pickle
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# ── Load model artifacts once at startup ──────────────────────────────────────
with open("models/rf_model.pkl", "rb") as f:
    MODEL = pickle.load(f)

with open("models/preprocessor.pkl", "rb") as f:
    PREPROCESSOR = pickle.load(f)

with open("models/feature_names.pkl", "rb") as f:
    FEATURE_NAMES = pickle.load(f)

# ── FastAPI app ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="Churn Prediction API",
    description="Predicts customer churn probability using a Random Forest model trained on IBM Telco data.",
    version="1.0.0",
)


# ── Request schema (Pydantic validates every field automatically) ──────────────
class CustomerFeatures(BaseModel):
    """
    One customer's features. All fields match the original Telco dataset columns.
    Pydantic will return a clear 422 error if any field is missing or wrong type.
    """
    gender: str = Field(..., example="Male")
    SeniorCitizen: int = Field(..., example=0, ge=0, le=1)
    Partner: str = Field(..., example="Yes")
    Dependents: str = Field(..., example="No")
    tenure: int = Field(..., example=12, ge=0)
    PhoneService: str = Field(..., example="Yes")
    MultipleLines: str = Field(..., example="No phone service")
    InternetService: str = Field(..., example="Fiber optic")
    OnlineSecurity: str = Field(..., example="No")
    OnlineBackup: str = Field(..., example="Yes")
    DeviceProtection: str = Field(..., example="No")
    TechSupport: str = Field(..., example="No")
    StreamingTV: str = Field(..., example="No")
    StreamingMovies: str = Field(..., example="No")
    Contract: str = Field(..., example="Month-to-month")
    PaperlessBilling: str = Field(..., example="Yes")
    PaymentMethod: str = Field(..., example="Electronic check")
    MonthlyCharges: float = Field(..., example=70.35)
    TotalCharges: float = Field(..., example=844.20)


# ── Response schema ───────────────────────────────────────────────────────────
class PredictionResponse(BaseModel):
    churn_probability: float = Field(..., description="Probability of churn (0–1)")
    churn_prediction: bool = Field(..., description="True = likely to churn")
    risk_level: str = Field(..., description="Low / Medium / High")


# ── Endpoints ─────────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    """Liveness check — returns 200 OK if the service is up."""
    return {"status": "ok", "model": "RandomForest", "version": "1.0.0"}


@app.post("/predict", response_model=PredictionResponse)
def predict(customer: CustomerFeatures):
    """
    Predict churn probability for a single customer.

    Steps:
    1. Convert Pydantic model → pandas DataFrame (one row)
    2. Run through the same preprocessor fitted during training
    3. Get probability from the Random Forest
    4. Map probability to a risk level for business users
    """
    try:
        # Step 1: dict → DataFrame (preserves column names for the preprocessor)
        input_df = pd.DataFrame([customer.model_dump()])

        # Step 2: preprocess (same pipeline as training — no data leakage)
        X = PREPROCESSOR.transform(input_df)

        # Step 3: predict probability of churn (class 1)
        prob = float(MODEL.predict_proba(X)[0][1])

        # Step 4: risk bucketing
        if prob < 0.35:
            risk = "Low"
        elif prob < 0.65:
            risk = "Medium"
        else:
            risk = "High"

        return PredictionResponse(
            churn_probability=round(prob, 4),
            churn_prediction=prob >= 0.5,
            risk_level=risk,
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── Auto-docs available at /docs (Swagger UI) and /redoc ─────────────────────
