"""
API Tests
---------
Uses FastAPI's TestClient (built on httpx) to test the API without
starting a real server. This means tests run fast and don't need
a port to be free.

Run:
    pytest tests/test_api.py -v
"""

import pytest
from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)

# ── Shared test fixture: a realistic high-risk customer ───────────────────────
HIGH_RISK_CUSTOMER = {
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
    "TotalCharges": 844.20,
}

# Low-risk: long tenure, two-year contract, auto payment
LOW_RISK_CUSTOMER = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "Yes",
    "tenure": 60,
    "PhoneService": "Yes",
    "MultipleLines": "Yes",
    "InternetService": "DSL",
    "OnlineSecurity": "Yes",
    "OnlineBackup": "Yes",
    "DeviceProtection": "Yes",
    "TechSupport": "Yes",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Two year",
    "PaperlessBilling": "No",
    "PaymentMethod": "Bank transfer (automatic)",
    "MonthlyCharges": 55.00,
    "TotalCharges": 3300.00,
}


# ── Health check ──────────────────────────────────────────────────────────────
def test_health_returns_200():
    response = client.get("/health")
    assert response.status_code == 200


def test_health_response_structure():
    response = client.get("/health")
    data = response.json()
    assert data["status"] == "ok"
    assert "model" in data
    assert "version" in data


# ── Predict: happy path ───────────────────────────────────────────────────────
def test_predict_returns_200():
    response = client.post("/predict", json=HIGH_RISK_CUSTOMER)
    assert response.status_code == 200


def test_predict_response_has_required_fields():
    response = client.post("/predict", json=HIGH_RISK_CUSTOMER)
    data = response.json()
    assert "churn_probability" in data
    assert "churn_prediction" in data
    assert "risk_level" in data


def test_predict_probability_is_between_0_and_1():
    response = client.post("/predict", json=HIGH_RISK_CUSTOMER)
    prob = response.json()["churn_probability"]
    assert 0.0 <= prob <= 1.0


def test_predict_risk_level_is_valid_value():
    response = client.post("/predict", json=HIGH_RISK_CUSTOMER)
    risk = response.json()["risk_level"]
    assert risk in ("Low", "Medium", "High")


def test_high_risk_customer_predicted_as_churn():
    """Month-to-month contract + fiber + short tenure → model should flag churn."""
    response = client.post("/predict", json=HIGH_RISK_CUSTOMER)
    data = response.json()
    assert data["churn_prediction"] is True
    assert data["churn_probability"] > 0.5


def test_low_risk_customer_predicted_as_no_churn():
    """Two-year contract + long tenure + auto payment → model should predict no churn."""
    response = client.post("/predict", json=LOW_RISK_CUSTOMER)
    data = response.json()
    assert data["churn_prediction"] is False
    assert data["churn_probability"] < 0.5


# ── Predict: validation errors ────────────────────────────────────────────────
def test_predict_missing_field_returns_422():
    """Pydantic should reject a request missing a required field."""
    bad_payload = {k: v for k, v in HIGH_RISK_CUSTOMER.items() if k != "tenure"}
    response = client.post("/predict", json=bad_payload)
    assert response.status_code == 422


def test_predict_wrong_type_returns_422():
    """tenure must be int — sending a string should fail validation."""
    bad_payload = {**HIGH_RISK_CUSTOMER, "tenure": "twelve"}
    response = client.post("/predict", json=bad_payload)
    assert response.status_code == 422


def test_predict_empty_body_returns_422():
    response = client.post("/predict", json={})
    assert response.status_code == 422
