"""
tests/test_api.py — API test suite
Run with: pytest tests/ -v
"""

import pytest
from fastapi.testclient import TestClient
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.main import app

client = TestClient(app)

SAMPLE_CUSTOMER = {
    "tenure": 3,
    "MonthlyCharges": 85.5,
    "TotalCharges": 256.5,
    "Contract": "Month-to-Month",
    "PaymentMethod": "Electronic Check",
    "InternetService": "Fiber Optic",
    "OnlineSecurity": "No",
    "TechSupport": "No",
    "PaperlessBilling": 1,
    "SeniorCitizen": 0,
    "Partner": 0,
    "Dependents": 0,
    "PhoneService": 1,
    "MultipleLines": 0,
    "StreamingTV": 1,
    "StreamingMovies": 0,
    "DeviceProtection": 0,
    "OnlineBackup": 0,
}

LOW_RISK_CUSTOMER = {
    **SAMPLE_CUSTOMER,
    "tenure": 60,
    "Contract": "Two Year",
    "MonthlyCharges": 45.0,
    "TotalCharges": 2700.0,
    "OnlineSecurity": "Yes",
    "TechSupport": "Yes",
}


def test_root():
    r = client.get("/")
    assert r.status_code == 200
    assert "api" in r.json()


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    data = r.json()
    assert data["model"] == "loaded"
    assert data["status"] in ["healthy", "degraded"]


def test_model_info():
    r = client.get("/model/info")
    assert r.status_code == 200
    data = r.json()
    assert "roc_auc" in data
    assert data["roc_auc"] > 0.8


def test_predict_high_risk():
    r = client.post("/predict", json=SAMPLE_CUSTOMER)
    assert r.status_code == 200
    data = r.json()
    assert "churn_probability" in data
    assert 0 <= data["churn_probability"] <= 1
    assert data["risk_level"] in ["LOW", "MEDIUM", "HIGH"]
    assert len(data["top_risk_factors"]) > 0
    assert "prediction_id" in data


def test_predict_low_risk():
    r = client.post("/predict", json=LOW_RISK_CUSTOMER)
    assert r.status_code == 200
    data = r.json()
    assert data["churn_probability"] < 0.6


def test_predict_invalid_contract():
    bad = {**SAMPLE_CUSTOMER, "Contract": "InvalidContract"}
    r = client.post("/predict", json=bad)
    assert r.status_code == 422


def test_predict_missing_field():
    bad = {k: v for k, v in SAMPLE_CUSTOMER.items() if k != "tenure"}
    r = client.post("/predict", json=bad)
    assert r.status_code == 422


def test_batch_predict():
    r = client.post("/predict/batch", json={
        "customers": [SAMPLE_CUSTOMER, LOW_RISK_CUSTOMER, SAMPLE_CUSTOMER]
    })
    assert r.status_code == 200
    data = r.json()
    assert data["total_customers"] == 3
    assert len(data["predictions"]) == 3
    assert "processing_time_ms" in data


def test_batch_too_large():
    r = client.post("/predict/batch", json={
        "customers": [SAMPLE_CUSTOMER] * 1001
    })
    assert r.status_code == 400


def test_stats():
    r = client.get("/stats")
    assert r.status_code == 200


def test_drift():
    r = client.get("/monitor/drift")
    assert r.status_code == 200
    data = r.json()
    assert "overall_status" in data or "status" in data
