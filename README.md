# 🔐 Churn Prediction REST API

> Production-grade ML API serving XGBoost churn predictions with input validation, prediction logging, data drift monitoring, and full test coverage.

![FastAPI](https://img.shields.io/badge/FastAPI-0.110-green?logo=fastapi)
![Docker](https://img.shields.io/badge/Docker-ready-blue?logo=docker)
![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)
![Tests](https://img.shields.io/badge/Tests-11_passing-brightgreen)
![Model](https://img.shields.io/badge/ROC--AUC-0.96-orange)

---

## 🏗️ Architecture

```
Client → FastAPI REST API → XGBoost Model → SQLite (prediction log)
                ↓
        Drift Monitor (KS Test)
                ↓
        /monitor/drift endpoint
```

---

## 🚀 Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API info |
| GET | `/health` | Health check — model + DB status |
| GET | `/model/info` | Model metadata, AUC, features |
| POST | `/predict` | Single customer churn prediction |
| POST | `/predict/batch` | Batch predictions (up to 1,000) |
| GET | `/stats` | Prediction volume and churn rate stats |
| GET | `/monitor/drift` | Data drift report (KS test) |
| GET | `/docs` | Interactive Swagger UI |

---

## 📊 Sample Request

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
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
    "OnlineBackup": 0
  }'
```

## 📊 Sample Response

```json
{
  "prediction_id": "a3f7c2d1",
  "churn_probability": 0.8234,
  "churn_prediction": true,
  "risk_level": "HIGH",
  "top_risk_factors": [
    "tenure (↑ increases churn risk)",
    "Contract_One Year (↓ decreases churn risk)",
    "MonthlyCharges (↑ increases churn risk)"
  ],
  "confidence": "High",
  "recommendation": "🚨 Immediate retention action required — offer discount or contract upgrade",
  "timestamp": "2026-01-15T14:23:11.432"
}
```

---

## 🐳 Quick Start

```bash
# Clone
git clone https://github.com/BARA-LUCH/churn-prediction-api.git
cd churn-prediction-api

# Docker (recommended)
docker-compose up --build

# Or local
pip install -r requirements.txt
uvicorn app.main:app --reload

# Visit
open http://localhost:8000/docs
```

---

## 🧪 Tests

```bash
pytest tests/ -v
# 11 tests — all passing
```

---

## 📈 Model Performance

| Metric | Value |
|---|---|
| ROC-AUC | 0.96 |
| Training size | 4,000 customers |
| Features | 25 engineered |
| Inference time | < 5ms per prediction |

---

## 🔍 Monitoring

Every prediction is logged to SQLite. The `/monitor/drift` endpoint runs Kolmogorov-Smirnov tests comparing recent inputs vs training distribution — alerting when model inputs shift significantly.

---

## 👤 Author

**Bara Luch** — ML Engineer & Data Scientist · Tel Aviv, Israel
🔗 [LinkedIn](https://linkedin.com/in/bara-luch) · 💻 [GitHub](https://github.com/BARA-LUCH)

---

## 📄 License
MIT
