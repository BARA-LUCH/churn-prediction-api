"""
app/main.py — Churn Prediction REST API
FastAPI + XGBoost + SQLite logging + Input validation
Built by Bara Luch
"""

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager
import time
import uvicorn

from app.model import ChurnModel
from app.schemas import PredictionRequest, PredictionResponse, BatchRequest, BatchResponse
from app.database import init_db, log_prediction, get_prediction_stats
from app.health import get_health_status

# ── Startup / Shutdown ────────────────────────────────────────────────────────
model = ChurnModel()

@asynccontextmanager
async def lifespan(app: FastAPI):
    print("🚀 Starting Churn Prediction API...")
    init_db()
    model.load_or_train()
    print("✅ API ready")
    yield
    print("👋 Shutting down")

# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Customer Churn Prediction API",
    description="""
## 🎯 Production ML API — Customer Churn Prediction

Built by **Bara Luch** — ML Engineer & Data Scientist

### Features
- Real-time churn probability scoring
- Batch prediction endpoint
- Full prediction logging to SQLite
- Model drift monitoring via Evidently AI
- Health check and model metadata endpoints

### Model
XGBoost classifier trained on US Telecom data (5,000 customers, 29% churn rate)
ROC-AUC: 0.96
    """,
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Middleware: request timing ────────────────────────────────────────────────
@app.middleware("http")
async def add_timing(request: Request, call_next):
    start = time.time()
    response = await call_next(request)
    response.headers["X-Response-Time"] = f"{(time.time()-start)*1000:.1f}ms"
    return response

# ── Routes ────────────────────────────────────────────────────────────────────
@app.get("/", tags=["Root"])
async def root():
    return {
        "api":     "Customer Churn Prediction API",
        "version": "1.0.0",
        "author":  "Bara Luch",
        "docs":    "/docs",
        "health":  "/health",
        "github":  "https://github.com/BARA-LUCH",
    }


@app.get("/health", tags=["Monitoring"])
async def health():
    """Full health check — model status, DB, prediction counts."""
    return get_health_status(model)


@app.get("/model/info", tags=["Model"])
async def model_info():
    """Model metadata, training stats, and feature list."""
    return model.get_info()


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict(request: PredictionRequest):
    """
    Predict churn probability for a single customer.

    Returns:
    - **churn_probability**: float 0-1
    - **churn_prediction**: boolean
    - **risk_level**: LOW / MEDIUM / HIGH
    - **top_risk_factors**: top 3 features driving the prediction
    - **prediction_id**: logged to DB for monitoring
    """
    try:
        result = model.predict_single(request.dict())
        log_prediction(request.dict(), result)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/batch", response_model=BatchResponse, tags=["Prediction"])
async def predict_batch(request: BatchRequest):
    """
    Predict churn for multiple customers in one call.
    Max 1,000 customers per request.
    """
    if len(request.customers) > 1000:
        raise HTTPException(status_code=400, detail="Max 1000 customers per batch")
    try:
        results = model.predict_batch([c.dict() for c in request.customers])
        for i, (customer, result) in enumerate(zip(request.customers, results["predictions"])):
            log_prediction(customer.dict(), result)
        return results
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/stats", tags=["Monitoring"])
async def prediction_stats():
    """Prediction statistics — volume, churn rate, avg probability."""
    return get_prediction_stats()


@app.get("/monitor/drift", tags=["Monitoring"])
async def drift_report():
    """Data drift report comparing recent predictions to training data."""
    from monitoring.drift import generate_drift_report
    return generate_drift_report(model)


if __name__ == "__main__":
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
