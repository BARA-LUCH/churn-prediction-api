"""
app/model.py — XGBoost Churn Model
Trains, saves, loads, predicts, and explains with SHAP
"""

import numpy as np
import pandas as pd
import pickle
import uuid
import os
from datetime import datetime
from typing import List, Dict

from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, classification_report
import shap


# ── Synthetic training data (same as HF space) ───────────────────────────────
def _generate_data(n=5000):
    np.random.seed(42)
    n_churn  = int(n * 0.29)
    n_normal = n - n_churn

    contract_types = ["Month-to-Month", "One Year", "Two Year"]
    payment_methods = ["Electronic Check", "Mailed Check", "Bank Transfer", "Credit Card"]
    internet_types = ["Fiber Optic", "DSL", "No"]

    def make(count, is_churn):
        contracts = np.random.choice(
            contract_types, count,
            p=[0.72, 0.18, 0.10] if is_churn else [0.38, 0.32, 0.30]
        )
        tenure   = np.random.exponential(8, count).clip(1, 12).astype(int) if is_churn \
                   else np.random.exponential(35, count).clip(1, 72).astype(int)
        monthly  = np.random.normal(75, 18, count).clip(20, 120) if is_churn \
                   else np.random.normal(55, 20, count).clip(20, 120)
        return pd.DataFrame({
            "tenure":            tenure,
            "MonthlyCharges":    monthly.round(2),
            "TotalCharges":      (monthly * tenure).round(2),
            "Contract":          contracts,
            "PaymentMethod":     np.random.choice(payment_methods, count),
            "InternetService":   np.random.choice(internet_types, count, p=[0.44, 0.34, 0.22]),
            "OnlineSecurity":    np.random.choice(["Yes", "No"], count, p=[0.3, 0.7] if is_churn else [0.6, 0.4]),
            "TechSupport":       np.random.choice(["Yes", "No"], count, p=[0.25, 0.75] if is_churn else [0.55, 0.45]),
            "PaperlessBilling":  np.random.choice([1, 0], count, p=[0.75, 0.25] if is_churn else [0.5, 0.5]),
            "SeniorCitizen":     np.random.choice([1, 0], count, p=[0.25, 0.75]),
            "Partner":           np.random.choice([1, 0], count, p=[0.35, 0.65] if is_churn else [0.55, 0.45]),
            "Dependents":        np.random.choice([1, 0], count, p=[0.17, 0.83] if is_churn else [0.40, 0.60]),
            "PhoneService":      np.random.choice([1, 0], count, p=[0.9, 0.1]),
            "MultipleLines":     np.random.choice([1, 0], count),
            "StreamingTV":       np.random.choice([1, 0], count),
            "StreamingMovies":   np.random.choice([1, 0], count),
            "DeviceProtection":  np.random.choice([1, 0], count),
            "OnlineBackup":      np.random.choice([1, 0], count),
            "Churn":             int(is_churn),
        })

    df = pd.concat([make(n_churn, True), make(n_normal, False)], ignore_index=True)
    return df.sample(frac=1, random_state=42).reset_index(drop=True)


def _preprocess(df: pd.DataFrame):
    df = df.copy()
    cat_cols = df.select_dtypes(include="object").columns.tolist()
    if "Churn" in cat_cols:
        cat_cols.remove("Churn")
    if cat_cols:
        df = pd.get_dummies(df, columns=cat_cols, drop_first=True)
    return df


MODEL_PATH = "model_artifacts/xgboost_churn.pkl"
META_PATH  = "model_artifacts/model_meta.pkl"


class ChurnModel:
    def __init__(self):
        self.model         = None
        self.feature_names = None
        self.explainer     = None
        self.train_data    = None
        self.meta          = {}

    def load_or_train(self):
        os.makedirs("model_artifacts", exist_ok=True)
        if os.path.exists(MODEL_PATH):
            print("📦 Loading saved model...")
            with open(MODEL_PATH, "rb") as f:
                saved = pickle.load(f)
            self.model         = saved["model"]
            self.feature_names = saved["feature_names"]
            self.train_data    = saved["train_data"]
            self.meta          = saved["meta"]
        else:
            self._train()
        self._build_explainer()

    def _train(self):
        print("🔧 Training XGBoost model...")
        df = _generate_data(5000)
        df_proc = _preprocess(df)

        y = df_proc["Churn"]
        X = df_proc.drop(columns=["Churn"]).apply(pd.to_numeric, errors="coerce").fillna(0)
        self.feature_names = X.columns.tolist()

        X_train, X_test, y_train, y_test = train_test_split(
            X.values, y.values, test_size=0.2, random_state=42, stratify=y.values
        )
        self.train_data = X_train

        self.model = XGBClassifier(
            n_estimators=200, max_depth=5, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            use_label_encoder=False, eval_metric="logloss",
            random_state=42
        )
        self.model.fit(X_train, y_train)
        auc = roc_auc_score(y_test, self.model.predict_proba(X_test)[:, 1])
        print(f"✅ Model trained — ROC-AUC: {auc:.4f}")

        self.meta = {
            "roc_auc":        round(auc, 4),
            "n_features":     len(self.feature_names),
            "training_size":  len(X_train),
            "trained_at":     datetime.now().isoformat(),
            "model_type":     "XGBoost",
            "version":        "1.0.0",
        }
        with open(MODEL_PATH, "wb") as f:
            pickle.dump({
                "model":         self.model,
                "feature_names": self.feature_names,
                "train_data":    self.train_data,
                "meta":          self.meta,
            }, f)

    def _build_explainer(self):
        bg = self.train_data[:100].astype(np.float64)
        self.explainer = shap.TreeExplainer(self.model, data=bg)

    def _prepare_input(self, customer: dict) -> np.ndarray:
        """Convert raw customer dict to model-ready feature vector."""
        df = pd.DataFrame([customer])
        cat_cols = df.select_dtypes(include="object").columns.tolist()
        if cat_cols:
            df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

        # Align to training features
        for col in self.feature_names:
            if col not in df.columns:
                df[col] = 0
        df = df[self.feature_names]
        return df.apply(pd.to_numeric, errors="coerce").fillna(0).values.astype(np.float64)

    def _risk_level(self, prob: float) -> str:
        if prob >= 0.65: return "HIGH"
        if prob >= 0.35: return "MEDIUM"
        return "LOW"

    def _recommendation(self, prob: float, risk: str) -> str:
        if risk == "HIGH":
            return "🚨 Immediate retention action required — offer discount or contract upgrade"
        if risk == "MEDIUM":
            return "⚠️ Monitor closely — consider proactive outreach within 30 days"
        return "✅ Low churn risk — maintain current engagement strategy"

    def _top_factors(self, X_vec: np.ndarray) -> List[str]:
        try:
            sv = self.explainer.shap_values(X_vec)[0]
            top_idx = np.argsort(np.abs(sv))[::-1][:3]
            factors = []
            for i in top_idx:
                direction = "↑ increases" if sv[i] > 0 else "↓ decreases"
                factors.append(f"{self.feature_names[i]} ({direction} churn risk)")
            return factors
        except Exception:
            return ["Feature importance unavailable"]

    def predict_single(self, customer: dict) -> dict:
        X = self._prepare_input(customer)
        prob  = float(self.model.predict_proba(X)[0][1])
        pred  = prob >= 0.5
        risk  = self._risk_level(prob)
        conf  = "High" if prob > 0.75 or prob < 0.25 else "Medium" if prob > 0.6 or prob < 0.4 else "Low"
        factors = self._top_factors(X)

        return {
            "prediction_id":     str(uuid.uuid4())[:8],
            "churn_probability": round(prob, 4),
            "churn_prediction":  pred,
            "risk_level":        risk,
            "top_risk_factors":  factors,
            "confidence":        conf,
            "recommendation":    self._recommendation(prob, risk),
            "timestamp":         datetime.now().isoformat(),
        }

    def predict_batch(self, customers: List[dict]) -> dict:
        import time
        start = time.time()
        predictions = []
        for i, c in enumerate(customers):
            r = self.predict_single(c)
            predictions.append({
                "customer_index":    i,
                "prediction_id":     r["prediction_id"],
                "churn_probability": r["churn_probability"],
                "churn_prediction":  r["churn_prediction"],
                "risk_level":        r["risk_level"],
                "recommendation":    r["recommendation"],
            })

        churners   = sum(1 for p in predictions if p["churn_prediction"])
        high_risk  = sum(1 for p in predictions if p["risk_level"] == "HIGH")
        elapsed_ms = round((time.time() - start) * 1000, 1)

        return {
            "total_customers":    len(customers),
            "predicted_churners": churners,
            "churn_rate":         round(churners / len(customers), 4),
            "high_risk_count":    high_risk,
            "predictions":        predictions,
            "processing_time_ms": elapsed_ms,
        }

    def get_info(self) -> dict:
        return {
            "model_type":     self.meta.get("model_type", "XGBoost"),
            "version":        self.meta.get("version", "1.0.0"),
            "roc_auc":        self.meta.get("roc_auc"),
            "n_features":     self.meta.get("n_features"),
            "training_size":  self.meta.get("training_size"),
            "trained_at":     self.meta.get("trained_at"),
            "features":       self.feature_names,
            "author":         "Bara Luch",
            "github":         "https://github.com/BARA-LUCH/churn-prediction-api",
        }
