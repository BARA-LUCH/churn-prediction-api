"""
monitoring/drift.py — Data Drift Detection
Compares recent prediction inputs vs training distribution
Uses statistical tests (KS test) — no Evidently dependency needed
"""

import numpy as np
import sqlite3
import json
from scipy import stats
from datetime import datetime, timedelta

DB_PATH = "data/predictions.db"

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]

# Training distribution stats (from synthetic data generation)
TRAINING_STATS = {
    "tenure":         {"mean": 28.5, "std": 22.0, "min": 1,   "max": 72},
    "MonthlyCharges": {"mean": 62.3, "std": 20.5, "min": 20,  "max": 120},
    "TotalCharges":   {"mean": 2050, "std": 2100,  "min": 20,  "max": 8640},
}


def generate_drift_report(model) -> dict:
    """
    Compare recent prediction inputs vs training distribution.
    Uses Kolmogorov-Smirnov test for numeric features.
    """
    try:
        conn = sqlite3.connect(DB_PATH)
        cur  = conn.cursor()

        # Get last 100 predictions
        since = (datetime.now() - timedelta(days=7)).isoformat()
        cur.execute("""
            SELECT input_data FROM predictions
            WHERE timestamp > ?
            ORDER BY timestamp DESC LIMIT 200
        """, (since,))
        rows = cur.fetchall()
        conn.close()

        if len(rows) < 10:
            return {
                "status":  "insufficient_data",
                "message": f"Need 10+ predictions for drift detection. Currently {len(rows)}.",
                "tip":     "Call /predict a few times first, then check drift."
            }

        inputs = [json.loads(r[0]) for r in rows]

        drift_results = {}
        alerts = []

        for feat in NUMERIC_FEATURES:
            values = [inp.get(feat, 0) for inp in inputs if feat in inp]
            if not values:
                continue

            values = np.array(values, dtype=float)
            train  = TRAINING_STATS[feat]

            # Generate reference sample from training distribution
            ref_sample = np.random.normal(train["mean"], train["std"], 500).clip(
                train["min"], train["max"]
            )

            ks_stat, p_value = stats.ks_2samp(ref_sample, values)
            drifted = p_value < 0.05

            drift_results[feat] = {
                "mean_train":   round(train["mean"], 2),
                "mean_recent":  round(float(np.mean(values)), 2),
                "std_train":    round(train["std"], 2),
                "std_recent":   round(float(np.std(values)), 2),
                "ks_statistic": round(ks_stat, 4),
                "p_value":      round(p_value, 4),
                "drift_detected": drifted,
                "status":       "⚠️ DRIFT" if drifted else "✅ OK",
            }

            if drifted:
                alerts.append(f"{feat} distribution has shifted (p={p_value:.3f})")

        return {
            "report_generated": datetime.now().isoformat(),
            "predictions_analyzed": len(rows),
            "window": "last 7 days",
            "overall_status": "⚠️ DRIFT DETECTED" if alerts else "✅ NO DRIFT",
            "alerts": alerts,
            "feature_drift": drift_results,
            "recommendation": (
                "Consider retraining the model with recent data."
                if alerts else
                "Model input distribution is stable. No action needed."
            )
        }

    except Exception as e:
        return {"status": "error", "error": str(e)}
