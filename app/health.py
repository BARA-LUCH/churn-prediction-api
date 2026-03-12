"""
app/health.py — Health check
"""
from datetime import datetime
import sqlite3
import os

DB_PATH = "data/predictions.db"

def get_health_status(model) -> dict:
    db_ok = os.path.exists(DB_PATH)
    model_ok = model.model is not None

    try:
        conn = sqlite3.connect(DB_PATH)
        conn.execute("SELECT COUNT(*) FROM predictions")
        conn.close()
        db_ok = True
    except Exception:
        db_ok = False

    return {
        "status":       "healthy" if model_ok and db_ok else "degraded",
        "timestamp":    datetime.now().isoformat(),
        "model":        "loaded" if model_ok else "not loaded",
        "database":     "connected" if db_ok else "error",
        "model_auc":    model.meta.get("roc_auc"),
        "version":      model.meta.get("version", "1.0.0"),
        "author":       "Bara Luch",
    }
