"""
app/database.py — Prediction logging to SQLite
Every prediction is stored — enables drift monitoring and auditing
"""

import sqlite3
import json
import uuid
from datetime import datetime, timedelta
from typing import dict

DB_PATH = "data/predictions.db"


def init_db():
    import os
    os.makedirs("data", exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id              TEXT PRIMARY KEY,
            timestamp       TEXT NOT NULL,
            input_data      TEXT NOT NULL,
            churn_prob      REAL NOT NULL,
            churn_pred      INTEGER NOT NULL,
            risk_level      TEXT NOT NULL,
            response_time   REAL
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS model_versions (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            version     TEXT,
            roc_auc     REAL,
            deployed_at TEXT
        )
    """)
    conn.commit()
    conn.close()
    print("✅ Database initialized")


def log_prediction(input_data: dict, result: dict, response_time: float = None):
    try:
        conn = sqlite3.connect(DB_PATH)
        conn.execute("""
            INSERT INTO predictions (id, timestamp, input_data, churn_prob, churn_pred, risk_level, response_time)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            result["prediction_id"],
            result["timestamp"],
            json.dumps(input_data),
            result["churn_probability"],
            int(result["churn_prediction"]),
            result["risk_level"],
            response_time,
        ))
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"⚠️ Logging failed: {e}")


def get_prediction_stats() -> dict:
    try:
        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()

        # Total predictions
        cur.execute("SELECT COUNT(*) FROM predictions")
        total = cur.fetchone()[0]

        # Churn rate
        cur.execute("SELECT AVG(churn_pred) FROM predictions")
        churn_rate = cur.fetchone()[0] or 0

        # Avg probability
        cur.execute("SELECT AVG(churn_prob) FROM predictions")
        avg_prob = cur.fetchone()[0] or 0

        # Risk distribution
        cur.execute("SELECT risk_level, COUNT(*) FROM predictions GROUP BY risk_level")
        risk_dist = dict(cur.fetchall())

        # Last 24h
        since = (datetime.now() - timedelta(hours=24)).isoformat()
        cur.execute("SELECT COUNT(*) FROM predictions WHERE timestamp > ?", (since,))
        last_24h = cur.fetchone()[0]

        # Last 10 predictions
        cur.execute("""
            SELECT id, timestamp, churn_prob, risk_level
            FROM predictions ORDER BY timestamp DESC LIMIT 10
        """)
        recent = [
            {"id": r[0], "timestamp": r[1], "churn_prob": round(r[2], 4), "risk": r[3]}
            for r in cur.fetchall()
        ]

        conn.close()
        return {
            "total_predictions": total,
            "last_24h":          last_24h,
            "avg_churn_rate":    round(churn_rate, 4),
            "avg_probability":   round(avg_prob, 4),
            "risk_distribution": risk_dist,
            "recent_predictions": recent,
        }
    except Exception as e:
        return {"error": str(e)}
