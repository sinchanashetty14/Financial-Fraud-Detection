"""
app.py  —  Flask REST API
--------------------------
Endpoints:
    POST /predict          — predict a single transaction
    POST /predict/batch    — predict a batch of transactions
    GET  /fraud/records    — retrieve stored fraud records
    GET  /fraud/records/<id> — single record
    PATCH /fraud/records/<id>/review  — mark reviewed
    GET  /fraud/stats      — summary stats
    GET  /health           — health-check
"""

import os
import sys
import json
import logging
from functools import lru_cache
EXPECTED_ORDER = [
    'V1','V2','V3','V4','V5','V6','V7','V8','V9','V10',
    'V11','V12','V13','V14','V15','V16','V17','V18',
    'V19','V20','V21','V22','V23','V24','V25','V26',
    'V27','V28','scaled_Amount','scaled_Time'
]
import numpy as np
import pandas as pd
import joblib
from flask import Flask, request, jsonify, abort

# ── Path setup ────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from database.database import (
    init_db, store_fraud_transaction,
    get_all_fraud_transactions, get_transaction_by_id,
    mark_reviewed, get_fraud_stats,
)
from explainability.explainability import build_explainer, explain_single_transaction

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ── Flask app ─────────────────────────────────────────────────────────────────
app = Flask(__name__)

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_PATH     = os.path.join(BASE_DIR, "models", "xgboost_model.pkl")
SCALER_PATH    = os.path.join(BASE_DIR, "models", "scaler.pkl")
THRESHOLD      = float(os.environ.get("FRAUD_THRESHOLD", "0.5"))
MODEL_NAME     = "XGBoost"

# PCA-transformed features from the Kaggle credit card dataset
FEATURE_COLS = [
    'V1','V2','V3','V4','V5','V6','V7','V8','V9','V10',
    'V11','V12','V13','V14','V15','V16','V17','V18',
    'V19','V20','V21','V22','V23','V24','V25','V26',
    'V27','V28','scaled_Amount','scaled_Time'
]


# ──────────────────────────────────────────────
# LAZY-LOADED GLOBALS
# ──────────────────────────────────────────────

@lru_cache(maxsize=1)
def _load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. "
            "Run train_pipeline.py first to train and save the model."
        )
    return joblib.load(MODEL_PATH)


@lru_cache(maxsize=1)
def _load_scaler():
    if os.path.exists(SCALER_PATH):
        return joblib.load(SCALER_PATH)
    return None


@lru_cache(maxsize=1)
def _load_explainer():
    model = _load_model()
    return build_explainer(model)


# ──────────────────────────────────────────────
# HELPERS
# ──────────────────────────────────────────────

def _parse_transaction(data: dict) -> pd.DataFrame:
    """
    Convert a raw request dict into a properly ordered DataFrame row.
    Missing PCA features default to 0.0 (safe for the Kaggle dataset where
    they are mean-centred; real deployments should require all features).
    """
    row = {col: float(data.get(col, 0.0)) for col in FEATURE_COLS}
    return pd.DataFrame([row], columns=FEATURE_COLS)


def _predict_one(model, X: pd.DataFrame) -> tuple[int, float]:
    """Returns (label, probability)."""
    prob = float(model.predict_proba(X)[0][1])
    label = int(prob >= THRESHOLD)
    return label, prob


def _build_response(
    label: int,
    prob: float,
    explanation: dict,
    transaction_data: dict,
    record_id: int = None,
) -> dict:
    return {
        "prediction":        "FRAUD" if label == 1 else "LEGITIMATE",
        "fraud_probability": round(prob, 6),
        "threshold":         THRESHOLD,
        "model":             MODEL_NAME,
        "explanation":       explanation,
        "stored_record_id":  record_id,
    }


# ──────────────────────────────────────────────
# ROUTES
# ──────────────────────────────────────────────

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model": MODEL_NAME, "threshold": THRESHOLD})


# ── Single prediction ─────────────────────────────────────────────────────────
@app.route("/predict", methods=["POST"])
def predict():
    """
    Request body (JSON):
    {
        "scaled_Time": 0.1,
        "V1": -1.3598..., ..., "V28": -0.0210...,
        "scaled_Amount": 0.244964
    }
    All features are optional; missing ones default to 0.0.
    """
    data = request.get_json(force=True, silent=True)
    if not data:
        abort(400, description="Request body must be valid JSON.")

    try:
        model     = _load_model()
        explainer = _load_explainer()
        X         = _parse_transaction(data)

        label, prob = _predict_one(model, X)

        # Generate SHAP explanation
        explanation = explain_single_transaction(explainer, X, FEATURE_COLS, top_n=10)

        # Store if fraud
        record_id = None
        if label == 1:
            record = store_fraud_transaction(
                transaction_amount=float(data.get("scaled_Amount", data.get("Amount", 0.0))),
                fraud_probability=prob,
                shap_explanation=explanation.get("all_shap_values"),
                top_shap_features=explanation.get("top_features"),
                transaction_time=float(data.get("scaled_Time", data.get("Time", 0.0))),
                transaction_id=data.get("transaction_id"),
                model_used=MODEL_NAME,
                prediction_threshold=THRESHOLD,
                source="API",
            )
            record_id = record.id

        return jsonify(_build_response(label, prob, explanation, data, record_id))

    except FileNotFoundError as e:
        abort(503, description=str(e))
    except Exception as e:
        logger.exception("Prediction error")
        abort(500, description=str(e))


# ── Batch prediction ──────────────────────────────────────────────────────────
@app.route("/predict/batch", methods=["POST"])
def predict_batch():
    """
    Request body (JSON):
    {
        "transactions": [ {...}, {...}, ... ]
    }
    Returns array of prediction objects.
    """
    data = request.get_json(force=True, silent=True)
    if not data or "transactions" not in data:
        abort(400, description="'transactions' key required.")

    transactions = data["transactions"]
    if not isinstance(transactions, list) or len(transactions) == 0:
        abort(400, description="'transactions' must be a non-empty list.")
    if len(transactions) > 1000:
        abort(400, description="Batch limit is 1000 transactions per request.")

    try:
        model     = _load_model()
        explainer = _load_explainer()

        results = []
        for txn in transactions:
            X           = _parse_transaction(txn)
            label, prob = _predict_one(model, X)
            explanation = explain_single_transaction(explainer, X, FEATURE_COLS, top_n=5)

            record_id = None
            if label == 1:
                record = store_fraud_transaction(
                    transaction_amount=float(txn.get("scaled_Amount", 0.0)),
                    fraud_probability=prob,
                    shap_explanation=explanation.get("all_shap_values"),
                    top_shap_features=explanation.get("top_features"),
                    transaction_id=txn.get("transaction_id"),
                    model_used=MODEL_NAME,
                    prediction_threshold=THRESHOLD,
                    source="batch_API",
                )
                record_id = record.id

            results.append(_build_response(label, prob, explanation, txn, record_id))

        return jsonify({"results": results, "count": len(results)})

    except FileNotFoundError as e:
        abort(503, description=str(e))
    except Exception as e:
        logger.exception("Batch prediction error")
        abort(500, description=str(e))


# ── Fraud records ─────────────────────────────────────────────────────────────
@app.route("/fraud/records", methods=["GET"])
def list_fraud_records():
    limit  = min(int(request.args.get("limit",  50)), 500)
    offset = int(request.args.get("offset", 0))
    records = get_all_fraud_transactions(limit=limit, offset=offset)
    return jsonify({"records": records, "count": len(records), "offset": offset})


@app.route("/fraud/records/<int:record_id>", methods=["GET"])
def get_fraud_record(record_id: int):
    record = get_transaction_by_id(record_id)
    if record is None:
        abort(404, description=f"Record {record_id} not found.")
    return jsonify(record)


@app.route("/fraud/records/<int:record_id>/review", methods=["PATCH"])
def review_fraud_record(record_id: int):
    body = request.get_json(silent=True) or {}
    note = body.get("note", "")
    success = mark_reviewed(record_id, note)
    if not success:
        abort(404, description=f"Record {record_id} not found.")
    return jsonify({"success": True, "record_id": record_id, "note": note})


@app.route("/fraud/stats", methods=["GET"])
def fraud_stats():
    stats = get_fraud_stats()
    return jsonify(stats)


# ── Error handlers ────────────────────────────────────────────────────────────
@app.errorhandler(400)
@app.errorhandler(404)
@app.errorhandler(500)
@app.errorhandler(503)
def handle_error(e):
    return jsonify({"error": str(e.description), "code": e.code}), e.code


# ──────────────────────────────────────────────
# STARTUP
# ──────────────────────────────────────────────

def create_app():
    init_db()
    return app


if __name__ == "__main__":
    create_app()
    app.run(host="0.0.0.0", port=5001, debug=False)
