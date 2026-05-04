"""
realtime_predictor.py
---------------------
Standalone real-time predictor — can be used without Flask.
Useful for batch processing scripts, Kafka consumers, or any streaming context.

Usage:
    from utils.realtime_predictor import FraudPredictor
    predictor = FraudPredictor()
    result = predictor.predict(transaction_dict)
"""

import os
import sys
import json
import logging
import time

import numpy as np
import pandas as pd
import joblib

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

FEATURE_COLS = (
    ["scaled_Time"] +
    [f"V{i}" for i in range(1, 29)] +
    ["scaled_Amount"]
)


class FraudPredictor:
    """
    Wraps the trained model + SHAP explainer for real-time predictions.
    Lazy-loads model and explainer on first use.
    Optionally stores fraud detections to the database.
    """

    def __init__(
        self,
        model_path: str = None,
        threshold: float = 0.5,
        store_fraud: bool = True,
        model_name: str = "XGBoost",
    ):
        self.model_path  = model_path or os.path.join(BASE_DIR, "models", "xgboost_model.pkl")
        self.threshold   = threshold
        self.store_fraud = store_fraud
        self.model_name  = model_name

        self._model      = None
        self._explainer  = None

    # ── Lazy loading ──────────────────────────────────────────────────────────

    def _get_model(self):
        if self._model is None:
            logger.info(f"Loading model from {self.model_path} …")
            self._model = joblib.load(self.model_path)
        return self._model

    def _get_explainer(self):
        if self._explainer is None:
            from explainability.explainability import build_explainer
            self._explainer = build_explainer(self._get_model())
        return self._explainer

    # ── Main predict interface ────────────────────────────────────────────────

    def predict(self, transaction: dict, top_n_shap: int = 10) -> dict:
        """
        Predict and explain a single transaction.

        Args:
            transaction: dict with keys matching FEATURE_COLS (missing → 0.0)
            top_n_shap:  number of top SHAP features to return

        Returns:
            {
                "prediction":        "FRAUD" | "LEGITIMATE",
                "fraud_probability": float,
                "threshold":         float,
                "latency_ms":        float,
                "explanation":       {...},
                "stored_record_id":  int | None
            }
        """
        t0 = time.perf_counter()

        model     = self._get_model()
        explainer = self._get_explainer()

        X = pd.DataFrame(
            [{col: float(transaction.get(col, 0.0)) for col in FEATURE_COLS}],
            columns=FEATURE_COLS,
        )

        prob  = float(model.predict_proba(X)[0][1])
        label = int(prob >= self.threshold)

        from explainability.explainability import explain_single_transaction
        explanation = explain_single_transaction(explainer, X, FEATURE_COLS, top_n=top_n_shap)

        latency_ms = round((time.perf_counter() - t0) * 1000, 2)

        # Store fraud to DB
        record_id = None
        if label == 1 and self.store_fraud:
            try:
                from database.database import store_fraud_transaction, init_db
                init_db()
                record = store_fraud_transaction(
                    transaction_amount=float(transaction.get("scaled_Amount",
                                             transaction.get("Amount", 0.0))),
                    fraud_probability=prob,
                    shap_explanation=explanation.get("all_shap_values"),
                    top_shap_features=explanation.get("top_features"),
                    transaction_time=float(transaction.get("scaled_Time",
                                           transaction.get("Time", 0.0))),
                    transaction_id=transaction.get("transaction_id"),
                    model_used=self.model_name,
                    prediction_threshold=self.threshold,
                    source="realtime_predictor",
                )
                record_id = record.id
            except Exception as e:
                logger.warning(f"Could not store transaction in DB: {e}")

        result = {
            "prediction":        "FRAUD" if label == 1 else "LEGITIMATE",
            "fraud_probability": round(prob, 6),
            "threshold":         self.threshold,
            "latency_ms":        latency_ms,
            "explanation":       explanation,
            "stored_record_id":  record_id,
        }

        tag = "🚨 FRAUD" if label == 1 else "✅ LEGIT"
        logger.info(f"{tag}  prob={prob:.4f}  latency={latency_ms}ms")
        return result

    def predict_batch(self, transactions: list[dict]) -> list[dict]:
        """Predict a list of transactions. Returns list of result dicts."""
        return [self.predict(t) for t in transactions]


# ──────────────────────────────────────────────
# CLI demo
# ──────────────────────────────────────────────
if __name__ == "__main__":
    predictor = FraudPredictor(store_fraud=False)   # store_fraud=False avoids DB in demo

    # Synthetic example (real use: feed actual feature values)
    test_transaction = {
        "scaled_Time":   -1.2,
        "V1": -3.04, "V2": -3.16, "V3":  1.09, "V4":  2.29,
        "V5": -0.59, "V6": -0.28, "V7": -0.59, "V8":  0.07,
        "V9": -0.31, "V10": -0.25, "V11": 1.94, "V12": 0.57,
        "V13": -0.21, "V14": -0.71, "V15": 0.31, "V16": 0.44,
        "V17": -0.09, "V18": 0.27, "V19": 0.07, "V20": 0.02,
        "V21": 0.44, "V22": -0.06, "V23": -0.04, "V24": -0.02,
        "V25": 0.01, "V26": 0.30, "V27": 0.02, "V28": 0.01,
        "scaled_Amount": 0.24,
    }

    result = predictor.predict(test_transaction)

    print("\n" + "=" * 55)
    print(f"  PREDICTION : {result['prediction']}")
    print(f"  Probability: {result['fraud_probability']:.6f}")
    print(f"  Latency    : {result['latency_ms']} ms")
    print("=" * 55)
    print("\nTop SHAP features:")
    for f in result["explanation"]["top_features"]:
        bar = "█" * int(abs(f["shap_value"]) * 20)
        sign = "+" if f["shap_value"] > 0 else "-"
        print(f"  {f['feature']:<18} {sign}{abs(f['shap_value']):.4f}  {bar}")
