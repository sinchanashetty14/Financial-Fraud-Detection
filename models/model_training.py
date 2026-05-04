"""
model_training.py
-----------------
Trains XGBoost (primary) and Random Forest (baseline) classifiers.
Evaluates with accuracy, precision, recall, F1, ROC-AUC.
Persists trained models to disk.
"""

import os
import json
import logging
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve, precision_recall_curve,
    classification_report,
)
import xgboost as xgb
import joblib

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
PLOTS_DIR  = os.path.join(os.path.dirname(__file__), "..", "results", "plots")


def _ensure_dirs():
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)


# ──────────────────────────────────────────────
# 1. MODEL DEFINITIONS
# ──────────────────────────────────────────────

def build_xgboost(scale_pos_weight: float = 1.0, random_state: int = 42) -> xgb.XGBClassifier:
    """
    XGBoost classifier tuned for imbalanced fraud detection.
    scale_pos_weight = count(negatives) / count(positives) when NOT using SMOTE.
    """
    return xgb.XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr",          # area under precision-recall — better for imbalance
        use_label_encoder=False,
        random_state=random_state,
        n_jobs=-1,
        tree_method="hist",           # fast histogram-based method
    )


def build_random_forest(random_state: int = 42) -> RandomForestClassifier:
    """Random Forest baseline."""
    return RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        class_weight="balanced",
        n_jobs=-1,
        random_state=random_state,
    )


# ──────────────────────────────────────────────
# 2. TRAINING
# ──────────────────────────────────────────────

def train_model(model, X_train, y_train, model_name: str = "model"):
    """Fit a sklearn-compatible model and log training info."""
    logger.info(f"Training {model_name} on {len(X_train):,} samples …")
    model.fit(X_train, y_train)
    logger.info(f"{model_name} training complete.")
    return model


# ──────────────────────────────────────────────
# 3. EVALUATION
# ──────────────────────────────────────────────

def evaluate_model(model, X_test, y_test, model_name: str = "model", threshold: float = 0.5) -> dict:
    """
    Compute and log classification metrics.
    Returns dict of metrics.
    """
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)

    metrics = {
        "model": model_name,
        "threshold": threshold,
        "accuracy":  round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall":    round(recall_score(y_test, y_pred, zero_division=0), 4),
        "f1_score":  round(f1_score(y_test, y_pred, zero_division=0), 4),
        "roc_auc":   round(roc_auc_score(y_test, y_prob), 4),
    }

    logger.info(f"\n{'='*50}")
    logger.info(f"  {model_name} Evaluation Results")
    logger.info(f"{'='*50}")
    for k, v in metrics.items():
        logger.info(f"  {k:<15}: {v}")
    logger.info(f"\n{classification_report(y_test, y_pred, target_names=['Legit','Fraud'])}")

    return metrics


# ──────────────────────────────────────────────
# 4. PLOTS
# ──────────────────────────────────────────────

def plot_confusion_matrix(model, X_test, y_test, model_name: str = "model", threshold: float = 0.5):
    _ensure_dirs()
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Legit", "Fraud"],
        yticklabels=["Legit", "Fraud"],
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix — {model_name}")
    path = os.path.join(PLOTS_DIR, f"confusion_matrix_{model_name.lower().replace(' ', '_')}.png")
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    logger.info(f"Confusion matrix saved → {path}")
    return path


def plot_roc_curve(model, X_test, y_test, model_name: str = "model"):
    _ensure_dirs()
    y_prob = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc = roc_auc_score(y_test, y_prob)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(fpr, tpr, lw=2, color="#1f77b4", label=f"AUC = {auc:.4f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curve — {model_name}")
    ax.legend(loc="lower right")
    path = os.path.join(PLOTS_DIR, f"roc_curve_{model_name.lower().replace(' ', '_')}.png")
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    logger.info(f"ROC curve saved → {path}")
    return path


def plot_precision_recall_curve(model, X_test, y_test, model_name: str = "model"):
    _ensure_dirs()
    y_prob = model.predict_proba(X_test)[:, 1]
    precision, recall, _ = precision_recall_curve(y_test, y_prob)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(recall, precision, lw=2, color="#2ca02c")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"Precision-Recall Curve — {model_name}")
    path = os.path.join(PLOTS_DIR, f"pr_curve_{model_name.lower().replace(' ', '_')}.png")
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    logger.info(f"Precision-Recall curve saved → {path}")
    return path


def plot_feature_importance(model, feature_names: list, model_name: str = "XGBoost", top_n: int = 20):
    _ensure_dirs()
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    else:
        logger.warning("Model does not have feature_importances_")
        return

    indices = np.argsort(importances)[::-1][:top_n]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(
        [feature_names[i] for i in indices][::-1],
        importances[indices][::-1],
        color="#1f77b4",
    )
    ax.set_xlabel("Importance Score")
    ax.set_title(f"Top {top_n} Feature Importances — {model_name}")
    path = os.path.join(PLOTS_DIR, f"feature_importance_{model_name.lower().replace(' ', '_')}.png")
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    logger.info(f"Feature importance plot saved → {path}")
    return path


# ──────────────────────────────────────────────
# 5. SAVE / LOAD
# ──────────────────────────────────────────────

def save_model(model, filename: str):
    _ensure_dirs()
    path = os.path.join(MODELS_DIR, filename)
    joblib.dump(model, path)
    logger.info(f"Model saved → {path}")
    return path


def load_model(filename: str):
    path = os.path.join(MODELS_DIR, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model file not found: {path}")
    model = joblib.load(path)
    logger.info(f"Model loaded ← {path}")
    return model


def save_metrics(metrics: dict, filename: str = "metrics.json"):
    _ensure_dirs()
    results_dir = os.path.join(os.path.dirname(__file__), "..", "results")
    os.makedirs(results_dir, exist_ok=True)
    path = os.path.join(results_dir, filename)
    with open(path, "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"Metrics saved → {path}")
    return path


# ──────────────────────────────────────────────
# 6. COMPARISON HELPER
# ──────────────────────────────────────────────

def compare_models(metrics_list: list[dict]) -> pd.DataFrame:
    """Given a list of metric dicts, return a comparison DataFrame."""
    df = pd.DataFrame(metrics_list).set_index("model")
    print("\n" + "="*60)
    print("  MODEL COMPARISON")
    print("="*60)
    print(df.to_string())
    return df


# ──────────────────────────────────────────────
# Quick self-test (requires preprocessed data)
# ──────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from utils.data_preprocessing import run_preprocessing_pipeline

    filepath = sys.argv[1] if len(sys.argv) > 1 else "data/creditcard.csv"
    X_tr, X_te, y_tr, y_te, _ = run_preprocessing_pipeline(filepath)

    # XGBoost
    xgb_model = build_xgboost()
    xgb_model = train_model(xgb_model, X_tr, y_tr, "XGBoost")
    xgb_metrics = evaluate_model(xgb_model, X_te, y_te, "XGBoost")
    plot_confusion_matrix(xgb_model, X_te, y_te, "XGBoost")
    plot_roc_curve(xgb_model, X_te, y_te, "XGBoost")
    plot_precision_recall_curve(xgb_model, X_te, y_te, "XGBoost")
    plot_feature_importance(xgb_model, list(X_tr.columns), "XGBoost")
    save_model(xgb_model, "xgboost_model.pkl")

    # Random Forest
    rf_model = build_random_forest()
    rf_model = train_model(rf_model, X_tr, y_tr, "Random Forest")
    rf_metrics = evaluate_model(rf_model, X_te, y_te, "Random Forest")
    save_model(rf_model, "random_forest_model.pkl")

    save_metrics([xgb_metrics, rf_metrics], "all_metrics.json")
    compare_models([xgb_metrics, rf_metrics])
