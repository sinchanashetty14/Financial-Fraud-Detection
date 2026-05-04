"""
explainability.py
-----------------
Generates SHAP (SHapley Additive exPlanations) values for XGBoost predictions.

SHAP concept:
    Total Prediction = Base Value + Sum(Feature Contributions)

Each feature gets a contribution (positive → pushes toward fraud,
                                  negative → pushes toward legit).
"""

import os
import logging
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

PLOTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "shap_plots")


def _ensure_dirs():
    os.makedirs(PLOTS_DIR, exist_ok=True)


# ──────────────────────────────────────────────
# 1. EXPLAINER SETUP
# ──────────────────────────────────────────────

def build_explainer(model, X_background: pd.DataFrame = None):
    """
    Build a SHAP TreeExplainer for tree-based models (XGBoost, RF).
    X_background: optional background dataset for KernelExplainer fallback.
    """
    try:
        explainer = shap.TreeExplainer(model)
        logger.info("TreeExplainer initialised (fast, exact SHAP for tree models).")
    except Exception as e:
        logger.warning(f"TreeExplainer failed ({e}). Falling back to KernelExplainer (slower).")
        if X_background is None:
            raise ValueError("X_background required for KernelExplainer.")
        explainer = shap.KernelExplainer(model.predict_proba, shap.sample(X_background, 100))
    return explainer


def compute_shap_values(explainer, X: pd.DataFrame):
    """
    Compute SHAP values for the given feature matrix X.
    Returns shap_values array of shape (n_samples, n_features).
    For binary classifiers, returns values for the positive (fraud) class.
    """
    logger.info(f"Computing SHAP values for {len(X):,} samples …")
    shap_values = explainer(X)

    # TreeExplainer returns Explanation object; extract .values
    if hasattr(shap_values, "values"):
        vals = shap_values.values
        # XGBoost binary: shape (n, features) or (n, features, 2)
        if vals.ndim == 3:
            vals = vals[:, :, 1]   # positive class
        return vals, shap_values   # raw array + Explanation object
    return shap_values, shap_values


# ──────────────────────────────────────────────
# 2. SINGLE-TRANSACTION EXPLANATION
# ──────────────────────────────────────────────

def explain_single_transaction(
    explainer,
    transaction: pd.DataFrame,
    feature_names: list,
    top_n: int = 10,
) -> dict:
    """
    Explain one transaction.

    Returns:
        {
            "base_value": float,
            "prediction_score": float,
            "top_features": [{"feature": str, "shap_value": float, "direction": str}],
            "all_shap_values": dict
        }
    """
    shap_exp = explainer(transaction)

    if hasattr(shap_exp, "values"):
        vals = shap_exp.values[0]
        if vals.ndim == 2:         # (features, classes)
            vals = vals[:, 1]
        base = shap_exp.base_values[0]
        if np.ndim(base) > 0:
            base = float(base[1])
        else:
            base = float(base)
    else:
        vals = shap_exp[0]
        base = float(explainer.expected_value)

    pred_score = float(base + vals.sum())

    # Build ranked feature list
    indices = np.argsort(np.abs(vals))[::-1][:top_n]
    top_features = [
        {
            "feature": feature_names[i],
            "shap_value": round(float(vals[i]), 6),
            "direction": "increases fraud probability" if vals[i] > 0 else "decreases fraud probability",
        }
        for i in indices
    ]

    return {
        "base_value": round(base, 6),
        "prediction_score": round(pred_score, 6),
        "top_features": top_features,
        "all_shap_values": {feature_names[i]: round(float(vals[i]), 6) for i in range(len(vals))},
    }


# ──────────────────────────────────────────────
# 3. GLOBAL PLOTS (for batch analysis / notebooks)
# ──────────────────────────────────────────────

def plot_shap_summary(shap_values_array, X: pd.DataFrame, model_name: str = "XGBoost", max_display: int = 20):
    """
    Beeswarm summary plot — shows feature importance + direction of effect.
    """
    _ensure_dirs()
    fig, ax = plt.subplots(figsize=(10, 7))
    shap.summary_plot(shap_values_array, X, max_display=max_display, show=False)
    plt.title(f"SHAP Summary Plot — {model_name}", fontsize=14)
    path = os.path.join(PLOTS_DIR, f"shap_summary_{model_name.lower().replace(' ', '_')}.png")
    plt.savefig(path, bbox_inches="tight", dpi=150)
    plt.close()
    logger.info(f"SHAP summary plot saved → {path}")
    return path


def plot_shap_bar(shap_values_array, X: pd.DataFrame, model_name: str = "XGBoost", max_display: int = 20):
    """
    Bar chart of mean absolute SHAP values (global feature importance).
    """
    _ensure_dirs()
    mean_abs = np.abs(shap_values_array).mean(axis=0)
    sorted_idx = np.argsort(mean_abs)[::-1][:max_display]
    features_sorted = [X.columns[i] for i in sorted_idx]
    values_sorted = mean_abs[sorted_idx]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(features_sorted[::-1], values_sorted[::-1], color="#1f77b4")
    ax.set_xlabel("Mean |SHAP value|")
    ax.set_title(f"Global Feature Importance (SHAP) — {model_name}")
    path = os.path.join(PLOTS_DIR, f"shap_bar_{model_name.lower().replace(' ', '_')}.png")
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    logger.info(f"SHAP bar plot saved → {path}")
    return path


def plot_shap_waterfall(explainer, transaction: pd.DataFrame, model_name: str = "XGBoost"):
    """
    Waterfall plot for a single transaction — shows how each feature
    contributes to move the prediction from base value to final score.
    """
    _ensure_dirs()
    shap_exp = explainer(transaction)

    # Handle shape for binary XGBoost
    if hasattr(shap_exp, "values") and shap_exp.values.ndim == 3:
        import copy
        exp = copy.copy(shap_exp[0, :, 1])
    else:
        exp = shap_exp[0]

    fig, ax = plt.subplots(figsize=(10, 6))
    shap.plots.waterfall(exp, show=False)
    plt.title(f"SHAP Waterfall — {model_name}", fontsize=13)
    path = os.path.join(PLOTS_DIR, f"shap_waterfall_{model_name.lower().replace(' ', '_')}.png")
    plt.savefig(path, bbox_inches="tight", dpi=150)
    plt.close()
    logger.info(f"SHAP waterfall plot saved → {path}")
    return path


def plot_shap_force(explainer, transaction: pd.DataFrame, model_name: str = "XGBoost"):
    """
    Force plot for a single transaction.
    Saved as HTML for rich interactivity.
    """
    _ensure_dirs()
    shap_exp = explainer(transaction)

    if hasattr(shap_exp, "values") and shap_exp.values.ndim == 3:
        vals = shap_exp.values[0, :, 1]
        base = float(shap_exp.base_values[0, 1])
    else:
        vals = shap_exp.values[0]
        base = float(shap_exp.base_values[0])

    feature_names = list(transaction.columns)
    html = shap.force_plot(
        base,
        vals,
        transaction.iloc[0],
        feature_names=feature_names,
        matplotlib=False,
        show=False,
    )
    path = os.path.join(PLOTS_DIR, f"shap_force_{model_name.lower().replace(' ', '_')}.html")
    shap.save_html(path, html)
    logger.info(f"SHAP force plot saved → {path}")
    return path


# ──────────────────────────────────────────────
# Quick self-test
# ──────────────────────────────────────────────
if __name__ == "__main__":
    import sys, joblib
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from utils.data_preprocessing import run_preprocessing_pipeline

    filepath = sys.argv[1] if len(sys.argv) > 1 else "data/creditcard.csv"
    X_tr, X_te, y_tr, y_te, _ = run_preprocessing_pipeline(filepath, imbalance_strategy="smote")

    model = joblib.load("models/xgboost_model.pkl")
    explainer = build_explainer(model)

    # Batch SHAP on test subset
    X_sample = X_te.sample(500, random_state=42)
    shap_vals, shap_exp = compute_shap_values(explainer, X_sample)
    plot_shap_summary(shap_vals, X_sample)
    plot_shap_bar(shap_vals, X_sample)

    # Single transaction
    single = X_te.iloc[[0]]
    explanation = explain_single_transaction(explainer, single, list(X_te.columns))
    print("\n=== Single Transaction Explanation ===")
    print(f"Base value      : {explanation['base_value']}")
    print(f"Prediction score: {explanation['prediction_score']}")
    print("\nTop features:")
    for f in explanation["top_features"]:
        print(f"  {f['feature']:<20} SHAP={f['shap_value']:+.4f}  ({f['direction']})")

    plot_shap_waterfall(explainer, single)
    plot_shap_force(explainer, single)
