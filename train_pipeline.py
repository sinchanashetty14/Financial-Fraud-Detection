"""
train_pipeline.py
-----------------
End-to-end training pipeline.

Usage:
    python train_pipeline.py                          # uses data/creditcard.csv
    python train_pipeline.py --data path/to/data.csv
    python train_pipeline.py --strategy undersample
    python train_pipeline.py --model rf               # train Random Forest only
    python train_pipeline.py --threshold 0.3          # custom decision threshold
"""

import argparse
import json
import logging
import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from utils.data_preprocessing import run_preprocessing_pipeline
from models.model_training import (
    build_xgboost, build_random_forest,
    train_model, evaluate_model,
    plot_confusion_matrix, plot_roc_curve,
    plot_precision_recall_curve, plot_feature_importance,
    save_model, save_metrics, compare_models,
)
from explainability.explainability import (
    build_explainer, compute_shap_values,
    plot_shap_summary, plot_shap_bar,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser(description="Fraud Detection Training Pipeline")
    p.add_argument("--data",      default="data/creditcard.csv", help="Path to CSV dataset")
    p.add_argument("--strategy",  default="smote",
                   choices=["smote", "undersample", "combined"],
                   help="Imbalance handling strategy")
    p.add_argument("--model",     default="both",
                   choices=["xgb", "rf", "both"],
                   help="Which model(s) to train")
    p.add_argument("--threshold", type=float, default=0.5,
                   help="Decision threshold for fraud classification")
    p.add_argument("--test-size", type=float, default=0.20,
                   help="Fraction of data for testing (default 0.20)")
    p.add_argument("--shap-samples", type=int, default=500,
                   help="Number of test samples for SHAP analysis")
    return p.parse_args()


def main():
    args = parse_args()

    logger.info("=" * 60)
    logger.info("  FRAUD DETECTION — TRAINING PIPELINE")
    logger.info("=" * 60)
    logger.info(f"  Dataset   : {args.data}")
    logger.info(f"  Strategy  : {args.strategy}")
    logger.info(f"  Model(s)  : {args.model}")
    logger.info(f"  Threshold : {args.threshold}")
    logger.info("=" * 60)

    # ── Step 1: Preprocessing ──────────────────────────────────────────────────
    logger.info("\n[1/4] Preprocessing …")
    X_train, X_test, y_train, y_test, summary = run_preprocessing_pipeline(
        filepath=args.data,
        imbalance_strategy=args.strategy,
        test_size=args.test_size,
    )
    feature_names = list(X_train.columns)

    # ── Step 2: Training ───────────────────────────────────────────────────────
    logger.info("\n[2/4] Training …")
    metrics_list = []

    if args.model in ("xgb", "both"):
        xgb_model = build_xgboost()
        xgb_model = train_model(xgb_model, X_train, y_train, "XGBoost")
        xgb_metrics = evaluate_model(xgb_model, X_test, y_test, "XGBoost", threshold=args.threshold)
        metrics_list.append(xgb_metrics)
        save_model(xgb_model, "xgboost_model.pkl")

    if args.model in ("rf", "both"):
        rf_model = build_random_forest()
        rf_model = train_model(rf_model, X_train, y_train, "Random Forest")
        rf_metrics = evaluate_model(rf_model, X_test, y_test, "Random Forest", threshold=args.threshold)
        metrics_list.append(rf_metrics)
        save_model(rf_model, "random_forest_model.pkl")

    # ── Step 3: Plots ──────────────────────────────────────────────────────────
    logger.info("\n[3/4] Generating evaluation plots …")

    if args.model in ("xgb", "both"):
        plot_confusion_matrix(xgb_model, X_test, y_test, "XGBoost", args.threshold)
        plot_roc_curve(xgb_model, X_test, y_test, "XGBoost")
        plot_precision_recall_curve(xgb_model, X_test, y_test, "XGBoost")
        plot_feature_importance(xgb_model, feature_names, "XGBoost")

    if args.model in ("rf", "both"):
        plot_confusion_matrix(rf_model, X_test, y_test, "Random Forest", args.threshold)
        plot_roc_curve(rf_model, X_test, y_test, "Random Forest")
        plot_precision_recall_curve(rf_model, X_test, y_test, "Random Forest")
        plot_feature_importance(rf_model, feature_names, "Random Forest")

    # ── Step 4: SHAP ──────────────────────────────────────────────────────────
    if args.model in ("xgb", "both"):
        logger.info(f"\n[4/4] SHAP analysis on {args.shap_samples} test samples …")
        primary_model = xgb_model
    else:
        logger.info(f"\n[4/4] SHAP analysis on {args.shap_samples} test samples …")
        primary_model = rf_model

    X_shap = X_test.sample(min(args.shap_samples, len(X_test)), random_state=42)
    explainer = build_explainer(primary_model)
    shap_vals, _ = compute_shap_values(explainer, X_shap)
    plot_shap_summary(shap_vals, X_shap, model_name=args.model.upper())
    plot_shap_bar(shap_vals, X_shap, model_name=args.model.upper())

    # ── Save metrics & comparison ──────────────────────────────────────────────
    save_metrics(metrics_list, "all_metrics.json")
    if len(metrics_list) > 1:
        compare_models(metrics_list)

    logger.info("\n" + "=" * 60)
    logger.info("  PIPELINE COMPLETE")
    logger.info("=" * 60)
    logger.info("  Next step: python api/app.py")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
