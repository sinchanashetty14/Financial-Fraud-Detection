"""
data_preprocessing.py
---------------------
Handles loading, cleaning, normalization, and train/test splitting
of the Credit Card Fraud Detection dataset.

Dataset: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
Columns: Time, V1-V28 (PCA-transformed), Amount, Class (0=legit, 1=fraud)
"""

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline as ImbPipeline
import joblib
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

SCALER_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "scaler.pkl")


# ──────────────────────────────────────────────
# 1. LOADING
# ──────────────────────────────────────────────

def load_dataset(filepath: str) -> pd.DataFrame:
    """Load CSV dataset and return as DataFrame."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Dataset not found at '{filepath}'.\n"
            "Download from: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud\n"
            "and place 'creditcard.csv' in the data/ folder."
        )
    df = pd.read_csv(filepath)
    logger.info(f"Loaded dataset: {df.shape[0]:,} rows × {df.shape[1]} columns")
    return df


# ──────────────────────────────────────────────
# 2. EXPLORATION SUMMARY
# ──────────────────────────────────────────────

def explore_dataset(df: pd.DataFrame) -> dict:
    """Return a summary dictionary of dataset statistics."""
    fraud_count = int(df["Class"].sum())
    legit_count = int((df["Class"] == 0).sum())
    fraud_pct = round(fraud_count / len(df) * 100, 4)

    summary = {
        "total_transactions": len(df),
        "fraud_count": fraud_count,
        "legit_count": legit_count,
        "fraud_percentage": fraud_pct,
        "null_values": int(df.isnull().sum().sum()),
        "feature_columns": [c for c in df.columns if c not in ("Class",)],
        "amount_stats": df["Amount"].describe().to_dict(),
    }
    logger.info(f"Fraud: {fraud_count:,} ({fraud_pct}%)  |  Legit: {legit_count:,}")
    return summary


# ──────────────────────────────────────────────
# 3. CLEANING & FEATURE ENGINEERING
# ──────────────────────────────────────────────

def clean_and_engineer(df: pd.DataFrame) -> pd.DataFrame:
    """
    - Drop duplicate rows
    - Handle missing values (fill with column median)
    - Normalize 'Amount' and 'Time' using StandardScaler
    - Drop original Amount/Time columns, replace with scaled versions
    """
    original_len = len(df)
    df = df.drop_duplicates()
    logger.info(f"Duplicates removed: {original_len - len(df):,}")

    # Fill nulls
    null_counts = df.isnull().sum()
    for col in null_counts[null_counts > 0].index:
        df[col].fillna(df[col].median(), inplace=True)
        logger.info(f"  Filled {null_counts[col]} nulls in '{col}' with median")

    # Scale Amount and Time
    scaler = StandardScaler()
    df["scaled_Amount"] = scaler.fit_transform(df[["Amount"]])
    df["scaled_Time"] = scaler.fit_transform(df[["Time"]])
    df.drop(columns=["Amount", "Time"], inplace=True)

    logger.info("Feature engineering complete.")
    return df


# ──────────────────────────────────────────────
# 4. TRAIN / TEST SPLIT
# ──────────────────────────────────────────────

def split_data(df: pd.DataFrame, test_size: float = 0.20, random_state: int = 42):
    """
    Stratified split to maintain class distribution.
    Returns: X_train, X_test, y_train, y_test
    """
    X = df.drop(columns=["Class"])
    y = df["Class"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )
    logger.info(
        f"Split → Train: {len(X_train):,} | Test: {len(X_test):,} "
        f"(fraud in test: {y_test.sum():,})"
    )
    return X_train, X_test, y_train, y_test


# ──────────────────────────────────────────────
# 5. CLASS IMBALANCE HANDLING
# ──────────────────────────────────────────────

def handle_imbalance(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    strategy: str = "smote",
    random_state: int = 42,
):
    """
    Resamples training data to address class imbalance.

    strategy options:
        'smote'        – oversample minority class (SMOTE)
        'undersample'  – undersample majority class
        'combined'     – SMOTE + undersampling pipeline
    """
    logger.info(f"Applying imbalance strategy: '{strategy}'")
    logger.info(f"  Before → Fraud: {y_train.sum():,} | Legit: {(y_train==0).sum():,}")

    if strategy == "smote":
        sampler = SMOTE(random_state=random_state)
        X_res, y_res = sampler.fit_resample(X_train, y_train)

    elif strategy == "undersample":
        sampler = RandomUnderSampler(random_state=random_state)
        X_res, y_res = sampler.fit_resample(X_train, y_train)

    elif strategy == "combined":
        pipeline = ImbPipeline([
            ("smote", SMOTE(sampling_strategy=0.5, random_state=random_state)),
            ("under", RandomUnderSampler(sampling_strategy=1.0, random_state=random_state)),
        ])
        X_res, y_res = pipeline.fit_resample(X_train, y_train)

    else:
        raise ValueError(f"Unknown strategy '{strategy}'. Choose: smote, undersample, combined")

    logger.info(f"  After  → Fraud: {y_res.sum():,} | Legit: {(y_res==0).sum():,}")
    return X_res, y_res


# ──────────────────────────────────────────────
# 6. INFERENCE SCALER  (fit once, reuse at runtime)
# ──────────────────────────────────────────────

def fit_and_save_inference_scaler(X_train: pd.DataFrame):
    """Fit a scaler on training data and persist it for real-time inference."""
    scaler = StandardScaler()
    scaler.fit(X_train)
    os.makedirs(os.path.dirname(SCALER_PATH), exist_ok=True)
    joblib.dump(scaler, SCALER_PATH)
    logger.info(f"Inference scaler saved → {SCALER_PATH}")
    return scaler


def load_inference_scaler():
    """Load the persisted inference scaler."""
    if not os.path.exists(SCALER_PATH):
        raise FileNotFoundError("Inference scaler not found. Run training pipeline first.")
    return joblib.load(SCALER_PATH)


# ──────────────────────────────────────────────
# 7. FULL PIPELINE (convenience wrapper)
# ──────────────────────────────────────────────

def run_preprocessing_pipeline(
    filepath: str,
    imbalance_strategy: str = "smote",
    test_size: float = 0.20,
    random_state: int = 42,
):
    """
    End-to-end preprocessing:
      load → explore → clean → split → balance

    Returns:
        X_train_res, X_test, y_train_res, y_test, summary
    """
    df = load_dataset(filepath)
    summary = explore_dataset(df)
    df = clean_and_engineer(df)
    X_train, X_test, y_train, y_test = split_data(df, test_size, random_state)
    fit_and_save_inference_scaler(X_train)
    X_train_res, y_train_res = handle_imbalance(X_train, y_train, imbalance_strategy, random_state)

    return X_train_res, X_test, y_train_res, y_test, summary


# ──────────────────────────────────────────────
# Quick self-test
# ──────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    filepath = sys.argv[1] if len(sys.argv) > 1 else "data/creditcard.csv"
    X_tr, X_te, y_tr, y_te, summary = run_preprocessing_pipeline(filepath)
    print("\n=== Summary ===")
    for k, v in summary.items():
        if k != "amount_stats":
            print(f"  {k}: {v}")
    print(f"\nX_train shape: {X_tr.shape}, X_test shape: {X_te.shape}")
