# Explainable AI-Based Real-Time Fraud Detection System
### XGBoost + SHAP · Flask API · SQLite/MySQL

> **Authors**: Srushti BS · Sinchana Shetty BN · Monisha P Achar  
> **Guide**: Ms. Smitha BA, Associate Professor  
> **Dept**: CSE (Data Science), RNSIT · [BDS502 Project Work]

---

## Table of Contents
1. [Overview](#overview)
2. [Project Structure](#project-structure)
3. [Quick Start](#quick-start)
4. [Dataset](#dataset)
5. [Training Pipeline](#training-pipeline)
6. [REST API](#rest-api)
7. [Real-Time Predictor](#real-time-predictor)
8. [SHAP Explainability](#shap-explainability)
9. [Database](#database)
10. [Evaluation Results](#evaluation-results)

---

## Overview

This system detects fraudulent credit card transactions in **real time** using **XGBoost** and provides human-readable explanations for every prediction using **SHAP** (SHapley Additive exPlanations).

**Key capabilities:**
- Binary classification: Fraud / Legitimate
- SHAP explanation per prediction (which features drove the decision)
- Automatic storage of flagged transactions to SQL database
- REST API for real-time and batch inference
- Handles severe class imbalance via SMOTE

**SHAP formula:**

```
Total Prediction Score = Base Value + Σ(Feature SHAP Contributions)
```

Each feature receives a positive (pushes toward fraud) or negative (pushes toward legitimate) contribution score.

---

## Project Structure

```
fraud_detection/
│
├── train_pipeline.py          ← End-to-end training entry point
│
├── utils/
│   ├── data_preprocessing.py  ← Load, clean, normalise, SMOTE
│   └── realtime_predictor.py  ← Standalone real-time inference class
│
├── models/
│   ├── model_training.py      ← XGBoost + RF training, evaluation, plots
│   ├── xgboost_model.pkl      ← Saved after training (git-ignored)
│   └── random_forest_model.pkl
│
├── explainability/
│   └── explainability.py      ← SHAP TreeExplainer, plots, single-txn explanation
│
├── database/
│   ├── database.py            ← SQLAlchemy ORM, CRUD operations
│   └── fraud_records.db       ← SQLite file (auto-created)
│
├── api/
│   └── app.py                 ← Flask REST API
│
├── notebooks/
│   └── fraud_detection_analysis.ipynb  ← Full exploratory notebook
│
├── data/
│   └── creditcard.csv         ← Kaggle dataset (download separately)
│
├── results/
│   ├── plots/                 ← Confusion matrix, ROC, PR, feature importance
│   ├── shap_plots/            ← SHAP summary, bar, waterfall, force plots
│   └── all_metrics.json       ← Saved evaluation metrics
│
└── requirements.txt
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Download the dataset

From Kaggle: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud  
Place `creditcard.csv` in the `data/` folder.

### 3. Train the model

```bash
# Default: XGBoost + Random Forest, SMOTE, 80/20 split
python train_pipeline.py

# Options
python train_pipeline.py --strategy undersample
python train_pipeline.py --model xgb --threshold 0.3
python train_pipeline.py --data path/to/other.csv
```

### 4. Start the API server

```bash
python api/app.py
# Server runs on http://localhost:5000
```

### 5. Test a prediction

```bash
curl -s -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "scaled_Time": -1.2,
    "V1": -3.04, "V2": -3.16, "V3": 1.09, "V4": 2.29,
    "V14": -0.71,
    "scaled_Amount": 0.24
  }' | python -m json.tool
```

---

## Dataset

**Credit Card Fraud Detection** (Kaggle, ULB Machine Learning Group)

| Property | Value |
|----------|-------|
| Samples  | 284,807 transactions |
| Features | 30 (Time, V1–V28 PCA, Amount) |
| Fraud rate | 0.172% (492 fraudulent) |
| Class imbalance | ~577:1 |

**Preprocessing steps:**
1. Remove duplicates
2. Fill null values with column median
3. StandardScale `Time` and `Amount` → `scaled_Time`, `scaled_Amount`
4. Stratified 80/20 train-test split
5. SMOTE on training data to balance classes

---

## Training Pipeline

```
train_pipeline.py
│
├── [1/4] Preprocessing
│       load → clean → split → SMOTE
│
├── [2/4] Training
│       XGBoost (300 trees, lr=0.05, depth=6)
│       Random Forest baseline (200 trees)
│
├── [3/4] Evaluation plots
│       Confusion matrix, ROC curve, PR curve, Feature importance
│
└── [4/4] SHAP analysis
        Global summary + bar plots on 500 test samples
```

---

## REST API

### `POST /predict`
Predict a single transaction.

**Request:**
```json
{
  "scaled_Time": -1.2,
  "V1": -3.04, "V2": -3.16,
  "V14": -0.71,
  "scaled_Amount": 0.24,
  "transaction_id": "TXN_12345"
}
```
Missing features default to `0.0`.

**Response:**
```json
{
  "prediction": "FRAUD",
  "fraud_probability": 0.921543,
  "threshold": 0.5,
  "model": "XGBoost",
  "stored_record_id": 42,
  "explanation": {
    "base_value": -2.1,
    "prediction_score": 3.7,
    "top_features": [
      {"feature": "V14", "shap_value": -0.823, "direction": "increases fraud probability"},
      {"feature": "V4",  "shap_value":  0.341, "direction": "decreases fraud probability"}
    ]
  }
}
```

### `POST /predict/batch`
```json
{ "transactions": [{...}, {...}] }
```
Returns `{ "results": [...], "count": N }`.

### `GET /fraud/records?limit=50&offset=0`
Paginated list of stored fraud records.

### `GET /fraud/records/<id>`
Single fraud record with full SHAP explanation.

### `PATCH /fraud/records/<id>/review`
```json
{ "note": "Confirmed fraud — user notified" }
```

### `GET /fraud/stats`
```json
{
  "total_fraud_records": 128,
  "avg_fraud_probability": 0.8731,
  "max_fraud_probability": 0.9999,
  "reviewed_count": 45,
  "pending_review": 83
}
```

### `GET /health`
```json
{ "status": "ok", "model": "XGBoost", "threshold": 0.5 }
```

---

## Real-Time Predictor

Use without Flask, e.g. in a Kafka consumer or batch script:

```python
from utils.realtime_predictor import FraudPredictor

predictor = FraudPredictor(threshold=0.5, store_fraud=True)

result = predictor.predict({
    "scaled_Time": -1.2,
    "V14": -0.71,
    "scaled_Amount": 0.24,
    # ... other features
})

print(result["prediction"])           # "FRAUD" or "LEGITIMATE"
print(result["fraud_probability"])    # e.g. 0.9215
print(result["latency_ms"])           # e.g. 42.7
print(result["explanation"]["top_features"])
```

---

## SHAP Explainability

Every prediction comes with:

| Output | Description |
|--------|-------------|
| `base_value` | Average model output over training set |
| `prediction_score` | `base_value + Σ(shap values)` |
| `top_features` | Ranked list of most influential features |
| `shap_value` | Magnitude of feature's contribution |
| `direction` | Whether feature increases or decreases fraud probability |

**Global plots** (saved to `results/shap_plots/`):
- **Summary (beeswarm)** — feature importance + effect direction across many samples
- **Bar chart** — mean absolute SHAP value per feature
- **Waterfall** — individual transaction breakdown
- **Force plot** — interactive HTML visualization

---

## Database

Fraud records are stored in SQLite by default. Switch to MySQL by setting:

```bash
export DATABASE_URL="mysql+pymysql://user:password@localhost/fraud_db"
```

**Schema (`fraud_transactions` table):**

| Column | Type | Description |
|--------|------|-------------|
| `id` | INT PK | Auto-increment |
| `flagged_at` | DATETIME | UTC timestamp |
| `transaction_amount` | FLOAT | Amount value |
| `fraud_probability` | FLOAT | Model's P(fraud) |
| `model_used` | VARCHAR | e.g. "XGBoost" |
| `shap_explanation` | TEXT | JSON: {feature: shap} |
| `top_shap_features` | TEXT | JSON: ranked list |
| `transaction_id` | VARCHAR | External reference |
| `reviewed` | BOOL | Manual review flag |
| `review_note` | TEXT | Analyst notes |

---

## Evaluation Results

> Actual values depend on your dataset. Typical results on the Kaggle creditcard.csv:

| Metric | XGBoost | Random Forest | Neural Net | Logistic Reg |
|--------|---------|---------------|------------|--------------|
| Accuracy | ~0.9996 | ~0.9995 | ~0.9993 | ~0.9992 |
| Precision | ~0.94 | ~0.91 | ~0.88 | ~0.85 |
| Recall | ~0.83 | ~0.79 | ~0.78 | ~0.62 |
| F1-Score | ~0.88 | ~0.85 | ~0.83 | ~0.72 |
| ROC-AUC | ~0.98 | ~0.97 | ~0.96 | ~0.93 |
| Interpretable | ✅ (SHAP) | ❌ | ❌ | ✅ |

**XGBoost + SHAP achieves the best balance of accuracy and interpretability.**

---

## Hardware Requirements

| Resource | Minimum | Recommended |
|----------|---------|-------------|
| RAM | 8 GB | 16 GB |
| CPU | i5 | i7 / Ryzen 7 |
| Python | 3.10+ | 3.11+ |
| Storage | 2 GB | 5 GB |
