"""
database.py
-----------
SQLAlchemy-based persistence layer.
Stores fraudulent transactions detected by the model.
Supports SQLite (default, zero-config) and MySQL.
"""

import os
import logging
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import (
    create_engine, Column, Integer, Float, String,
    DateTime, Boolean, Text, Index,
)
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ── Default SQLite path (can be overridden via DATABASE_URL env var) ──────────
_DEFAULT_DB = os.path.join(os.path.dirname(__file__), "..", "database", "fraud_records.db")
DATABASE_URL = os.environ.get("DATABASE_URL", f"sqlite:///{_DEFAULT_DB}")


# ──────────────────────────────────────────────
# 1. ORM BASE & MODELS
# ──────────────────────────────────────────────

class Base(DeclarativeBase):
    pass


class FraudTransaction(Base):
    """
    Stores every transaction flagged as fraudulent by the model.
    """
    __tablename__ = "fraud_transactions"

    id                  = Column(Integer, primary_key=True, autoincrement=True)
    flagged_at          = Column(DateTime, default=lambda: datetime.now(timezone.utc), nullable=False)

    # Raw transaction fields
    transaction_amount  = Column(Float, nullable=False)
    transaction_time    = Column(Float, nullable=True)   # seconds since first transaction in dataset

    # Prediction outputs
    fraud_probability   = Column(Float, nullable=False)  # model's P(fraud)
    model_used          = Column(String(64), default="XGBoost")
    prediction_threshold= Column(Float, default=0.5)

    # SHAP explanation (serialised JSON string)
    shap_explanation    = Column(Text, nullable=True)    # JSON: {feature: shap_value, ...}
    top_shap_features   = Column(Text, nullable=True)    # JSON: [{feature, shap_value, direction}, ...]

    # Optional metadata
    transaction_id      = Column(String(128), nullable=True)  # external reference
    source              = Column(String(128), default="API")  # 'API', 'batch', 'stream'
    reviewed            = Column(Boolean, default=False)      # manually reviewed flag
    review_note         = Column(Text, nullable=True)

    __table_args__ = (
        Index("ix_flagged_at", "flagged_at"),
        Index("ix_fraud_prob", "fraud_probability"),
    )

    def to_dict(self) -> dict:
        import json
        return {
            "id":                   self.id,
            "flagged_at":           self.flagged_at.isoformat() if self.flagged_at else None,
            "transaction_amount":   self.transaction_amount,
            "transaction_time":     self.transaction_time,
            "fraud_probability":    self.fraud_probability,
            "model_used":           self.model_used,
            "prediction_threshold": self.prediction_threshold,
            "shap_explanation":     json.loads(self.shap_explanation) if self.shap_explanation else None,
            "top_shap_features":    json.loads(self.top_shap_features) if self.top_shap_features else None,
            "transaction_id":       self.transaction_id,
            "source":               self.source,
            "reviewed":             self.reviewed,
            "review_note":          self.review_note,
        }

    def __repr__(self):
        return f"<FraudTransaction id={self.id} prob={self.fraud_probability:.4f} at={self.flagged_at}>"


# ──────────────────────────────────────────────
# 2. ENGINE & SESSION FACTORY
# ──────────────────────────────────────────────

_engine: Optional[object] = None
_SessionFactory: Optional[sessionmaker] = None


def init_db(database_url: str = DATABASE_URL, echo: bool = False):
    """
    Initialise the database engine and create tables if they don't exist.
    Call once at application startup.
    """
    global _engine, _SessionFactory

    os.makedirs(os.path.dirname(_DEFAULT_DB), exist_ok=True)

    _engine = create_engine(database_url, echo=echo)
    Base.metadata.create_all(_engine)
    _SessionFactory = sessionmaker(bind=_engine)

    logger.info(f"Database initialised → {database_url}")
    return _engine


def get_session() -> Session:
    """Return a new SQLAlchemy Session. Caller is responsible for close/commit."""
    if _SessionFactory is None:
        init_db()
    return _SessionFactory()


# ──────────────────────────────────────────────
# 3. CRUD OPERATIONS
# ──────────────────────────────────────────────

def store_fraud_transaction(
    transaction_amount: float,
    fraud_probability: float,
    shap_explanation: dict = None,
    top_shap_features: list = None,
    transaction_time: float = None,
    transaction_id: str = None,
    model_used: str = "XGBoost",
    prediction_threshold: float = 0.5,
    source: str = "API",
) -> FraudTransaction:
    """
    Persist a single flagged transaction to the database.
    Returns the saved ORM object with its assigned `id`.
    """
    import json
    session = get_session()
    try:
        record = FraudTransaction(
            transaction_amount=transaction_amount,
            fraud_probability=fraud_probability,
            shap_explanation=json.dumps(shap_explanation) if shap_explanation else None,
            top_shap_features=json.dumps(top_shap_features) if top_shap_features else None,
            transaction_time=transaction_time,
            transaction_id=transaction_id,
            model_used=model_used,
            prediction_threshold=prediction_threshold,
            source=source,
        )
        session.add(record)
        session.commit()
        session.refresh(record)
        logger.info(f"Stored fraud transaction id={record.id} prob={fraud_probability:.4f}")
        return record
    except Exception as e:
        session.rollback()
        logger.error(f"Failed to store transaction: {e}")
        raise
    finally:
        session.close()


def get_all_fraud_transactions(limit: int = 100, offset: int = 0) -> list[dict]:
    """Retrieve paginated fraud records, most recent first."""
    session = get_session()
    try:
        records = (
            session.query(FraudTransaction)
            .order_by(FraudTransaction.flagged_at.desc())
            .offset(offset)
            .limit(limit)
            .all()
        )
        return [r.to_dict() for r in records]
    finally:
        session.close()


def get_transaction_by_id(record_id: int) -> Optional[dict]:
    """Retrieve a single fraud record by primary key."""
    session = get_session()
    try:
        record = session.query(FraudTransaction).get(record_id)
        return record.to_dict() if record else None
    finally:
        session.close()


def mark_reviewed(record_id: int, note: str = "") -> bool:
    """Mark a fraud record as manually reviewed."""
    session = get_session()
    try:
        record = session.query(FraudTransaction).get(record_id)
        if record is None:
            return False
        record.reviewed = True
        record.review_note = note
        session.commit()
        logger.info(f"Transaction id={record_id} marked as reviewed.")
        return True
    except Exception as e:
        session.rollback()
        logger.error(f"Failed to mark reviewed: {e}")
        raise
    finally:
        session.close()


def get_fraud_stats() -> dict:
    """Summary statistics over all stored fraud transactions."""
    from sqlalchemy import func
    session = get_session()
    try:
        total  = session.query(func.count(FraudTransaction.id)).scalar() or 0
        avg_p  = session.query(func.avg(FraudTransaction.fraud_probability)).scalar() or 0.0
        max_p  = session.query(func.max(FraudTransaction.fraud_probability)).scalar() or 0.0
        rev    = session.query(func.count(FraudTransaction.id)).filter(FraudTransaction.reviewed == True).scalar() or 0
        return {
            "total_fraud_records": total,
            "avg_fraud_probability": round(float(avg_p), 4),
            "max_fraud_probability": round(float(max_p), 4),
            "reviewed_count": rev,
            "pending_review": total - rev,
        }
    finally:
        session.close()


# ──────────────────────────────────────────────
# Quick self-test
# ──────────────────────────────────────────────
if __name__ == "__main__":
    init_db(echo=True)

    # Insert a dummy fraud record
    rec = store_fraud_transaction(
        transaction_amount=2500.75,
        fraud_probability=0.9321,
        shap_explanation={"V14": -0.8, "V4": 0.3},
        top_shap_features=[
            {"feature": "V14", "shap_value": -0.8, "direction": "increases fraud probability"},
        ],
        transaction_time=86400.0,
        transaction_id="TXN_TEST_001",
        source="test",
    )
    print(rec)

    stats = get_fraud_stats()
    print("\nFraud DB stats:", stats)

    all_records = get_all_fraud_transactions(limit=5)
    print(f"\nFirst {len(all_records)} record(s):")
    for r in all_records:
        print(" ", r)
