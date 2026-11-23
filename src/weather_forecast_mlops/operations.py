"""Immutable issuance and delayed reconciliation of next-day predictions."""
import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
from sqlalchemy import Column, Date, DateTime, Float, ForeignKey, Integer, MetaData, String, Table, Uuid, UniqueConstraint, func, select
from sqlalchemy.dialects.postgresql import JSONB, insert
from uuid import uuid4

from weather_forecast_mlops.config import DataConfig
from weather_forecast_mlops.data.storage import load_history, observations
from weather_forecast_mlops.features import FEATURES, TARGET, build_examples
from weather_forecast_mlops.modeling.production import load_approved

metadata = MetaData()
predictions = Table(
    "model_predictions", metadata,
    Column("id", Uuid, primary_key=True),
    Column("location", String, nullable=False),
    Column("issued_at", DateTime(timezone=True), nullable=False),
    Column("target_date", Date, nullable=False),
    Column("feature_cutoff_at", DateTime(timezone=True), nullable=False),
    Column("last_reference_date", Date, nullable=False),
    Column("predicted_c", Float, nullable=False),
    Column("model_sha256", String(64), nullable=False),
    Column("mlflow_run_id", String),
    Column("features", JSONB, nullable=False),
    Column("features_sha256", String(64), nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False),
    UniqueConstraint("location", "issued_at", "model_sha256", name="uq_prediction_issue_model"),
)
evaluations = Table(
    "model_evaluations", metadata,
    Column("prediction_id", Uuid, primary_key=True),
    Column("reference_source", String, nullable=False),
    Column("reference_revision", Integer, nullable=False),
    Column("actual_c", Float, nullable=False),
    Column("error_c", Float, nullable=False),
    Column("absolute_error_c", Float, nullable=False),
    Column("squared_error_c", Float, nullable=False),
    Column("evaluated_at", DateTime(timezone=True), nullable=False),
)

def issue_forecast(engine, config: DataConfig, model_dir: Path, now: datetime | None = None) -> dict:
    clock = now or datetime.now(timezone.utc)
    local = clock.astimezone(ZoneInfo(config.timezone))
    issue_local = datetime.combine(local.date(), config.issue_time, tzinfo=ZoneInfo(config.timezone))
    if local < issue_local:
        raise ValueError("Cannot issue prediction before the configured local issue time.")
    issued_at = issue_local.astimezone(timezone.utc)
    target_date = local.date() + timedelta(days=config.horizon_days)
    allowed_last_date = local.date() - timedelta(days=config.availability_lag_days)
    model, model_meta = load_approved(model_dir)
    with engine.begin() as connection:
        prior = connection.execute(select(predictions).where(
            predictions.c.location == config.location,
            predictions.c.issued_at == issued_at,
            predictions.c.model_sha256 == model_meta["artifact_sha256"],
        )).mappings().first()
        if prior:
            return dict(prior)
    # No future labels: append placeholder rows to generate lags and calendar features.
    history = load_history(engine, config, end=allowed_last_date)
    extended = history.reindex(pd.date_range(history.index[0], pd.Timestamp(target_date), name=history.index.name))
    row = build_examples(extended, config).loc[pd.Timestamp(target_date)]
    if pd.Timestamp(row["last_reference_date"]).date() != allowed_last_date:
        raise ValueError("Temporal cutoff mismatch.")
    x = pd.DataFrame([{name: float(row[name]) for name in FEATURES}], columns=FEATURES)
    if x.isna().any().any():
        raise ValueError("Missing forecast features.")
    value = float(model.predict(x)[0])
    features = x.iloc[0].to_dict()
    features_hash = hashlib.sha256(json.dumps(features, sort_keys=True).encode()).hexdigest()
    values = dict(id=uuid4(), location=config.location, issued_at=issued_at,
                  target_date=target_date, feature_cutoff_at=issued_at,
                  last_reference_date=allowed_last_date, predicted_c=value,
                  model_sha256=model_meta["artifact_sha256"], mlflow_run_id=model_meta["mlflow_run_id"],
                  features=features, features_sha256=features_hash, created_at=clock)
    stmt = insert(predictions).values(**values).on_conflict_do_nothing(
        constraint="uq_prediction_issue_model"
    ).returning(predictions.c.id)
    with engine.begin() as connection:
        connection.execute(stmt)
        stored = connection.execute(select(predictions).where(
            predictions.c.location == config.location,
            predictions.c.issued_at == issued_at,
            predictions.c.model_sha256 == model_meta["artifact_sha256"],
        )).mappings().one()
    return dict(stored)

def reconcile(engine, config: DataConfig) -> int:
    """Append first available ERA5 reference; subsequent revisions require explicit policy."""
    with engine.begin() as connection:
        p = predictions.alias("p")
        o = observations.alias("o")
        e = evaluations.alias("e")
        query = (select(p.c.id, p.c.predicted_c, o.c.temperature_2m_max, o.c.revision)
                 .join(o, (p.c.location == o.c.location) & (p.c.target_date == o.c.valid_on))
                 .outerjoin(e, p.c.id == e.c.prediction_id)
                 .where(p.c.location == config.location, o.c.source == "open-meteo",
                        o.c.product == config.product, e.c.prediction_id.is_(None)))
        rows = connection.execute(query).all()
        for identifier, predicted, actual, revision in rows:
            error = predicted - actual
            connection.execute(insert(evaluations).values(
                prediction_id=identifier, reference_source="open-meteo/" + config.product,
                reference_revision=revision, actual_c=actual, error_c=error,
                absolute_error_c=abs(error), squared_error_c=error*error,
                evaluated_at=datetime.now(timezone.utc),
            ).on_conflict_do_nothing(index_elements=["prediction_id"]))
    return len(rows)

def production_metrics(engine, location: str) -> dict:
    with engine.connect() as connection:
        stmt = select(func.count().label("n"), func.avg(evaluations.c.absolute_error_c).label("mae_c"),
                      func.sqrt(func.avg(evaluations.c.squared_error_c)).label("rmse_c"),
                      func.avg(evaluations.c.error_c).label("bias_c")).select_from(
                      evaluations.join(predictions, evaluations.c.prediction_id == predictions.c.id)
                      ).where(predictions.c.location == location)
        record = connection.execute(stmt).mappings().one()
    return {k: (float(v) if v is not None and k != "n" else v) for k,v in record.items()}
