"""Versões de modelo, entradas congeladas e histórico de previsões emitidas."""

from sqlalchemy import (
    CheckConstraint,
    Column,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Table,
    Text,
    UniqueConstraint,
    Uuid,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB

from weather_forecast_mlops.data.storage import metadata

# Vincula o identificador da emissão ao artefato registrado e ao conjunto de treino.
model_versions = Table(
    "model_versions",
    metadata,
    Column("version", String(64), primary_key=True),
    Column("name", Text, nullable=False),
    Column("dataset_hash", String(64), nullable=False),
    Column("model_uri", Text),
    Column("mlflow_run_id", Text),
    Column("tracking_uri", Text),
    Column("model_sha256", String(64)),
)

model_registrations = Table(
    "model_registrations",
    metadata,
    Column("tracking_uri", Text, primary_key=True),
    Column("model_uri", Text, primary_key=True),
    Column(
        "model_version",
        String(64),
        ForeignKey(model_versions.c.version),
        nullable=False,
        index=True,
    ),
    Column("mlflow_run_id", Text, nullable=False),
    Column("verified_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
)

# Preserva os valores recebidos pelo modelo no instante da previsão.
feature_snapshots = Table(
    "feature_snapshots",
    metadata,
    Column("id", Uuid, primary_key=True),
    Column("feature_cutoff_at", DateTime(timezone=True), nullable=False),
    Column("last_reference_date", Date, nullable=False),
    Column("features", JSONB, nullable=False),
    Column("snapshot_hash", String(64), nullable=False),
)

# A combinação de local, data e versão distingue emissões e dá suporte a tentativas repetidas.
model_predictions = Table(
    "model_predictions",
    metadata,
    Column("id", Uuid, primary_key=True),
    Column("location", Text, nullable=False),
    Column("issued_at", DateTime(timezone=True), nullable=False, index=True),
    Column("target_date", Date, nullable=False, index=True),
    Column("horizon_days", Integer, nullable=False),
    Column("temperature_max_c", Float, nullable=False),
    Column("model_version", String(64), ForeignKey(model_versions.c.version), nullable=False),
    Column("feature_snapshot_id", Uuid, ForeignKey(feature_snapshots.c.id), nullable=False),
    UniqueConstraint("location", "target_date", "model_version", name="uq_prediction_issuance"),
    CheckConstraint("horizon_days = 1", name="ck_prediction_next_day"),
)

drift_notifications = Table(
    "drift_notifications",
    metadata,
    Column("location", Text, primary_key=True),
    Column("model_version", String(64), ForeignKey(model_versions.c.version), primary_key=True),
    Column("window_end", Date, nullable=False),
    Column("alert_started_on", Date),
    Column("dispatched_at", DateTime(timezone=True)),
)
