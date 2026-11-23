"""Histórico diário e auditoria da ingestão no PostgreSQL."""

from dataclasses import asdict
from datetime import UTC, date, datetime, timedelta
from hashlib import sha256
from uuid import uuid4

import pandas as pd
from requests import Session
from sqlalchemy import (
    CheckConstraint,
    Column,
    Date,
    DateTime,
    Engine,
    Float,
    ForeignKey,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    Uuid,
    case,
    func,
    or_,
    select,
)
from sqlalchemy.dialects.postgresql import JSONB, insert

from weather_forecast_mlops.config import DataConfig
from weather_forecast_mlops.data.open_meteo import SOURCE, UNITS, fetch_daily, request_parameters

metadata = MetaData()
runs = Table(
    "ingestion_runs",
    metadata,
    Column("id", Uuid, primary_key=True),
    Column("request_key", String(64), nullable=False, index=True),
    Column("endpoint", Text, nullable=False),
    Column("parameters", JSONB, nullable=False),
    Column("started_at", DateTime(timezone=True), nullable=False),
    Column("finished_at", DateTime(timezone=True)),
    Column("status", String(12), nullable=False),
    Column("record_count", Integer),
    Column("payload_hash", String(64)),
    Column("error_type", Text),
    CheckConstraint("status IN ('running', 'completed', 'failed')", name="ck_run_status"),
)
observations = Table(
    "weather_observations",
    metadata,
    Column("location", Text, primary_key=True),
    Column("source", Text, primary_key=True),
    Column("product", Text, primary_key=True),
    Column("valid_on", Date, primary_key=True),
    Column("latitude", Float, nullable=False),
    Column("longitude", Float, nullable=False),
    Column("timezone", Text, nullable=False),
    *(Column(name, Float, nullable=False) for name in UNITS),
    Column("ingestion_run_id", Uuid, ForeignKey(runs.c.id), nullable=False),
    Column("last_checked_at", DateTime(timezone=True), nullable=False),
    Column("last_changed_at", DateTime(timezone=True), nullable=False),
    Column("revision", Integer, nullable=False),
    CheckConstraint("temperature_2m_min <= temperature_2m_max", name="ck_temperature_order"),
    CheckConstraint("precipitation_sum >= 0", name="ck_precipitation_nonnegative"),
)


def ingest_window(
    engine: Engine, session: Session, config: DataConfig, start: date, end: date
) -> int:
    """Persiste um lote atomicamente e registra cada tentativa, inclusive falhas."""
    run_id = uuid4()
    started_at = datetime.now(UTC)
    params = request_parameters(config, start, end)
    request_key = sha256(repr((config.location, config.endpoint, params)).encode()).hexdigest()
    with engine.begin() as connection:
        connection.execute(
            runs.insert().values(
                id=run_id,
                request_key=request_key,
                endpoint=config.endpoint,
                parameters=params,
                started_at=started_at,
                status="running",
            )
        )
    try:
        rows = fetch_daily(session, config, start, end)
        payload_hash = sha256(repr(rows).encode()).hexdigest()
        changes = ("latitude", "longitude", "timezone", *UNITS)
        statement = insert(observations)
        incoming = statement.excluded
        revised = or_(*(observations.c[name].is_distinct_from(incoming[name]) for name in changes))
        upsert = statement.on_conflict_do_update(
            index_elements=list(observations.primary_key.columns),
            set_={
                **{name: incoming[name] for name in changes},
                "ingestion_run_id": case(
                    (revised, incoming.ingestion_run_id), else_=observations.c.ingestion_run_id
                ),
                "last_changed_at": case(
                    (revised, started_at), else_=observations.c.last_changed_at
                ),
                "last_checked_at": started_at,
                "revision": observations.c.revision + case((revised, 1), else_=0),
            },
            where=observations.c.last_checked_at < started_at,
        )
        with engine.begin() as connection:
            connection.execute(
                upsert,
                [
                    {
                        **asdict(row),
                        "location": config.location,
                        "source": SOURCE,
                        "product": config.product,
                        "latitude": config.latitude,
                        "longitude": config.longitude,
                        "timezone": config.timezone,
                        "ingestion_run_id": run_id,
                        "last_checked_at": started_at,
                        "last_changed_at": started_at,
                        "revision": 1,
                    }
                    for row in rows
                ],
            )
            connection.execute(
                runs.update()
                .where(runs.c.id == run_id)
                .values(
                    status="completed",
                    finished_at=datetime.now(UTC),
                    record_count=len(rows),
                    payload_hash=payload_hash,
                )
            )
    except Exception as error:
        with engine.begin() as connection:
            connection.execute(
                runs.update()
                .where(runs.c.id == run_id)
                .values(
                    status="failed",
                    finished_at=datetime.now(UTC),
                    error_type=type(error).__name__,
                )
            )
        raise
    return len(rows)


def _series_filter(config: DataConfig) -> tuple:
    return (
        observations.c.location == config.location,
        observations.c.source == SOURCE,
        observations.c.product == config.product,
        observations.c.latitude == config.latitude,
        observations.c.longitude == config.longitude,
        observations.c.timezone == config.timezone,
    )


def incremental_start(engine: Engine, config: DataConfig, end: date) -> date:
    with engine.connect() as connection:
        last_day = connection.scalar(
            select(func.max(observations.c.valid_on)).where(
                *_series_filter(config),
                observations.c.valid_on <= end,
            )
        )
    if last_day is None:
        raise ValueError("Execute o backfill histórico antes da coleta incremental.")
    return max(
        config.history_start,
        min(last_day + timedelta(days=1), end - timedelta(days=config.refresh_days - 1)),
    )


def load_history(engine: Engine, config: DataConfig, end: date | None = None) -> pd.DataFrame:
    end_date = end or config.history_end
    query = (
        select(observations.c.valid_on, *(observations.c[name] for name in UNITS))
        .where(
            *_series_filter(config),
            observations.c.valid_on.between(config.history_start, end_date),
        )
        .order_by(observations.c.valid_on)
    )
    with engine.connect() as connection:
        history = pd.read_sql_query(
            query, connection, parse_dates=["valid_on"], index_col="valid_on"
        )
    expected = pd.date_range(config.history_start, end_date, name="valid_on")
    if not history.index.equals(expected):
        raise ValueError("Histórico incompleto. Execute ou corrija o backfill antes de continuar.")
    return history
