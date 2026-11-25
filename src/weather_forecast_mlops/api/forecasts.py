"""Emite e consulta previsões imutáveis no PostgreSQL."""

import json
from datetime import UTC, date, datetime, timedelta
from hashlib import sha256
from math import isfinite
from uuid import UUID, uuid4
from zoneinfo import ZoneInfo

import pandas as pd
from sqlalchemy import Connection, Engine, select
from sqlalchemy.dialects.postgresql import insert

from weather_forecast_mlops.api.schemas import Forecast
from weather_forecast_mlops.config import DataConfig
from weather_forecast_mlops.data.forecasts import (
    feature_snapshots,
    model_predictions,
    model_versions,
)
from weather_forecast_mlops.data.open_meteo import UNITS
from weather_forecast_mlops.data.storage import observations, runs, series_filter
from weather_forecast_mlops.features import FEATURES, build_examples
from weather_forecast_mlops.tracking import RegisteredArtifact


class ForecastConflict(Exception):
    """A previsão ainda não pode ser emitida para esta data."""


class InferenceUnavailable(Exception):
    """O artefato não conseguiu produzir uma temperatura válida."""


def check_database(engine: Engine) -> None:
    """Confere que o esquema usado pela API existe e pode ser consultado pelo usuário do banco."""
    with engine.connect() as connection:
        for table in (runs, observations, model_versions, feature_snapshots, model_predictions):
            connection.execute(select(table).limit(0))


def _forecast_query():
    """Monta o SELECT comum, unindo cada previsão à cópia das features usadas."""
    return select(
        model_predictions.c.id.label("prediction_id"),
        model_predictions.c.location,
        model_predictions.c.issued_at,
        model_predictions.c.target_date,
        model_predictions.c.horizon_days,
        model_predictions.c.temperature_max_c,
        model_predictions.c.model_version,
        model_predictions.c.feature_snapshot_id,
        feature_snapshots.c.feature_cutoff_at,
        feature_snapshots.c.last_reference_date,
        feature_snapshots.c.snapshot_hash,
    ).select_from(model_predictions.join(feature_snapshots))


def get_forecast(engine: Engine, prediction_id: UUID) -> Forecast | None:
    """Busca pelo UUID e retorna a previsão persistida ou None quando estiver ausente."""
    with engine.connect() as connection:
        row = (
            connection.execute(_forecast_query().where(model_predictions.c.id == prediction_id))
            .mappings()
            .one_or_none()
        )
    return Forecast.model_validate(row) if row is not None else None


def forecasts_on(engine: Engine, target_date: date) -> list[Forecast]:
    """Lista as previsões de uma data alvo, da emissão mais recente para a mais antiga."""
    query = (
        _forecast_query()
        .where(model_predictions.c.target_date == target_date)
        .order_by(model_predictions.c.issued_at.desc(), model_predictions.c.id)
    )
    with engine.connect() as connection:
        return [Forecast.model_validate(row) for row in connection.execute(query).mappings()]


def _available_features(
    connection: Connection, config: DataConfig, target_date: date, cutoff: datetime
) -> tuple[date, pd.DataFrame]:
    """Monta as entradas para uma data alvo usando observações elegíveis no corte.

    Consulta dias completos de coletas finalizadas até o horário de corte. Retorna
    a data da última referência e uma linha de features na ordem esperada.
    """
    last_day = target_date - timedelta(days=config.horizon_days + config.availability_lag_days)
    first_day = last_day - timedelta(days=7)
    query = (
        select(observations.c.valid_on, *(observations.c[key] for key in UNITS))
        .select_from(observations.join(runs))
        .where(
            *series_filter(config),
            observations.c.valid_on.between(first_day, last_day),
            observations.c.last_changed_at <= cutoff,
            runs.c.status == "completed",
            runs.c.finished_at <= cutoff,
        )
        .order_by(observations.c.valid_on)
    )
    rows = connection.execute(query).all()
    if len(rows) != (last_day - first_day).days + 1:
        raise ForecastConflict(
            f"O histórico de {first_day} a {last_day} está incompleto para o horário de corte."
        )
    history = pd.DataFrame(rows, columns=["valid_on", *UNITS]).set_index("valid_on")
    history.index = pd.to_datetime(history.index)
    # A grade inclui a data alvo para aplicar os mesmos deslocamentos usados no treino.
    # Os dias posteriores à última referência permanecem sem observações.
    grid = history.reindex(pd.date_range(first_day, target_date, name="valid_on"))
    features = build_examples(grid, config).loc[[pd.Timestamp(target_date)], FEATURES]
    if not all(isfinite(value) for value in features.iloc[0]):
        raise ForecastConflict("O histórico elegível contém valores meteorológicos inválidos.")
    return last_day, features


def issue_forecast(
    engine: Engine,
    config: DataConfig,
    artifact: RegisteredArtifact,
    target_date: date,
    now: datetime,
) -> tuple[Forecast, bool]:
    """Emite ou recupera a previsão única para localização, data e versão do modelo.

    Valida a janela de emissão e grava a previsão e suas entradas na mesma
    transação. Retorna a previsão e um indicador de criação usado pelo HTTP.
    """
    zone = ZoneInfo(config.timezone)
    issue_day = now.astimezone(zone).date()
    cutoff = datetime.combine(issue_day, config.issue_time, tzinfo=zone).astimezone(UTC)
    if target_date != issue_day + timedelta(days=config.horizon_days):
        raise ForecastConflict("A data alvo deve corresponder a amanhã no fuso da previsão.")
    if now < cutoff:
        raise ForecastConflict(f"A emissão abre às {config.issue_time} em {config.timezone}.")

    lookup = _forecast_query().where(
        model_predictions.c.location == config.location,
        model_predictions.c.target_date == target_date,
        model_predictions.c.model_version == artifact.version,
    )
    with engine.connect() as connection:
        with connection.begin() as transaction:
            existing = connection.execute(lookup).mappings().one_or_none()
            if existing is not None:
                return Forecast.model_validate(existing), False

            last_day, features = _available_features(connection, config, target_date, cutoff)
            try:
                temperature = float(artifact.pipeline.predict(features).item())
            except (ValueError, TypeError, RuntimeError) as error:
                raise InferenceUnavailable from error
            if not isfinite(temperature):
                raise InferenceUnavailable
            # Serializa as entradas em ordem estável para identificar a cópia usada na emissão.
            values = features.iloc[0].to_dict()
            encoded = json.dumps(values, sort_keys=True, separators=(",", ":"), allow_nan=False)
            snapshot_id = uuid4()
            connection.execute(
                insert(model_versions)
                .values(
                    version=artifact.version,
                    name=artifact.name,
                    dataset_hash=artifact.dataset_hash,
                    model_uri=artifact.model_uri,
                    mlflow_run_id=artifact.mlflow_run_id,
                    tracking_uri=artifact.tracking_uri,
                    model_sha256=artifact.model_sha256,
                )
                .on_conflict_do_nothing(index_elements=[model_versions.c.version])
            )
            connection.execute(
                feature_snapshots.insert().values(
                    id=snapshot_id,
                    feature_cutoff_at=cutoff,
                    last_reference_date=last_day,
                    features=values,
                    snapshot_hash=sha256(encoded.encode()).hexdigest(),
                )
            )
            stored_id = connection.scalar(
                insert(model_predictions)
                .values(
                    id=uuid4(),
                    location=config.location,
                    issued_at=now.astimezone(UTC),
                    target_date=target_date,
                    horizon_days=config.horizon_days,
                    temperature_max_c=temperature,
                    model_version=artifact.version,
                    feature_snapshot_id=snapshot_id,
                )
                .on_conflict_do_nothing(
                    index_elements=["location", "target_date", "model_version"]
                )
                .returning(model_predictions.c.id)
            )
            if stored_id is not None:
                return Forecast.model_validate(connection.execute(lookup).mappings().one()), True
            # Outra transação já emitiu a previsão. Descarte o snapshot desta tentativa.
            transaction.rollback()
        return Forecast.model_validate(connection.execute(lookup).mappings().one()), False
