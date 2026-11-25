"""Vincula o SHA-256 do modelo a uma versão verificada no Model Registry."""

from urllib.parse import urlsplit

from sqlalchemy import Connection, select
from sqlalchemy.dialects.postgresql import insert

from weather_forecast_mlops.data.forecasts import model_registrations, model_versions


def record_registration(
    conn: Connection,
    *,
    model_sha256: str,
    candidate: str,
    dataset_sha256: str,
    tracking_uri: str,
    registered_name: str,
    registry_version: int,
    run_id: str,
) -> None:
    """Grava a proveniência já verificada e permite repetir a operação após uma falha."""
    uri = urlsplit(tracking_uri)
    if uri.username is not None or uri.password is not None or uri.query or uri.fragment:
        raise ValueError("Forneça um URI de tracking sem credenciais, query ou fragmento.")
    model_uri = f"models:/{registered_name}/{registry_version}"
    conn.execute(
        insert(model_versions)
        .values(version=model_sha256, name=candidate, dataset_hash=dataset_sha256)
        .on_conflict_do_nothing(index_elements=[model_versions.c.version])
    )
    identity = conn.execute(
        select(model_versions.c.name, model_versions.c.dataset_hash).where(
            model_versions.c.version == model_sha256
        )
    ).one()
    if tuple(identity) != (candidate, dataset_sha256):
        raise ValueError("O SHA-256 do modelo já está associado a outros metadados.")

    conn.execute(
        insert(model_registrations)
        .values(
            tracking_uri=tracking_uri,
            model_uri=model_uri,
            model_version=model_sha256,
            mlflow_run_id=run_id,
        )
        .on_conflict_do_nothing(index_elements=["tracking_uri", "model_uri"])
    )
    stored = conn.execute(
        select(model_registrations.c.model_version, model_registrations.c.mlflow_run_id).where(
            model_registrations.c.tracking_uri == tracking_uri,
            model_registrations.c.model_uri == model_uri,
        )
    ).one()
    if tuple(stored) != (model_sha256, run_id):
        raise ValueError("A versão do Model Registry já está associada a outro modelo ou run.")
