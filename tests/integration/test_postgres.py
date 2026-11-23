import os
from unittest.mock import Mock
from uuid import uuid4

import pytest
from alembic.config import Config
from sqlalchemy import create_engine, func, select
from sqlalchemy.engine import make_url
from sqlalchemy.schema import CreateSchema, DropSchema

from alembic import command
from weather_forecast_mlops.data.storage import ingest_window, load_history, observations, runs


@pytest.fixture
def postgres(monkeypatch):
    # Este teste exige um banco descartável dedicado e nunca usa DATABASE_URL diretamente.
    database = os.getenv("WEATHER_TEST_DATABASE_URL")
    if not database:
        pytest.skip("Configure WEATHER_TEST_DATABASE_URL para um banco PostgreSQL de teste vazio.")
    admin = create_engine(database, hide_parameters=True)
    schema = f"weather_test_{uuid4().hex}"
    with admin.begin() as connection:
        connection.execute(CreateSchema(schema))
    scoped = make_url(database).update_query_dict({"options": f"-csearch_path={schema}"})
    monkeypatch.setenv("DATABASE_URL", scoped.render_as_string(hide_password=False))
    engine = create_engine(scoped, hide_parameters=True)
    config = Config("alembic.ini")
    try:
        command.upgrade(config, "head")
        yield engine
    finally:
        engine.dispose()
        with admin.begin() as connection:
            connection.execute(DropSchema(schema, cascade=True))
        admin.dispose()


def test_ingestion_is_idempotent_and_tracks_revisions(postgres, data_config, archive_payload):
    client = Mock()
    client.get.return_value.json.return_value = archive_payload
    start, end = data_config.history_start, data_config.history_end
    assert ingest_window(postgres, client, data_config, start, end) == 3
    assert ingest_window(postgres, client, data_config, start, end) == 3
    with postgres.connect() as conn:
        assert conn.execute(select(observations.c.revision)).scalars().all() == [1, 1, 1]
        assert conn.scalar(select(func.count(runs.c.id))) == 2
        assert conn.scalar(select(func.count(func.distinct(runs.c.payload_hash)))) == 1

    archive_payload["daily"]["temperature_2m_max"][0] = 31.4
    ingest_window(postgres, client, data_config, start, end)
    assert load_history(postgres, data_config).iloc[0].temperature_2m_max == 31.4
    with postgres.connect() as conn:
        assert (
            conn.scalar(select(observations.c.revision).where(observations.c.valid_on == start))
            == 2
        )

    archive_payload["daily"]["temperature_2m_max"][0] = None
    with pytest.raises(ValueError):
        ingest_window(postgres, client, data_config, start, end)
    assert load_history(postgres, data_config).iloc[0].temperature_2m_max == 31.4
    with postgres.connect() as conn:
        failed = conn.execute(select(runs).where(runs.c.status == "failed")).one()
        assert failed.error_type == "ValueError"
