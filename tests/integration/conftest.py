import os
from uuid import uuid4

import pytest
from alembic.config import Config
from sqlalchemy import create_engine
from sqlalchemy.engine import make_url
from sqlalchemy.schema import CreateSchema, DropSchema

from alembic import command


@pytest.fixture
def postgres(monkeypatch):
    # Este teste exige um banco descartável dedicado e nunca usa DATABASE_URL diretamente.
    """Aplica as migrações em um schema temporário do banco dedicado aos testes."""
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
