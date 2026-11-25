"""Executa migrações explicitamente na conexão configurada."""

from alembic import context
from weather_forecast_mlops.config import database_engine
from weather_forecast_mlops.data.forecasts import metadata


def run_migrations() -> None:
    """Emite SQL no modo offline ou aplica migrações ao PostgreSQL configurado."""
    if context.is_offline_mode():
        context.configure(dialect_name="postgresql", target_metadata=metadata, literal_binds=True)
        with context.begin_transaction():
            context.run_migrations()
        return

    engine = database_engine()
    try:
        with engine.connect() as connection:
            context.configure(connection=connection, target_metadata=metadata)
            with context.begin_transaction():
                context.run_migrations()
    finally:
        engine.dispose()


run_migrations()
