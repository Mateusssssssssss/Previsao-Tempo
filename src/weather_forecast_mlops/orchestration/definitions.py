"""Local Dagster orchestration of daily ingestion, issuance, and reconciliation."""
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from dagster import Definitions, job, op, schedule
from weather_forecast_mlops.config import database_engine, load_data_config
from weather_forecast_mlops.data.open_meteo import weather_session
from weather_forecast_mlops.data.storage import incremental_start, ingest_window
from weather_forecast_mlops.operations import issue_forecast, reconcile, production_metrics

@op
def ingest_incremental():
    config = load_data_config(Path("configs/data.yaml"))
    engine = database_engine()
    try:
        today = datetime.now(ZoneInfo(config.timezone)).date()
        end = today - timedelta(days=config.availability_lag_days)
        start = incremental_start(engine, config, end)
        with weather_session() as session:
            while start <= end:
                window_end = min(start + timedelta(days=365), end)
                ingest_window(engine, session, config, start, window_end)
                start = window_end + timedelta(days=1)
    finally:
        engine.dispose()

@op
def issue_prediction(_ingestion_complete):
    config = load_data_config(Path("configs/data.yaml"))
    engine = database_engine()
    try:
        issue_forecast(engine, config, Path("artifacts/model"))
    finally:
        engine.dispose()

@op
def reconcile_and_score(_prediction_complete):
    config = load_data_config(Path("configs/data.yaml"))
    engine = database_engine()
    try:
        reconcile(engine, config)
        return production_metrics(engine, config.location)
    finally:
        engine.dispose()

@job
def daily_weather_job():
    ingestion = ingest_incremental()
    prediction = issue_prediction(ingestion)
    reconcile_and_score(prediction)

@schedule(job=daily_weather_job, cron_schedule="15 9 * * *", execution_timezone="America/Maceio")
def daily_weather_schedule(_context):
    return {}

defs = Definitions(jobs=[daily_weather_job], schedules=[daily_weather_schedule])
