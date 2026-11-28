"""Agenda o treinamento mensal de candidatos com referência ERA5 completa."""

from dataclasses import replace
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

from dagster import (
    Definitions,
    Field,
    OpExecutionContext,
    RunRequest,
    ScheduleEvaluationContext,
    job,
    op,
    schedule,
)

from weather_forecast_mlops.config import (
    database_engine,
    load_data_config,
    load_train_config,
    project_root,
)
from weather_forecast_mlops.data.open_meteo import weather_session
from weather_forecast_mlops.data.storage import incremental_start, ingest_window, load_history


def month_window(start: date) -> tuple[date, date]:
    if start.day != 1:
        raise ValueError("O mês de avaliação deve começar no dia 1.")
    next_month = (start + timedelta(days=31)).replace(day=1)
    return start, next_month - timedelta(days=1)


@op(config_schema={"holdout_start": Field(str, description="Primeiro dia do mês, YYYY-MM-DD.")})
def train_monthly_candidate(context: OpExecutionContext) -> str:
    from weather_forecast_mlops.modeling.train import run_experiment

    root = project_root()
    start, end = month_window(date.fromisoformat(context.op_config["holdout_start"]))
    data = load_data_config(root / "configs/data.yaml")
    train = load_train_config(root / "configs/automl.yaml")
    if start <= data.history_end:
        raise ValueError("Escolha um mês posterior à avaliação histórica configurada.")
    available = datetime.now(ZoneInfo(data.timezone)).date() - timedelta(
        days=data.availability_lag_days
    )
    if end > available:
        raise ValueError("Aguarde o atraso configurado para que o mês esteja completo na ERA5.")

    data = replace(data, history_end=end)
    train = replace(train, test_start=start)
    engine = database_engine(env_file=root / ".env")
    try:
        next_day = incremental_start(engine, data, end)
        with weather_session() as session:
            while next_day <= end:
                batch_end = min(next_day + timedelta(days=365), end)
                rows = ingest_window(engine, session, data, next_day, batch_end)
                context.log.info("ERA5 %s a %s. %s registros.", next_day, batch_end, rows)
                next_day = batch_end + timedelta(days=1)
        history = load_history(engine, data)
    finally:
        engine.dispose()

    directory = run_experiment(
        history, data, train, root / "reports/metrics", test_previously_evaluated=False
    )
    context.log.info("Candidato de %s a %s disponível para revisão em %s.", start, end, directory)
    return str(directory)


@job
def continuous_training():
    train_monthly_candidate()


@schedule(
    job=continuous_training, cron_schedule="0 10 15 * *", execution_timezone="America/Maceio"
)
def monthly_candidate(context: ScheduleEvaluationContext) -> RunRequest:
    previous_day = context.scheduled_execution_time.date().replace(day=1) - timedelta(days=1)
    start = previous_day.replace(day=1)
    return RunRequest(
        run_key=start.isoformat(),
        run_config={"ops": {"train_monthly_candidate": {"config": {"holdout_start": str(start)}}}},
        tags={"holdout_month": start.strftime("%Y-%m")},
    )


defs = Definitions(jobs=[continuous_training], schedules=[monthly_candidate])
