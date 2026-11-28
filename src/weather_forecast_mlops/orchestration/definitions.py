"""Agenda o treinamento mensal de candidatos com referência ERA5 completa."""

from dataclasses import replace
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

from dagster import (
    Definitions,
    Field,
    MetadataValue,
    OpExecutionContext,
    Output,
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
from weather_forecast_mlops.monitoring.dispatch import github_from_env, notify
from weather_forecast_mlops.monitoring.drift import evaluate_drift, load_drift_config


def month_window(start: date) -> tuple[date, date]:
    if start.day != 1:
        raise ValueError("O mês de avaliação deve começar no dia 1.")
    next_month = (start + timedelta(days=31)).replace(day=1)
    return start, next_month - timedelta(days=1)


def latest_training_month(window_end: date, availability_lag_days: int) -> date:
    """Escolhe o último mês completo que estaria disponível no dia do alerta."""
    available = window_end + timedelta(days=1 - availability_lag_days)
    start, end = month_window(available.replace(day=1))
    if available == end:
        return start
    return (start - timedelta(days=1)).replace(day=1)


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


@op(
    config_schema={
        "window_end": Field(str, description="Último dia da janela, inclusive, em YYYY-MM-DD."),
        "dispatch": Field(bool, default_value=False),
    }
)
def evaluate_data_drift(context: OpExecutionContext) -> Output[str]:
    root = project_root()
    data = load_data_config(root / "configs/data.yaml")
    config = load_drift_config(root / "configs/monitoring.yaml")
    end = date.fromisoformat(context.op_config["window_end"])
    if end >= datetime.now(ZoneInfo(data.timezone)).date():
        raise ValueError("Use uma data alvo completa para encerrar a janela.")

    engine = database_engine(env_file=root / ".env")
    events = []
    try:
        path, summary = evaluate_drift(engine, data, config, end, root / "reports/monitoring")
        context.log.info("Resultado %s. Relatório em %s.", summary["status"], path)
        github = github_from_env() if context.op_config["dispatch"] else None
        if github is not None:
            for version, result in summary["models"].items():
                event = notify(
                    engine,
                    github,
                    location=data.location,
                    version=version,
                    window_end=end,
                    status=result["status"],
                )
                if event is not None:
                    events.append(event)
                    context.log.info("CT acionado no GitHub Actions. Evento %s.", event)
        if summary["status"] == "drift":
            context.log.warning("Drift detectado. Confira o relatório e o estado do disparo.")
    finally:
        engine.dispose()
    return Output(
        str(path),
        metadata={
            "summary": MetadataValue.path(str(path)),
            "status": summary["status"],
            "github_enabled": github is not None,
            "events": MetadataValue.json(events),
        },
    )


@job
def monitor_drift():
    evaluate_data_drift()


@schedule(job=monitor_drift, cron_schedule="0 8 * * *", execution_timezone="America/Maceio")
def daily_data_drift(context: ScheduleEvaluationContext) -> RunRequest:
    end = (context.scheduled_execution_time.date() - timedelta(days=1)).isoformat()
    return RunRequest(
        run_key=end,
        run_config={
            "ops": {"evaluate_data_drift": {"config": {"window_end": end, "dispatch": True}}}
        },
    )


defs = Definitions(
    jobs=[continuous_training, monitor_drift], schedules=[monthly_candidate, daily_data_drift]
)
