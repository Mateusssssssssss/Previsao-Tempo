"""Comandos para carregar o histórico e rodar o experimento inicial."""

import argparse
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from requests import RequestException

from weather_forecast_mlops.config import database_engine, load_data_config, load_train_config
from weather_forecast_mlops.data.open_meteo import weather_session
from weather_forecast_mlops.data.storage import incremental_start, ingest_window, load_history


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-config", type=Path, default=Path("configs/data.yaml"))
    commands = parser.add_subparsers(dest="command", required=True)
    backfill = commands.add_parser("backfill", help="Carrega um intervalo fechado de datas.")
    backfill.add_argument("--start", type=date.fromisoformat)
    backfill.add_argument("--end", type=date.fromisoformat)
    commands.add_parser("incremental", help="Atualiza datas disponíveis e revisões recentes.")
    training = commands.add_parser("train", help="Roda a avaliação retrospectiva dos candidatos.")
    training.add_argument("--train-config", type=Path, default=Path("configs/train.yaml"))
    training.add_argument("--output", type=Path, default=Path("reports/metrics"))
    candidate = commands.add_parser("candidate", help="Train and track a candidate model.")
    candidate.add_argument("--model-dir", type=Path, default=Path("artifacts/model"))
    approve = commands.add_parser("approve", help="Manually approve a candidate.")
    approve.add_argument("--model-dir", type=Path, default=Path("artifacts/model"))
    predict = commands.add_parser("predict", help="Record the next-day forecast.")
    predict.add_argument("--model-dir", type=Path, default=Path("artifacts/model"))
    commands.add_parser("reconcile", help="Record available ERA5 references.")
    commands.add_parser("metrics", help="Report production errors.")
    args = parser.parse_args()
    try:
        data = load_data_config(args.data_config)
        engine = database_engine()
        try:
            if args.command == "approve":
                from weather_forecast_mlops.modeling.production import approve_candidate
                print(approve_candidate(args.model_dir))
                return
            if args.command == "candidate":
                from weather_forecast_mlops.modeling.production import publish_candidate
                history = load_history(engine, data)
                result = publish_candidate(history, data, load_train_config(Path("configs/train.yaml")),
                                           Path("reports/metrics"), args.model_dir)
                print(result)
                return
            if args.command in ("predict", "reconcile", "metrics"):
                from weather_forecast_mlops.operations import issue_forecast, reconcile, production_metrics
                if args.command == "predict":
                    print(issue_forecast(engine, data, args.model_dir))
                elif args.command == "reconcile":
                    print(f"Reconciled: {reconcile(engine, data)}")
                else:
                    print(production_metrics(engine, data.location))
                return
            if args.command == "train":
                from weather_forecast_mlops.modeling.train import run_experiment

                history = load_history(engine, data)
                print(
                    run_experiment(
                        history, data, load_train_config(args.train_config), args.output
                    )
                )
                return
            today = datetime.now(ZoneInfo(data.timezone)).date()
            available = today - timedelta(days=data.availability_lag_days)
            if args.command == "backfill":
                start, end = args.start or data.history_start, args.end or data.history_end
            else:
                end = available
                start = incremental_start(engine, data, end)
            if start > end or end > available:
                raise ValueError(
                    f"Janela inválida. Última data prevista para consulta: {available}."
                )
            with weather_session() as session:
                while start <= end:
                    batch_end = min(start + timedelta(days=365), end)
                    count = ingest_window(engine, session, data, start, batch_end)
                    print(f"{start} a {batch_end}: {count} registros validados", flush=True)
                    start = batch_end + timedelta(days=1)
        finally:
            engine.dispose()
    except (OSError, ValueError, RuntimeError, RequestException) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
