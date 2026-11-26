"""Coleta o histórico, treina os candidatos e registra o modelo selecionado."""

import argparse
import json
import os
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from dotenv import load_dotenv
from requests import RequestException

from weather_forecast_mlops.config import database_engine, load_data_config, load_train_config
from weather_forecast_mlops.data.open_meteo import weather_session
from weather_forecast_mlops.data.storage import incremental_start, ingest_window, load_history


def main() -> None:
    """Despacha os comandos de coleta, treino e registro de um pacote já existente.

    A coleta percorre lotes de até 366 dias e respeita o atraso da fonte.
    """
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
    register = commands.add_parser(
        "register-model", help="Importa no MLflow um experimento avaliado e registra o modelo."
    )
    register.add_argument("directory", type=Path, help="Pasta que contém o manifesto e o modelo.")
    register.add_argument("--backend", choices=("local", "dagshub"), help="Destino do tracking.")
    register.add_argument("--name", default="aracaju-temperature-max-next-day")
    registration = commands.add_parser("register", help="Registra um XGBoost já avaliado.")
    registration.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        data = load_data_config(args.data_config)
        if os.name == "nt" and hasattr(sys.stdout, "reconfigure"):
            # O MLflow imprime emojis ao concluir runs, inclusive em pipes Windows.
            sys.stdout.reconfigure(errors="backslashreplace")
        if args.command == "register":
            from weather_forecast_mlops.tracking import register_report

            load_dotenv(Path.cwd() / ".env")
            print(register_report(args.run_dir, data))
            return
        engine = database_engine()
        try:
            if args.command == "register-model":
                from weather_forecast_mlops.tracking import register_selected_model

                backend = args.backend or os.getenv("TRACKING_BACKEND", "local")
                result = register_selected_model(
                    args.directory, data, engine, backend=backend, name=args.name
                )
                print(json.dumps(result, ensure_ascii=False, indent=2))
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
