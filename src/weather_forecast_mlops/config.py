"""Configuração versionada e conexão por ambiente."""

import os
from dataclasses import dataclass
from datetime import date, time
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import yaml
from dotenv import load_dotenv
from sqlalchemy import Engine, create_engine
from sqlalchemy.engine import make_url


@dataclass(frozen=True)
class DataConfig:
    """Agrupa a origem do histórico, a localização e as regras de horário da previsão."""

    location: str
    latitude: float
    longitude: float
    timezone: str
    endpoint: str
    product: str
    history_start: date
    history_end: date
    issue_time: time
    horizon_days: int
    availability_lag_days: int
    refresh_days: int

    def __post_init__(self) -> None:
        """Valida fuso, coordenadas, datas e limites do horizonte e do atraso de publicação."""
        ZoneInfo(self.timezone)
        if not (-90 <= self.latitude <= 90 and -180 <= self.longitude <= 180):
            raise ValueError("Coordenadas inválidas.")
        if self.horizon_days != 1 or not 1 <= self.availability_lag_days < 13:
            raise ValueError("Use horizonte de um dia e atraso de 1 a 12 dias.")
        if self.history_start > self.history_end or self.refresh_days < 1:
            raise ValueError("Período histórico ou janela incremental inválida.")


@dataclass(frozen=True)
class TrainConfig:
    """Define o corte do teste, as janelas temporais e os parâmetros dos regressores."""

    test_start: date
    folds: int
    validation_days: int
    seed: int
    models: dict[str, dict[str, Any]]

    def __post_init__(self) -> None:
        """Exige pelo menos duas janelas válidas e uma receita para cada regressor comparado."""
        if self.folds < 2 or self.validation_days < 1:
            raise ValueError("Configure pelo menos dois folds temporais com janela positiva.")
        if set(self.models) != {"xgboost", "random_forest"}:
            raise ValueError("Configure exatamente XGBoost e Random Forest.")


def load_data_config(path: Path) -> DataConfig:
    """Lê o YAML de dados, converte o horário ISO e retorna a configuração validada."""
    values = yaml.safe_load(path.read_text(encoding="utf-8"))
    values["issue_time"] = time.fromisoformat(values["issue_time"])
    return DataConfig(**values)


def load_train_config(path: Path) -> TrainConfig:
    """Lê o YAML de treino e valida os campos ao construir a configuração."""
    return TrainConfig(**yaml.safe_load(path.read_text(encoding="utf-8")))


def project_root() -> Path:
    """Encontra o checkout a partir do diretório de trabalho do kernel."""
    current = Path.cwd()
    for directory in (current, *current.parents):
        if (directory / "pyproject.toml").is_file() and (
            directory / "configs/data.yaml"
        ).is_file():
            return directory
    raise FileNotFoundError("Abra o notebook dentro do repositório Previsao-Tempo.")


def database_engine(
    *, env_file: Path | None = None, request_timeout_seconds: int | None = None
) -> Engine:
    """Cria o pool PostgreSQL usando DATABASE_URL e aplica timeouts opcionais.

    As variáveis do processo prevalecem sobre o .env. Quando há timeout de
    requisição, limita a espera por uma conexão e a duração de cada instrução SQL.
    """
    load_dotenv(env_file if env_file is not None else Path.cwd() / ".env")
    url = os.getenv("DATABASE_URL")
    if not url:
        raise RuntimeError("Defina DATABASE_URL no ambiente ou no arquivo .env.")
    options = {}
    if request_timeout_seconds is not None:
        if request_timeout_seconds < 2:
            raise ValueError("O timeout de conexão do PostgreSQL deve ser de pelo menos 2 s.")
        existing_options = make_url(url).normalized_query.get("options", ())
        options["pool_timeout"] = request_timeout_seconds
        options["connect_args"] = {
            "connect_timeout": request_timeout_seconds,
            "options": " ".join(
                (*existing_options, f"-cstatement_timeout={request_timeout_seconds * 1000}")
            ),
        }
    return create_engine(url, pool_pre_ping=True, hide_parameters=True, **options)
