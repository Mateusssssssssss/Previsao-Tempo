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


@dataclass(frozen=True)
class DataConfig:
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
        ZoneInfo(self.timezone)
        if not (-90 <= self.latitude <= 90 and -180 <= self.longitude <= 180):
            raise ValueError("Coordenadas inválidas.")
        if self.horizon_days != 1 or not 1 <= self.availability_lag_days < 13:
            raise ValueError("Use horizonte de um dia e atraso de 1 a 12 dias.")
        if self.history_start > self.history_end or self.refresh_days < 1:
            raise ValueError("Período histórico ou janela incremental inválida.")


@dataclass(frozen=True)
class TrainConfig:
    test_start: date
    folds: int
    validation_days: int
    seed: int
    models: dict[str, dict[str, Any]]

    def __post_init__(self) -> None:
        if self.folds < 2 or self.validation_days < 1:
            raise ValueError("Configure pelo menos dois folds temporais com janela positiva.")
        if set(self.models) != {"xgboost", "random_forest"}:
            raise ValueError("Configure exatamente XGBoost e Random Forest.")


def load_data_config(path: Path) -> DataConfig:
    values = yaml.safe_load(path.read_text(encoding="utf-8"))
    values["issue_time"] = time.fromisoformat(values["issue_time"])
    return DataConfig(**values)


def load_train_config(path: Path) -> TrainConfig:
    return TrainConfig(**yaml.safe_load(path.read_text(encoding="utf-8")))


def database_engine() -> Engine:
    load_dotenv(Path.cwd() / ".env")
    url = os.getenv("DATABASE_URL")
    if not url:
        raise RuntimeError("Defina DATABASE_URL no ambiente ou no arquivo .env.")
    return create_engine(url, pool_pre_ping=True, hide_parameters=True)
