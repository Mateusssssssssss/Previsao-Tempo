"""Contratos públicos da API de temperatura máxima diária."""

import re
from datetime import date
from typing import Literal
from uuid import UUID

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, FiniteFloat, field_validator


class Health(BaseModel):
    status: Literal["ok"]


class Readiness(BaseModel):
    status: Literal["ready"]


class ErrorDetail(BaseModel):
    detail: str


class ForecastRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target_date: date = Field(description="Data local de amanhã, no formato AAAA-MM-DD.")

    @field_validator("target_date", mode="before")
    @classmethod
    def require_calendar_date(cls, value: object) -> object:
        if isinstance(value, str) and re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
            return value
        if type(value) is date:
            return value
        raise ValueError("Informe uma data local no formato AAAA-MM-DD.")


class ModelInfo(BaseModel):
    name: str
    version: str
    dataset_hash: str
    model_uri: str
    mlflow_run_id: str
    tracking_uri: str
    model_sha256: str
    features: tuple[str, ...]
    target: str
    location: str
    timezone: str
    horizon_days: int
    unit: Literal["°C"] = "°C"


class Forecast(BaseModel):
    prediction_id: UUID
    location: str
    issued_at: AwareDatetime
    target_date: date
    feature_cutoff_at: AwareDatetime
    last_reference_date: date
    horizon_days: int
    temperature_max_c: FiniteFloat
    unit: Literal["°C"] = "°C"
    model_version: str
    feature_snapshot_id: UUID
    snapshot_hash: str
