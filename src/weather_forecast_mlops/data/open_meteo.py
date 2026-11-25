"""Cliente para as séries diárias da Historical Weather API."""

from dataclasses import dataclass
from datetime import date, timedelta
from math import isfinite
from typing import Any

from requests import Session
from requests.adapters import HTTPAdapter
from urllib3.util import Retry

from weather_forecast_mlops.config import DataConfig

SOURCE = "open-meteo"
UNITS = {"temperature_2m_max": "°C", "temperature_2m_min": "°C", "precipitation_sum": "mm"}


@dataclass(frozen=True)
class Observation:
    """Representa um dia local com máxima e mínima em °C e precipitação acumulada em mm."""

    valid_on: date
    temperature_2m_max: float
    temperature_2m_min: float
    precipitation_sum: float


def request_parameters(config: DataConfig, start: date, end: date) -> dict[str, str | float]:
    """Monta os parâmetros da API histórica para a região, o produto e o intervalo inclusivo."""
    return {
        "latitude": config.latitude,
        "longitude": config.longitude,
        "timezone": config.timezone,
        "models": config.product,
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "daily": ",".join(UNITS),
        "temperature_unit": "celsius",
        "precipitation_unit": "mm",
    }


def weather_session() -> Session:
    """Cria uma sessão HTTP que repete GET após respostas transitórias, com espera crescente."""
    session = Session()
    retry = Retry(
        total=3,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods={"GET"},
        backoff_factor=0.5,
        backoff_jitter=0.25,
    )
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


def parse_daily(payload: Any, config: DataConfig, start: date, end: date) -> list[Observation]:
    """Transforma o JSON da Open-Meteo em observações diárias validadas.

    Confere fuso, unidades, continuidade e quantidade de valores. Rejeita dias
    com valores ausentes, não finitos ou fora dos limites aceitos.
    """
    if not isinstance(payload, dict) or payload.get("timezone") != config.timezone:
        raise ValueError("A resposta da Open-Meteo não contém o fuso solicitado.")
    units, daily = payload.get("daily_units"), payload.get("daily")
    if not isinstance(units, dict) or any(units.get(key) != unit for key, unit in UNITS.items()):
        raise ValueError("Unidades meteorológicas inesperadas na resposta.")
    expected = [(start + timedelta(days=i)).isoformat() for i in range((end - start).days + 1)]
    if not isinstance(daily, dict) or daily.get("time") != expected:
        raise ValueError("A resposta contém datas faltantes, fora de ordem ou duplicadas.")
    if any(
        not isinstance(daily.get(key), list) or len(daily[key]) != len(expected) for key in UNITS
    ):
        raise ValueError("A resposta contém séries meteorológicas incompletas.")

    rows = []
    for index, day in enumerate(expected):
        maximum, minimum, rain = (daily[key][index] for key in UNITS)
        if any(
            type(value) not in (int, float) or not isfinite(value)
            for value in (maximum, minimum, rain)
        ):
            raise ValueError(f"Valor ausente ou não numérico em {day}.")
        if not -90 <= minimum <= maximum <= 65 or not 0 <= rain <= 2000:
            raise ValueError(f"Valores meteorológicos fora da faixa plausível em {day}.")
        rows.append(
            Observation(date.fromisoformat(day), float(maximum), float(minimum), float(rain))
        )
    return rows


def fetch_daily(session: Session, config: DataConfig, start: date, end: date) -> list[Observation]:
    """Consulta o endpoint com timeouts e devolve o lote somente após validar a resposta."""
    response = session.get(
        config.endpoint, params=request_parameters(config, start, end), timeout=(5, 45)
    )
    response.raise_for_status()
    return parse_daily(response.json(), config, start, end)
