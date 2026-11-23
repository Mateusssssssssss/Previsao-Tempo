from datetime import date, time, timedelta

import pytest

from weather_forecast_mlops.config import DataConfig


@pytest.fixture
def data_config() -> DataConfig:
    return DataConfig(
        location="aracaju-se-br",
        latitude=-10.91,
        longitude=-37.07,
        timezone="America/Maceio",
        endpoint="https://archive-api.open-meteo.com/v1/archive",
        product="era5",
        history_start=date(2020, 1, 1),
        history_end=date(2020, 1, 3),
        issue_time=time(9),
        horizon_days=1,
        availability_lag_days=6,
        refresh_days=14,
    )


@pytest.fixture
def archive_payload(data_config: DataConfig) -> dict:
    return {
        "timezone": data_config.timezone,
        "daily_units": {
            "temperature_2m_max": "°C",
            "temperature_2m_min": "°C",
            "precipitation_sum": "mm",
        },
        "daily": {
            "time": [
                (data_config.history_start + timedelta(days=i)).isoformat() for i in range(3)
            ],
            "temperature_2m_max": [29.6, 28.0, 30.1],
            "temperature_2m_min": [26.5, 24, 25.2],
            "precipitation_sum": [1.3, 12.7, 0],
        },
    }
