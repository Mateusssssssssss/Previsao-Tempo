from datetime import date, datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from dagster import build_schedule_context

from weather_forecast_mlops.monitoring.drift import WEATHER_FEATURES, DriftConfig, _assess
from weather_forecast_mlops.orchestration.definitions import (
    daily_data_drift,
    latest_training_month,
)


def test_evidently_detects_shift_and_leaves_small_samples_inconclusive(tmp_path):
    dates = pd.date_range("2026-07-01", periods=25)
    temperatures = np.linspace(24, 30, len(dates))
    initial = pd.DataFrame({feature: temperatures for feature in WEATHER_FEATURES})
    reference = pd.concat(
        [initial.set_axis(dates - pd.DateOffset(years=years)) for years in range(2, 5)]
    )
    config = DriftConfig(30, 20, 60, date(2022, 1, 1), date(2024, 12, 31), 0.3, 0.4)
    normal = pd.DataFrame({"target_date": dates, "features": initial.to_dict("records")})
    shifted = initial.copy()
    shifted.loc[:, list(WEATHER_FEATURES[:2])] += 6
    changed = normal.assign(features=shifted.to_dict("records"))
    incomplete = normal.iloc[:10]

    assert _assess(normal, reference, config, tmp_path / "normal.html")["status"] == "ok"
    result = _assess(changed, reference, config, tmp_path / "drift.html")
    assert result["status"] == "drift"
    assert result["drifted_count"] == 2
    assert (tmp_path / "drift.html").is_file()
    assert (tmp_path / "drift.json").is_file()
    result = _assess(incomplete, reference, config, tmp_path / "small.html")
    assert result["status"] == "insufficient_data"
    assert not (tmp_path / "small.html").exists()


def test_drift_schedule_uses_yesterday_and_requests_dispatch():
    context = build_schedule_context(
        scheduled_execution_time=datetime(2026, 12, 1, 8, tzinfo=ZoneInfo("America/Maceio"))
    )
    request = daily_data_drift(context)
    assert request.run_key == "2026-11-30"
    assert request.run_config["ops"]["evaluate_data_drift"]["config"] == {
        "window_end": "2026-11-30",
        "dispatch": True,
    }
    assert latest_training_month(date(2026, 11, 30), 6) == date(2026, 10, 1)
    assert latest_training_month(date(2026, 12, 5), 6) == date(2026, 11, 1)
