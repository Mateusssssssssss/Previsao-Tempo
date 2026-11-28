from datetime import date, datetime
from zoneinfo import ZoneInfo

import pytest
from dagster import build_schedule_context

from weather_forecast_mlops.orchestration.definitions import month_window, monthly_candidate


def test_scheduler_uses_previous_closed_month_and_stable_run_key():
    context = build_schedule_context(
        scheduled_execution_time=datetime(2027, 1, 15, 10, tzinfo=ZoneInfo("America/Maceio"))
    )
    request = monthly_candidate(context)
    assert request.run_key == "2026-12-01"
    assert request.run_config["ops"]["train_monthly_candidate"]["config"] == {
        "holdout_start": "2026-12-01"
    }


def test_month_window_includes_leap_day_and_requires_first_day():
    assert month_window(date(2028, 2, 1)) == (date(2028, 2, 1), date(2028, 2, 29))
    with pytest.raises(ValueError, match="dia 1"):
        month_window(date(2028, 2, 15))
