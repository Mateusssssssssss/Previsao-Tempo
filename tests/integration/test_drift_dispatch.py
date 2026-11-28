from datetime import date
from unittest.mock import Mock

import pytest

from weather_forecast_mlops.data.forecasts import model_versions
from weather_forecast_mlops.monitoring.dispatch import notify


def test_dispatch_retries_with_same_event_and_suppresses_repeated_drift(postgres):
    version = "a" * 64
    with postgres.begin() as connection:
        connection.execute(
            model_versions.insert().values(version=version, name="ridge", dataset_hash="b" * 64)
        )
    github = Mock()
    github.start.side_effect = [RuntimeError("timeout"), None, None]
    model = {"location": "aracaju-se-br", "version": version}
    with pytest.raises(RuntimeError, match="timeout"):
        notify(postgres, github, window_end=date(2026, 11, 1), status="drift", **model)
    event = notify(postgres, github, window_end=date(2026, 11, 2), status="drift", **model)
    assert github.start.call_args_list[0] == github.start.call_args_list[1]
    assert github.start.call_args.args == (event, version, date(2026, 11, 1))

    assert notify(postgres, github, window_end=date(2026, 11, 3), status="drift", **model) is None
    assert notify(postgres, github, window_end=date(2026, 11, 4), status="ok", **model) is None
    assert notify(postgres, github, window_end=date(2026, 11, 3), status="drift", **model) is None
    next_event = notify(postgres, github, window_end=date(2026, 11, 5), status="drift", **model)
    assert next_event != event
    assert github.start.call_count == 3
