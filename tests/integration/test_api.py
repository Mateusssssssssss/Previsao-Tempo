from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from uuid import UUID, uuid4

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sqlalchemy import func, select
from sqlalchemy.exc import DBAPIError

from weather_forecast_mlops.api import main
from weather_forecast_mlops.data.forecasts import feature_snapshots, model_predictions
from weather_forecast_mlops.data.open_meteo import SOURCE
from weather_forecast_mlops.data.storage import observations, runs
from weather_forecast_mlops.features import FEATURES, TARGET, build_examples
from weather_forecast_mlops.modeling.artifact import save_model

ISSUED = datetime(2026, 1, 20, 15, 30, tzinfo=UTC)
CUTOFF = datetime(2026, 1, 20, 12, tzinfo=UTC)
TARGET_DAY = date(2026, 1, 21)


@pytest.fixture
def model(tmp_path, monkeypatch, data_config):
    index = pd.date_range("2025-12-01", periods=52)
    maximum = np.arange(len(index)) / 10 + 26
    history = pd.DataFrame(
        {TARGET: maximum, "temperature_2m_min": maximum - 5, "precipitation_sum": 1.0},
        index=index,
    )
    examples = build_examples(history, data_config)
    train = examples.iloc[:15]
    pipeline = Pipeline([("regressor", RandomForestRegressor(n_estimators=4, random_state=42))])
    pipeline.fit(train.loc[:, FEATURES], train[TARGET])
    path = tmp_path / "model.joblib"
    version = save_model(
        path, pipeline, "random_forest", sha256(train.to_csv().encode()).hexdigest(), data_config
    )
    monkeypatch.setenv("MODEL_PATH", str(path))
    monkeypatch.setenv("MODEL_VERSION", version)
    monkeypatch.setenv(
        "WEATHER_DATA_CONFIG", str(Path(__file__).resolve().parents[2] / "configs" / "data.yaml")
    )
    return history, pipeline, version


@pytest.fixture
def client(postgres, model):
    app = main.create_app()
    app.dependency_overrides[main.current_time] = lambda: ISSUED
    with TestClient(app) as http:
        yield http


@pytest.fixture
def reference(postgres, model, data_config):
    history, _, _ = model
    latest = TARGET_DAY - timedelta(
        days=data_config.availability_lag_days + data_config.horizon_days
    )
    sample = history.loc[str(latest - timedelta(days=7)) : str(latest)]
    collected = CUTOFF - timedelta(minutes=5)
    run_id = uuid4()
    with postgres.begin() as conn:
        conn.execute(
            runs.insert().values(
                id=run_id,
                request_key="0" * 64,
                endpoint=data_config.endpoint,
                parameters={},
                started_at=collected - timedelta(seconds=3),
                finished_at=collected,
                status="completed",
            )
        )
        conn.execute(
            observations.insert(),
            [
                {
                    **row.to_dict(),
                    "location": data_config.location,
                    "source": SOURCE,
                    "product": data_config.product,
                    "valid_on": day.date(),
                    "latitude": data_config.latitude,
                    "longitude": data_config.longitude,
                    "timezone": data_config.timezone,
                    "ingestion_run_id": run_id,
                    "last_checked_at": collected,
                    "last_changed_at": collected,
                    "revision": 1,
                }
                for day, row in sample.iterrows()
            ],
        )
    return latest


def test_issue_retry_and_read_frozen_forecast(client, reference, model, postgres, data_config):
    history, pipeline, version = model
    body = {"target_date": TARGET_DAY.isoformat()}
    assert client.get("/ready").json() == {"status": "ready"}
    info = client.get("/v1/model").json()
    assert info["version"] == version
    assert info["features"] == list(FEATURES)
    assert client.get("/v1/forecasts", params=body).json() == []
    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = pool.map(lambda _: client.post("/v1/forecasts", json=body), range(2))
    assert sorted([first.status_code, second.status_code]) == [200, 201]
    issued = first.json()
    assert second.json() == issued
    assert issued["target_date"] == TARGET_DAY.isoformat()
    assert issued["location"] == data_config.location
    assert issued["horizon_days"] == data_config.horizon_days
    assert issued["unit"] == "°C"
    assert issued["model_version"] == version
    assert datetime.fromisoformat(issued["feature_cutoff_at"]) == CUTOFF
    assert datetime.fromisoformat(issued["issued_at"]) == ISSUED
    assert issued["last_reference_date"] == reference.isoformat()
    expected = build_examples(history, data_config).loc[[pd.Timestamp(TARGET_DAY)], FEATURES]
    assert issued["temperature_max_c"] == pytest.approx(pipeline.predict(expected)[0])
    with postgres.begin() as conn:
        snapshot = conn.execute(select(feature_snapshots)).one()
        assert snapshot.id == UUID(issued["feature_snapshot_id"])
        assert snapshot.snapshot_hash == issued["snapshot_hash"]
        assert snapshot.features == pytest.approx(expected.iloc[0].to_dict())
        assert conn.scalar(select(func.count(model_predictions.c.id))) == 1
        conn.execute(observations.update().values(last_changed_at=ISSUED))

    assert client.post("/v1/forecasts", json=body).json() == issued
    assert client.get(first.headers["Location"]).json() == issued
    assert client.get("/v1/forecasts", params=body).json() == [issued]
    with pytest.raises(DBAPIError, match="imutável"), postgres.begin() as conn:
        conn.execute(model_predictions.update().values(temperature_max_c=35))


def test_refuses_late_references_and_out_of_window_requests(client, reference, postgres):
    body = {"target_date": TARGET_DAY.isoformat()}
    with postgres.begin() as conn:
        conn.execute(runs.update().values(finished_at=CUTOFF + timedelta(seconds=1)))
    assert client.post("/v1/forecasts", json=body).status_code == 409
    with postgres.begin() as conn:
        conn.execute(runs.update().values(finished_at=CUTOFF))
        conn.execute(
            observations.update()
            .where(observations.c.valid_on == reference)
            .values(last_changed_at=CUTOFF + timedelta(seconds=1))
        )
    assert client.post("/v1/forecasts", json=body).status_code == 409
    with postgres.begin() as conn:
        conn.execute(observations.update().values(last_changed_at=CUTOFF))
    client.app.dependency_overrides[main.current_time] = lambda: CUTOFF - timedelta(seconds=1)
    assert client.post("/v1/forecasts", json=body).status_code == 409
    client.app.dependency_overrides[main.current_time] = lambda: ISSUED
    assert client.post("/v1/forecasts", json={"target_date": "2026-01-22"}).status_code == 409
    with postgres.connect() as conn:
        assert conn.scalar(select(func.count(feature_snapshots.c.id))) == 0


def test_validates_dates_identifiers_and_request_fields(client):
    assert client.get("/v1/forecasts/invalid").status_code == 422
    assert client.get(f"/v1/forecasts/{uuid4()}").status_code == 404
    assert client.get("/v1/forecasts").status_code == 422
    for payload in (
        {"target_date": 20260121},
        {"target_date": "2026-01-21T00:00:00"},
        {"target_date": TARGET_DAY.isoformat(), "temperature_max_c": 32},
    ):
        assert client.post("/v1/forecasts", json=payload).status_code == 422


def test_wrong_model_version_preserves_reads(postgres, model, monkeypatch):
    monkeypatch.setenv("MODEL_VERSION", "0" * 64)
    with TestClient(main.create_app()) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 503
        assert client.get("/v1/model").status_code == 503
        assert (
            client.post("/v1/forecasts", json={"target_date": TARGET_DAY.isoformat()}).status_code
            == 503
        )
        assert (
            client.get("/v1/forecasts", params={"target_date": TARGET_DAY.isoformat()}).json()
            == []
        )
