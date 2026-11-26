import json
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import select

from weather_forecast_mlops import tracking
from weather_forecast_mlops.config import TrainConfig
from weather_forecast_mlops.data.forecasts import model_registrations
from weather_forecast_mlops.features import TARGET
from weather_forecast_mlops.modeling.train import run_experiment


def test_register_existing_model_twice(
    postgres, data_config, tmp_path, monkeypatch, local_registry
):
    mlflow = pytest.importorskip("mlflow")
    monkeypatch.setattr(tracking, "project_root", lambda: tmp_path)
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "tempo-sintetico")
    days = pd.date_range("2020-01-01", periods=450)
    maximum = 28 + np.sin(np.arange(len(days)) / 9)
    history = pd.DataFrame(
        {TARGET: maximum, "temperature_2m_min": maximum - 5, "precipitation_sum": 1.0},
        index=days,
    )
    data = replace(data_config, history_start=days[0].date(), history_end=days[-1].date())
    config = TrainConfig(
        test_start=date(2021, 3, 1),
        folds=2,
        validation_days=14,
        seed=42,
        models={"xgboost": {"n_estimators": 3}, "random_forest": {"n_estimators": 3}},
    )
    directory = run_experiment(history, data, config, tmp_path / "reports" / "metrics")
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    old_tracking, old_registry = mlflow.get_tracking_uri(), mlflow.get_registry_uri()
    try:
        first, second = (
            tracking.register_selected_model(
                directory, data, postgres, backend="local", name="max"
            )
            for _ in range(2)
        )
        assert second == first
        assert first["status"] == "READY"
        assert first["model_uri"] == "models:/max/1"
        assert first["model_sha256"] == manifest["model_sha256"]

        client = mlflow.tracking.MlflowClient()
        assert len(client.search_model_versions("name = 'max'")) == 1
        (run,) = client.search_runs([first["experiment_id"]])
        assert run.info.run_id == first["run_id"]
        assert run.info.status == "FINISHED"
        assert run.data.params["dataset_sha256"] == manifest["dataset_sha256"]
        selected = manifest["selected_candidate"]
        metrics = pd.read_csv(directory / "metrics.csv")
        expected_mae = metrics.loc[
            (metrics.model == selected) & (metrics.period == "test"), "mae_c"
        ]
        assert run.data.metrics[f"test.{selected}.mae_c"] == pytest.approx(expected_mae.item())
        folds = client.get_metric_history(first["run_id"], f"cv.{selected}.mae_c")
        assert {metric.step for metric in folds} == {1, 2}

        copied = client.download_artifacts(
            first["run_id"], "evaluation/model.joblib", str(tmp_path)
        )
        assert Path(copied).read_bytes() == (directory / "model.joblib").read_bytes()
        with postgres.connect() as conn:
            registered = conn.execute(select(model_registrations)).one()
        assert registered.tracking_uri == first["tracking_uri"]
        assert registered.model_uri == first["model_uri"]
        assert registered.mlflow_run_id == first["run_id"]
        assert registered.model_version == first["model_sha256"]

        monkeypatch.setenv("MLFLOW_MODEL_NAME", "max")
        monkeypatch.setenv("MLFLOW_MODEL_VERSION", "1")
        monkeypatch.setattr(tracking, "configure_tracking", lambda **kwargs: first["tracking_uri"])
        loaded = tracking.load_registered_model(data)
        assert loaded.model_uri == first["model_uri"]
        assert loaded.mlflow_run_id == first["run_id"]
        assert loaded.model_sha256 == manifest["model_sha256"]
    finally:
        mlflow.set_tracking_uri(old_tracking)
        mlflow.set_registry_uri(old_registry)
