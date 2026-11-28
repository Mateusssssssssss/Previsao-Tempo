import json
from datetime import date

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from mlflow import MlflowClient

from weather_forecast_mlops.api.main import create_app
from weather_forecast_mlops.config import TrainConfig
from weather_forecast_mlops.features import FEATURES, TARGET, build_examples
from weather_forecast_mlops.modeling.artifact import load_model
from weather_forecast_mlops.modeling.tracking_artifacts import load_selection
from weather_forecast_mlops.modeling.train import run_experiment
from weather_forecast_mlops.tracking import load_registered_model


@pytest.fixture
def series():
    """Gera uma série diária sintética com histórico suficiente para os baselines."""
    days = pd.date_range("2020-01-01", periods=550)
    maximum = 28 + np.sin(np.arange(len(days)) / 9)
    return pd.DataFrame(
        {TARGET: maximum, "temperature_2m_min": maximum - 5, "precipitation_sum": 1.0},
        index=days,
    )


def test_future_values_cannot_change_inputs(series, data_config):
    """Demonstra que alterar dados posteriores ao corte preserva as features da previsão."""
    date_to_predict = pd.Timestamp("2020-03-01")
    original = build_examples(series, data_config).loc[date_to_predict]
    cutoff_day = original["last_reference_date"]
    assert cutoff_day == date_to_predict - pd.Timedelta(days=7)
    assert original["issued_at"] == pd.Timestamp("2020-02-29 12:00:00+00:00")
    assert original["max_latest"] == series.loc[cutoff_day, TARGET]
    assert original["max_mean_7d"] == pytest.approx(
        series.loc[cutoff_day - pd.Timedelta(days=6) : cutoff_day, TARGET].mean()
    )
    series.loc[series.index > cutoff_day, :] += 100
    changed = build_examples(series, data_config).loc[date_to_predict]
    pd.testing.assert_series_equal(original[list(FEATURES)], changed[list(FEATURES)])
    assert original[TARGET] != changed[TARGET]


def test_missing_days_raise_instead_of_shifting_across_gap(series, data_config):
    """Confere que a construção das features rejeita datas faltantes."""
    with pytest.raises(ValueError, match="série diária contínua"):
        build_examples(series.drop(series.index[8]), data_config)


def test_automl_selection_ignores_future_targets_and_exports_the_winner(
    series, data_config, tmp_path
):
    config = TrainConfig(
        test_start=date(2021, 5, 1),
        folds=3,
        validation_days=14,
        seed=42,
        models={"ridge": {"alpha": 1.0}, "random_forest": {"n_estimators": 4}},
        search_spaces={"ridge": {"alpha": [0.1, 10.0]}, "random_forest": {"max_depth": [2, 4]}},
        search_iterations=2,
    )
    original = run_experiment(series, data_config, config, tmp_path)
    shifted = series.copy()
    shifted.loc[str(config.test_start) :, TARGET] += 10
    repeated = run_experiment(shifted, data_config, config, tmp_path)

    manifests = [
        json.loads((run / "manifest.json").read_text(encoding="utf-8"))
        for run in (original, repeated)
    ]
    trials = pd.read_csv(original / "search_trials.csv")
    pd.testing.assert_frame_equal(trials, pd.read_csv(repeated / "search_trials.csv"))
    assert len(trials) == 6
    assert all(manifest["selected_candidate"] == trials.iloc[0].model for manifest in manifests)
    assert all(
        manifest["selected_params"] == json.loads(trials.iloc[0].params) for manifest in manifests
    )
    selection = load_selection(original, data_config)
    cv = selection.metrics.loc[selection.metrics.period.eq("cv")]
    assert (pd.to_datetime(cv.start) - pd.to_datetime(cv.train_end) == pd.Timedelta(days=7)).all()
    saved = pd.read_csv(original / "predictions.csv")
    test = saved[saved.period.eq("test") & saved.model.eq(manifests[0]["selected_candidate"])]
    examples = build_examples(series, data_config)
    np.testing.assert_allclose(
        selection.pipeline.predict(examples.loc[pd.to_datetime(test.target_date), FEATURES]),
        test.predicted_c,
    )


def test_xgboost_is_registered_and_served(
    series, data_config, tmp_path, local_registry, monkeypatch
):
    """Confere o XGBoost no teste reservado e a equivalência após carregar a versão registrada."""
    config = TrainConfig(
        test_start=date(2021, 5, 1),
        folds=3,
        validation_days=14,
        seed=42,
        models={"xgboost": {"n_estimators": 4}, "random_forest": {"n_estimators": 4}},
    )
    output = run_experiment(series, data_config, config, tmp_path)
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    metrics = pd.read_csv(output / "metrics.csv", parse_dates=["start", "end", "train_end"])
    cv, test = metrics[metrics.period == "cv"], metrics[metrics.period == "test"]
    assert set(cv.model) == {"xgboost", "random_forest", "persistence", "seasonal_naive"}
    assert set(test.model) == {manifest["selected_candidate"], "persistence", "seasonal_naive"}
    assert manifest["selected_candidate"] == "xgboost"
    first_fold = cv.loc[(cv.fold == 1) & cv.model.isin(manifest["baselines"]), "mae_c"]
    assert first_fold.nunique() == 2
    assert cv.end.max() < test.start.min()
    assert (metrics.start - metrics.train_end == pd.Timedelta(days=7)).all()

    artifact = load_model(output / manifest["model_file"], manifest["model_sha256"], data_config)
    saved = pd.read_csv(output / "predictions.csv", parse_dates=["target_date"])
    frozen = saved[(saved.period == "test") & (saved.model == artifact.name)]
    examples = build_examples(series, data_config)
    predictions = artifact.pipeline.predict(examples.loc[frozen.target_date, FEATURES])
    assert artifact.dataset_hash == manifest["dataset_sha256"]
    np.testing.assert_allclose(predictions, frozen.predicted_c, rtol=1e-7)

    selection = load_selection(output, data_config)
    assert selection.manifest["model_sha256"] == artifact.version
    metrics.drop(cv.index[0]).to_csv(output / "metrics.csv", index=False)
    with pytest.raises(ValueError, match="folds"):
        load_selection(output, data_config)

    receipt = json.loads((output / "registry.json").read_text())
    assert receipt["model_uri"] == "models:/aracaju-maxima-xgboost/1"
    monkeypatch.setenv("MLFLOW_MODEL_VERSION", "1")
    # A API só poderá obter o modelo do Registry, mesmo sem o arquivo de treino.
    (output / manifest["model_file"]).unlink()
    registered = load_registered_model(data_config)
    assert registered.mlflow_run_id == receipt["mlflow_run_id"]
    assert registered.model_sha256 == manifest["model_sha256"]
    np.testing.assert_array_equal(
        registered.pipeline.predict(examples.loc[frozen.target_date, FEATURES]), predictions
    )

    with TestClient(create_app()) as client:
        info = client.get("/v1/model")
        assert info.status_code == 200
        assert info.json()["model_uri"] == receipt["model_uri"]
        assert info.json()["version"] == registered.version

    MlflowClient().set_tag(registered.mlflow_run_id, "model_sha256", "0" * 64)
    with pytest.raises(ValueError, match="SHA-256"):
        load_registered_model(data_config)
