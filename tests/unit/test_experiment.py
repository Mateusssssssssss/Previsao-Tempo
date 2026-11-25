import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from weather_forecast_mlops.config import TrainConfig
from weather_forecast_mlops.features import FEATURES, TARGET, build_examples
from weather_forecast_mlops.modeling.artifact import load_model
from weather_forecast_mlops.modeling.tracking_artifacts import load_selection
from weather_forecast_mlops.modeling.train import run_experiment


@pytest.fixture
def series():
    days = pd.date_range("2020-01-01", periods=550)
    maximum = 28 + np.sin(np.arange(len(days)) / 9)
    return pd.DataFrame(
        {TARGET: maximum, "temperature_2m_min": maximum - 5, "precipitation_sum": 1.0},
        index=days,
    )


def test_future_values_cannot_change_inputs(series, data_config):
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
    with pytest.raises(ValueError, match="série diária contínua"):
        build_examples(series.drop(series.index[8]), data_config)


def test_only_cv_winner_reaches_future_test(series, data_config, tmp_path):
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
    learned = cv[cv.model.isin(manifest["models"])].groupby("model").mae_c.mean()
    assert learned.idxmin() == manifest["selected_candidate"]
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
