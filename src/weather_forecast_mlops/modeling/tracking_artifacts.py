"""Publica o experimento congelado e verifica a inferência do artefato MLflow."""

import json
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from weather_forecast_mlops.config import DataConfig
from weather_forecast_mlops.features import FEATURES, TARGET
from weather_forecast_mlops.modeling.artifact import load_model, model_library_versions

_SCORES = ("mae_c", "rmse_c", "bias_c")


@dataclass(frozen=True)
class Selection:
    directory: Path
    manifest: dict
    pipeline: Pipeline
    metrics: pd.DataFrame


def load_selection(directory: Path, data_config: DataConfig) -> Selection:
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("model_file") != "model.joblib" or not manifest.get("model_sha256"):
        raise ValueError("O experimento precisa conter um pacote de modelo com SHA-256.")
    artifact = load_model(directory / "model.joblib", manifest["model_sha256"], data_config)
    if (
        artifact.name != manifest["selected_candidate"]
        or artifact.dataset_hash != manifest["dataset_sha256"]
        or tuple(manifest["features"]) != FEATURES
        or manifest["target"] != TARGET
    ):
        raise ValueError("O modelo selecionado, os dados ou o schema divergem do manifesto.")

    metrics = pd.read_csv(directory / "metrics.csv")
    cv = metrics.loc[metrics.period == "cv"]
    test = metrics.loc[metrics.period == "test"]
    candidates = set(manifest["models"])
    baselines = set(manifest["baselines"])
    folds = range(1, manifest["train_config"]["folds"] + 1)
    expected_cv = {(name, fold) for name in candidates | baselines for fold in folds}
    if (
        set(metrics.period) != {"cv", "test"}
        or set(zip(cv.model, cv.fold, strict=True)) != expected_cv
        or len(cv) != len(expected_cv)
        or set(test.model) != {artifact.name, *baselines}
        or test.model.duplicated().any()
        or not np.isfinite(metrics[list(_SCORES) + ["n"]]).all().all()
        or (metrics.n <= 0).any()
    ):
        raise ValueError("As métricas não cobrem os folds, baselines e teste do experimento.")
    means = cv.groupby("model").mae_c.mean()
    if (
        "automl" in manifest
        or manifest["selection"]
        == "lowest mean cross-validation MAE in °C among trained candidates"
    ) and min(candidates, key=lambda name: (means[name], name)) != artifact.name:
        raise ValueError("O menor MAE médio de validação diverge da seleção no manifesto.")
    return Selection(directory, manifest, artifact.pipeline, metrics)


def _input_example() -> pd.DataFrame:
    # Exemplos sintéticos de entrada, independentes das observações usadas na avaliação.
    return pd.DataFrame(
        [[30.0, 29.0, 29.5, 23.0, 0.0, 0.0, 1.0], [27.0, 28.0, 27.5, 21.0, 17.0, 1.0, 0.0]],
        columns=FEATURES,
    )


def log_selection(selection: Selection) -> None:
    import mlflow
    import mlflow.sklearn
    from mlflow.models import infer_signature

    if mlflow.active_run() is None:
        raise RuntimeError("Inicie um run MLflow antes de registrar o experimento.")
    manifest = selection.manifest
    train, data = manifest["train_config"], manifest["data_config"]
    params = {
        key: manifest[key]
        for key in (
            "dataset_sha256",
            "model_sha256",
            "python",
            "model_train_start",
            "model_train_end",
            "selected_candidate",
            "target",
            "selection",
            "gap_days",
        )
    }
    params.update({key: train[key] for key in ("seed", "folds", "validation_days", "test_start")})
    params.update(
        {
            key: data[key]
            for key in (
                "location",
                "timezone",
                "product",
                "horizon_days",
                "issue_time",
                "availability_lag_days",
                "endpoint",
            )
        }
    )
    if manifest.get("git_sha"):
        params["git_sha"] = manifest["git_sha"]
    params["features"] = json.dumps(manifest["features"])
    for model, hyperparameters in manifest.get("best_params_by_model", train["models"]).items():
        params.update({f"{model}.{key}": value for key, value in hyperparameters.items()})
    params.update(
        {f"training_version.{key}": value for key, value in manifest["versions"].items()}
    )
    mlflow.log_params(params)

    cv = selection.metrics.loc[selection.metrics.period == "cv"]
    for fold, rows in cv.groupby("fold"):
        mlflow.log_metrics(
            {
                f"cv.{row.model}.{key}": float(getattr(row, key))
                for row in rows.itertuples()
                for key in (*_SCORES, "n")
            },
            step=int(fold),
        )
    summary = {}
    for model, rows in cv.groupby("model"):
        for key in _SCORES:
            summary[f"cv_mean.{model}.{key}"] = float(rows[key].mean())
            summary[f"cv_std.{model}.{key}"] = float(rows[key].std())
    for row in selection.metrics.loc[selection.metrics.period == "test"].itertuples():
        for key in (*_SCORES, "n"):
            summary[f"test.{row.model}.{key}"] = float(getattr(row, key))
    mlflow.log_metrics(summary)

    for filename in ("metrics.csv", "manifest.json", "model.joblib"):
        mlflow.log_artifact(str(selection.directory / filename), artifact_path="evaluation")
    if "automl" in manifest:
        trials = selection.directory / "search_trials.csv"
        mlflow.log_artifact(str(trials), artifact_path="evaluation")
    figures = selection.directory.parent.parent / "figures" / selection.directory.name
    for plot in sorted(figures.glob("*.png")):
        mlflow.log_artifact(str(plot), artifact_path="figures")

    example = _input_example()
    dependencies = {**model_library_versions(), "cloudpickle": version("cloudpickle")}
    mlflow.sklearn.log_model(
        selection.pipeline,
        artifact_path="model",
        signature=infer_signature(example, selection.pipeline.predict(example)),
        input_example=example,
        pip_requirements=[f"{package}=={value}" for package, value in dependencies.items()],
    )


def verify_predictions(selection: Selection, model_uri: str) -> None:
    import mlflow.pyfunc

    example = _input_example()
    reloaded = mlflow.pyfunc.load_model(model_uri)
    np.testing.assert_array_equal(reloaded.predict(example), selection.pipeline.predict(example))
