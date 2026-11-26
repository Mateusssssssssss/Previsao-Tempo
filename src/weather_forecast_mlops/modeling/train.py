"""Compara dois regressores e avalia apenas o escolhido no teste futuro."""

import json
import platform
import shutil
import subprocess
from dataclasses import asdict
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from weather_forecast_mlops.config import DataConfig, TrainConfig
from weather_forecast_mlops.features import BASELINES, FEATURES, TARGET, build_examples
from weather_forecast_mlops.modeling.artifact import model_library_versions, save_model
from weather_forecast_mlops.tracking import register_report

ESTIMATORS = {"xgboost": XGBRegressor, "random_forest": RandomForestRegressor}


def _fit(name: str, train: pd.DataFrame, config: TrainConfig) -> Pipeline:
    """Cria e ajusta o pipeline de um candidato com suas features, alvo e parâmetros."""
    estimator = ESTIMATORS[name](random_state=config.seed, n_jobs=1, **config.models[name])
    return Pipeline([("regressor", estimator)]).fit(train.loc[:, FEATURES], train[TARGET])


def _evaluate(
    period: str,
    name: str,
    fold: int | None,
    train: pd.DataFrame,
    actual: pd.DataFrame,
    predicted: np.ndarray | pd.Series,
) -> dict:
    """Calcula MAE, RMSE e viés em °C e registra as datas e o tamanho da amostra.

    O viés é previsão menos referência. Um valor positivo indica superestimação média.
    """
    reference = actual[TARGET]
    return {
        "period": period,
        "model": name,
        "fold": fold,
        "n": len(actual),
        "train_start": train.index[0].date(),
        "train_end": train.index[-1].date(),
        "start": actual.index[0].date(),
        "end": actual.index[-1].date(),
        "mae_c": mean_absolute_error(reference, predicted),
        "rmse_c": root_mean_squared_error(reference, predicted),
        "bias_c": float(np.mean(np.asarray(predicted) - reference.to_numpy())),
    }


def _prediction_rows(
    period: str, name: str, actual: pd.DataFrame, predicted: np.ndarray | pd.Series
) -> pd.DataFrame:
    """Enriquece as previsões diárias com referência, origem temporal e identificação do modelo."""
    return actual[["issued_at", "feature_cutoff_at", "last_reference_date", TARGET]].assign(
        period=period,
        model=name,
        predicted_c=np.asarray(predicted),
    )


def _git_sha() -> str | None:
    """Retorna o SHA do commit local se o Git e o checkout estiverem disponíveis."""
    if shutil.which("git") is None:
        return None
    process = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    return process.stdout.strip() if process.returncode == 0 else None


def run_experiment(
    history: pd.DataFrame, data: DataConfig, config: TrainConfig, output: Path
) -> Path:
    """Compara receitas no passado, avalia o XGBoost no teste reservado e registra o modelo.

    Recebe a série diária e as configurações de dados e treino. Retorna a pasta
    com métricas, previsões, manifesto, pipeline e recibo do MLflow.
    """
    examples = build_examples(history, data)
    test_start = pd.Timestamp(config.test_start)
    test = examples.loc[examples.index >= test_start]
    gap = data.availability_lag_days + data.horizon_days - 1
    # O rótulo mais recente do treino precisa estar disponível na primeira emissão do teste.
    train = examples.loc[examples.index < test_start - pd.Timedelta(days=gap)]
    required = config.folds * config.validation_days + gap
    if test.empty or len(train) <= required:
        raise ValueError(
            "Histórico insuficiente para as janelas de validação e teste configuradas."
        )

    validation = train.iloc[-config.folds * config.validation_days :]
    for period in (validation, test):
        if period[list(BASELINES.values())].isna().any().any():
            raise ValueError("As referências exigem histórico anterior à avaliação.")

    metrics = []
    predictions = []
    # Cada fold amplia o passado disponível e preserva o intervalo até a validação.
    split = TimeSeriesSplit(n_splits=config.folds, test_size=config.validation_days, gap=gap)
    for fold, (past_indices, future_indices) in enumerate(split.split(train), start=1):
        past, future = train.iloc[past_indices], train.iloc[future_indices]
        for name in ESTIMATORS:
            predicted = _fit(name, past, config).predict(future.loc[:, FEATURES])
            metrics.append(_evaluate("cv", name, fold, past, future, predicted))
            predictions.append(_prediction_rows("cv", name, future, predicted))
        for name, feature in BASELINES.items():
            metrics.append(_evaluate("cv", name, fold, past, future, future[feature]))
            predictions.append(_prediction_rows("cv", name, future, future[feature]))

    cv = pd.DataFrame(metrics)
    summary = cv.groupby("model")["mae_c"].agg(["mean", "std"]).sort_values("mean")
    # O XGBoost é a versão escolhida para publicação. O Random Forest segue como comparação.
    champion = "xgboost"
    fitted = _fit(champion, train, config)
    predicted = fitted.predict(test.loc[:, FEATURES])
    metrics.append(_evaluate("test", champion, None, train, test, predicted))
    predictions.append(_prediction_rows("test", champion, test, predicted))
    for name, feature in BASELINES.items():
        metrics.append(_evaluate("test", name, None, train, test, test[feature]))
        predictions.append(_prediction_rows("test", name, test, test[feature]))

    manifest = {
        "evaluated_at": datetime.now(UTC),
        "git_sha": _git_sha(),
        "dataset_sha256": sha256(history.to_csv().encode("utf-8")).hexdigest(),
        "python": platform.python_version(),
        "versions": model_library_versions(),
        "data_config": asdict(data),
        "train_config": asdict(config),
        "gap_days": gap,
        "models": list(ESTIMATORS),
        "baselines": BASELINES,
        "features": FEATURES,
        "target": TARGET,
        "selection": "XGBoost definido para publicação; MAE da validação compara as receitas.",
        "selected_candidate": champion,
        "candidate_beats_both_baselines_cv": bool(
            summary.loc[champion, "mean"] < summary.loc[list(BASELINES), "mean"].min()
        ),
    }
    all_predictions = pd.concat(predictions)
    all_predictions["error_c"] = all_predictions["predicted_c"] - all_predictions[TARGET]
    directory = output / f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    directory.mkdir(parents=True)
    model_path = directory / "model.joblib"
    manifest["model_file"] = model_path.name
    manifest["model_sha256"] = save_model(
        model_path, fitted, champion, manifest["dataset_sha256"], data
    )
    manifest["model_train_start"] = train.index[0].date()
    manifest["model_train_end"] = train.index[-1].date()
    pd.DataFrame(metrics).to_csv(directory / "metrics.csv", index=False)
    all_predictions.to_csv(directory / "predictions.csv")
    (directory / "manifest.json").write_text(
        json.dumps(manifest, default=str, indent=2) + "\n",
        encoding="utf-8",
    )
    # Salva os arquivos antes de publicar para permitir repetir o registro sem retreinar.
    register_report(directory, data)
    return directory
