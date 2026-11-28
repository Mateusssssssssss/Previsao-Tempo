"""Compara regressores em janelas cronológicas e reavalia a receita escolhida."""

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
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import ParameterSampler, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from weather_forecast_mlops.config import DataConfig, TrainConfig
from weather_forecast_mlops.features import BASELINES, FEATURES, TARGET, build_examples
from weather_forecast_mlops.modeling.artifact import model_library_versions, save_model
from weather_forecast_mlops.tracking import register_report

ESTIMATORS = {"xgboost": XGBRegressor, "random_forest": RandomForestRegressor}


def _fit(name: str, train: pd.DataFrame, params: dict, seed: int) -> Pipeline:
    """Cria e ajusta o pipeline de um candidato com suas features, alvo e parâmetros."""
    if name == "ridge":
        steps = [("scale", StandardScaler()), ("regressor", Ridge(**params))]
    else:
        estimator = ESTIMATORS[name](random_state=seed, n_jobs=1, **params)
        steps = [("regressor", estimator)]
    return Pipeline(steps).fit(train.loc[:, FEATURES], train[TARGET])


def _recipes(config: TrainConfig, name: str) -> list[dict]:
    reference = config.models[name]
    if name not in config.search_spaces:
        return [reference]
    space = config.search_spaces[name]
    combinations = 1
    for choices in space.values():
        combinations *= len(choices)
    recipes = [reference]
    for sampled in ParameterSampler(
        space, n_iter=min(config.search_iterations, combinations), random_state=config.seed
    ):
        params = {**reference, **sampled}
        if params not in recipes:
            recipes.append(params)
    return recipes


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


def _compare_recipes(
    train: pd.DataFrame, config: TrainConfig, split: TimeSeriesSplit
) -> tuple[list[dict], list[pd.DataFrame], list[dict], dict[str, dict]]:
    metrics, predictions, trials = [], [], []
    best_params = {}
    windows = [(train.iloc[past], train.iloc[future]) for past, future in split.split(train)]

    for name in config.models:
        best_score = float("inf")
        for trial, params in enumerate(_recipes(config, name)):
            fold_metrics, fold_predictions = [], []
            for fold, (past, future) in enumerate(windows, start=1):
                predicted = _fit(name, past, params, config.seed).predict(future.loc[:, FEATURES])
                fold_metrics.append(_evaluate("cv", name, fold, past, future, predicted))
                fold_predictions.append(_prediction_rows("cv", name, future, predicted))
            mae = np.array([row["mae_c"] for row in fold_metrics])
            score = float(mae.mean())
            trials.append(
                {
                    "model": name,
                    "trial": trial,
                    "params": json.dumps(params, sort_keys=True),
                    "mae_mean_c": score,
                    "mae_std_c": float(mae.std(ddof=1)),
                    **{
                        f"fold_{row['fold']}_{metric}": row[metric]
                        for row in fold_metrics
                        for metric in ("mae_c", "rmse_c", "bias_c")
                    },
                }
            )
            # Em empate, mantém a primeira receita, começando pela referência.
            if score < best_score:
                best_score = score
                best_params[name] = params
                best_metrics, best_predictions = fold_metrics, fold_predictions
        metrics.extend(best_metrics)
        predictions.extend(best_predictions)

    for fold, (past, future) in enumerate(windows, start=1):
        for name, feature in BASELINES.items():
            metrics.append(_evaluate("cv", name, fold, past, future, future[feature]))
            predictions.append(_prediction_rows("cv", name, future, future[feature]))
    return metrics, predictions, trials, best_params


def run_experiment(
    history: pd.DataFrame,
    data: DataConfig,
    config: TrainConfig,
    output: Path,
    *,
    test_previously_evaluated: bool = True,
) -> Path:
    """Busca receitas no desenvolvimento e exporta o pipeline avaliado e seus relatórios."""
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

    split = TimeSeriesSplit(n_splits=config.folds, test_size=config.validation_days, gap=gap)
    metrics, predictions, trials, best_params = _compare_recipes(train, config, split)
    cv = pd.DataFrame(metrics)
    means = cv.groupby("model")["mae_c"].mean()
    if config.search_spaces:
        champion = min(config.models, key=lambda name: (means.loc[name], name))
        selection = "Menor MAE médio nos folds de desenvolvimento. Empate pelo nome da família."
    else:
        champion = "xgboost"
        selection = "XGBoost definido para publicação; MAE da validação compara as receitas."
    fitted = _fit(champion, train, best_params[champion], config.seed)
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
        "models": list(config.models),
        "baselines": BASELINES,
        "features": FEATURES,
        "target": TARGET,
        "selection": selection,
        "selected_candidate": champion,
        "selected_params": best_params[champion],
        "best_params_by_model": best_params,
        "candidate_beats_both_baselines_cv": bool(
            means.loc[champion] < means.loc[list(BASELINES)].min()
        ),
    }
    all_predictions = pd.concat(predictions)
    all_predictions["error_c"] = all_predictions["predicted_c"] - all_predictions[TARGET]
    directory = output / f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    directory.mkdir(parents=True)
    if config.search_spaces:
        trial_table = pd.DataFrame(trials).sort_values(["mae_mean_c", "model", "trial"])
        trial_table.to_csv(directory / "search_trials.csv", index=False)
        manifest["automl"] = {
            "method": "ParameterSampler",
            "trials_file": "search_trials.csv",
            "trials_by_model": trial_table["model"].value_counts().to_dict(),
            "test_previously_evaluated": test_previously_evaluated,
        }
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
    if not config.search_spaces:
        register_report(directory, data)
    return directory
