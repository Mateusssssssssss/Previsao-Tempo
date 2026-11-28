"""Compara snapshots de inferência com uma referência sazonal de ERA5."""

import json
import os
from dataclasses import dataclass, replace
from datetime import date, timedelta
from hashlib import sha256
from math import isfinite
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
import yaml
from sqlalchemy import Engine, select

from weather_forecast_mlops.config import DataConfig
from weather_forecast_mlops.data.forecasts import feature_snapshots, model_predictions
from weather_forecast_mlops.data.storage import load_history
from weather_forecast_mlops.features import FEATURES, build_examples

WEATHER_FEATURES = tuple(name for name in FEATURES if name not in {"annual_sin", "annual_cos"})


@dataclass(frozen=True)
class DriftConfig:
    window_days: int
    min_current_rows: int
    min_reference_rows: int
    reference_start: date
    reference_end: date
    distance_threshold: float
    drift_share_threshold: float

    def __post_init__(self) -> None:
        if (
            not 2 <= self.min_current_rows <= self.window_days <= 366
            or self.min_reference_rows < 2
            or self.reference_start > self.reference_end
            or not isfinite(self.distance_threshold)
            or self.distance_threshold <= 0
            or not 0 < self.drift_share_threshold <= 1
        ):
            raise ValueError(
                "Confira as janelas, mínimos amostrais e limiares de monitoring.yaml."
            )


def load_drift_config(path: Path) -> DriftConfig:
    return DriftConfig(**yaml.safe_load(path.read_text(encoding="utf-8")))


def load_snapshots(engine: Engine, data: DataConfig, start: date, end: date) -> pd.DataFrame:
    query = (
        select(
            model_predictions.c.model_version,
            model_predictions.c.target_date,
            feature_snapshots.c.features,
        )
        .select_from(model_predictions.join(feature_snapshots))
        .where(
            model_predictions.c.location == data.location,
            model_predictions.c.horizon_days == data.horizon_days,
            model_predictions.c.target_date.between(start, end),
        )
        .order_by(model_predictions.c.model_version, model_predictions.c.target_date)
    )
    with engine.connect() as connection:
        return pd.read_sql_query(query, connection, parse_dates=["target_date"])


def _assess(rows: pd.DataFrame, reference: pd.DataFrame, config: DriftConfig, html: Path) -> dict:
    # Usa somente as features meteorológicas. A data serve para alinhar a estação do ano.
    current = pd.DataFrame(
        [item if isinstance(item, dict) else {} for item in rows["features"]],
        columns=WEATHER_FEATURES,
        index=pd.DatetimeIndex(rows["target_date"]),
    ).apply(pd.to_numeric, errors="coerce")
    complete = current.loc[np.isfinite(current).all(axis=1)]
    seasonal = reference.loc[
        reference.index.strftime("%m-%d").isin(complete.index.strftime("%m-%d"))
    ]
    result = {
        "snapshot_rows": len(rows),
        "missing_days": config.window_days - len(rows),
        "invalid_rows": len(current) - len(complete),
        "current_rows": len(complete),
        "reference_rows": len(seasonal),
        "reference_sha256": sha256(seasonal.to_csv().encode("utf-8")).hexdigest(),
        "status": "insufficient_data",
    }
    if len(complete) < config.min_current_rows or len(seasonal) < config.min_reference_rows:
        return result

    os.environ.setdefault("DO_NOT_TRACK", "1")
    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset

    schema = DataDefinition(numerical_columns=list(WEATHER_FEATURES))
    report = Report(
        [
            DataDriftPreset(
                method="wasserstein",
                threshold=config.distance_threshold,
                drift_share=config.drift_share_threshold,
                include_tests=False,
            )
        ]
    ).run(
        current_data=Dataset.from_pandas(complete.reset_index(drop=True), schema),
        reference_data=Dataset.from_pandas(seasonal.reset_index(drop=True), schema),
    )
    metrics = report.dict()["metrics"]
    dataset = next(
        metric["value"]
        for metric in metrics
        if metric["metric_name"].startswith("DriftedColumnsCount")
    )
    share = float(dataset["share"])
    status = "drift" if share >= config.drift_share_threshold else "ok"
    report.save_html(str(html))
    html.with_suffix(".json").write_text(report.json(), encoding="utf-8")
    return {
        **result,
        "status": status,
        "drifted_count": int(dataset["count"]),
        "drifted_share": share,
        "report": html.name,
    }


def evaluate_drift(
    engine: Engine, data: DataConfig, config: DriftConfig, end: date, output: Path
) -> tuple[Path, dict]:
    start = end - timedelta(days=config.window_days - 1)
    if config.reference_end >= start:
        raise ValueError("O período da referência deve anteceder a janela de monitoramento.")
    snapshots = load_snapshots(engine, data, start, end)
    folder = output / end.isoformat() / uuid4().hex
    folder.mkdir(parents=True, exist_ok=False)
    summary = {
        "source": "Open-Meteo / ERA5, referência retrospectiva alinhada por mês e dia",
        "location": data.location,
        "product": data.product,
        "window_start": start.isoformat(),
        "window_end": end.isoformat(),
        "reference_start": config.reference_start.isoformat(),
        "reference_end": config.reference_end.isoformat(),
        "features": WEATHER_FEATURES,
        "method": "wasserstein",
        "distance_threshold": config.distance_threshold,
        "drift_share_threshold": config.drift_share_threshold,
        "status": "no_predictions",
        "models": {},
    }
    if not snapshots.empty:
        warmup = data.horizon_days + data.availability_lag_days + 7
        baseline = replace(
            data,
            history_start=max(data.history_start, config.reference_start - timedelta(days=warmup)),
            history_end=config.reference_end,
        )
        reference = build_examples(load_history(engine, baseline), baseline)
        reference = reference.loc[
            config.reference_start.isoformat() : config.reference_end.isoformat(), WEATHER_FEATURES
        ]
        for number, (version, rows) in enumerate(snapshots.groupby("model_version"), start=1):
            summary["models"][version] = _assess(
                rows, reference, config, folder / f"model-{number}.html"
            )

        statuses = {model["status"] for model in summary["models"].values()}
        summary["status"] = next(
            state for state in ("drift", "ok", "insufficient_data") if state in statuses
        )
    path = folder / "summary.json"
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return path, summary
