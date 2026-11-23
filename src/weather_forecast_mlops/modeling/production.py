"""Manual model approval and artifact loading; never train on API startup."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd

from weather_forecast_mlops.config import DataConfig, TrainConfig
from weather_forecast_mlops.features import FEATURES, TARGET, build_examples
from weather_forecast_mlops.modeling.train import _fit, run_experiment

def publish_candidate(history: pd.DataFrame, data: DataConfig, config: TrainConfig, output: Path, model_dir: Path) -> dict:
    """Manual operator step: run the retrospective experiment, then fit on all eligible observations."""
    run_dir = run_experiment(history, data, config, output)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    name = manifest["selected_candidate"]
    examples = build_examples(history, data)
    # Use only labels with observations available at the latest training cutoff.
    gap = data.availability_lag_days + data.horizon_days - 1
    eligible = examples.iloc[:-gap] if gap else examples
    if eligible.empty:
        raise ValueError("Not enough labeled examples for production training.")
    model = _fit(name, eligible, config)
    model_dir.mkdir(parents=True, exist_ok=True)
    path = model_dir / "candidate.joblib"
    joblib.dump(model, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    metadata = {
        "model": name, "features": list(FEATURES), "target": TARGET,
        "training_last_target_date": str(eligible.index[-1].date()),
        "dataset_sha256": manifest["dataset_sha256"],
        "backtest_report": str(run_dir), "artifact_sha256": digest,
        "created_at": datetime.now(timezone.utc).isoformat(), "status": "candidate",
        "mlflow_run_id": None,
    }
    try:
        from weather_forecast_mlops.tracking import configure_tracking
        mlflow = configure_tracking()
        with mlflow.start_run(run_name="candidate-" + name) as run:
            mlflow.log_params({"model": name, "folds": config.folds, "validation_days": config.validation_days,
                               "training_last_target_date": metadata["training_last_target_date"]})
            summary = pd.read_csv(run_dir / "metrics.csv")
            for (period, model_name), values in summary.groupby(["period", "model"]):
                mlflow.log_metric(f"{period}_{model_name}_mae", float(values.mae_c.mean()))
                mlflow.log_metric(f"{period}_{model_name}_rmse", float(values.rmse_c.mean()))
            mlflow.log_artifact(str(run_dir / "manifest.json"))
            mlflow.log_artifact(str(run_dir / "metrics.csv"))
            mlflow.sklearn.log_model(model, name="model")
            metadata["mlflow_run_id"] = run.info.run_id
    except ImportError as exc:
        raise RuntimeError("Install the tracking dependencies before publishing a candidate.") from exc
    (model_dir / "candidate.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata

def approve_candidate(model_dir: Path) -> dict:
    """Explicit approval, never performed automatically after CV/test."""
    candidate = json.loads((model_dir / "candidate.json").read_text(encoding="utf-8"))
    if candidate["status"] != "candidate":
        raise ValueError("Expected a candidate awaiting approval.")
    source = model_dir / "candidate.joblib"
    if hashlib.sha256(source.read_bytes()).hexdigest() != candidate["artifact_sha256"]:
        raise ValueError("Artifact checksum mismatch.")
    approved = dict(candidate, status="approved", approved_at=datetime.now(timezone.utc).isoformat())
    # Store artifact and metadata atomically per file; operators should pause scheduling during promotion.
    import shutil
    shutil.copyfile(source, model_dir / "approved.joblib")
    (model_dir / "approved.json").write_text(json.dumps(approved, indent=2) + "\n", encoding="utf-8")
    return approved

def load_approved(model_dir: Path):
    metadata = json.loads((model_dir / "approved.json").read_text(encoding="utf-8"))
    path = model_dir / "approved.joblib"
    if metadata.get("status") != "approved" or hashlib.sha256(path.read_bytes()).hexdigest() != metadata["artifact_sha256"]:
        raise ValueError("Approved model missing or checksum mismatch.")
    if metadata["features"] != list(FEATURES):
        raise ValueError("Feature schema does not match the approved model.")
    # joblib uses pickle: load only trusted, approved local artifacts.
    return joblib.load(path), metadata
