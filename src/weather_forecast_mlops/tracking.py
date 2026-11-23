"""Explicit MLflow tracking configuration; no remote credentials are logged."""
import os
from pathlib import Path

def configure_tracking():
    import mlflow
    backend = os.getenv("TRACKING_BACKEND", "local").lower()
    if backend == "local":
        uri = os.getenv("MLFLOW_TRACKING_URI", Path("mlruns").resolve().as_uri())
        mlflow.set_tracking_uri(uri)
    elif backend == "dagshub":
        owner = os.getenv("DAGSHUB_REPO_OWNER")
        repo = os.getenv("DAGSHUB_REPO_NAME")
        token = os.getenv("DAGSHUB_USER_TOKEN")
        if not all((owner, repo, token)):
            raise RuntimeError("DagsHub requires DAGSHUB_REPO_OWNER, DAGSHUB_REPO_NAME and DAGSHUB_USER_TOKEN.")
        import dagshub
        dagshub.init(repo_owner=owner, repo_name=repo, mlflow=True)
    else:
        raise ValueError("TRACKING_BACKEND must be local or dagshub")
    mlflow.set_experiment(os.getenv("MLFLOW_EXPERIMENT_NAME", "weather-forecast-next-day"))
    return mlflow
