"""Rastreia uma avaliação existente e registra a versão numérica verificada."""

import hashlib
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from sqlalchemy import Engine, text

from weather_forecast_mlops.config import DataConfig, project_root
from weather_forecast_mlops.data.registry import record_registration
from weather_forecast_mlops.modeling.tracking_artifacts import (
    Selection,
    load_selection,
    log_selection,
    verify_predictions,
)


def _tracking_uri(backend: str) -> str:
    if backend == "local":
        folder = project_root() / ".local" / "mlflow"
        folder.mkdir(parents=True, exist_ok=True)
        return f"sqlite:///{(folder / 'mlflow.db').as_posix()}"
    if backend != "dagshub":
        raise ValueError("Selecione o backend local ou dagshub.")
    owner = os.getenv("DAGSHUB_REPO_OWNER", "")
    repo = os.getenv("DAGSHUB_REPO_NAME", "")
    if not all(re.fullmatch(r"[\w-][\w.-]*", item) for item in (owner, repo)):
        raise ValueError("Defina DAGSHUB_REPO_OWNER e DAGSHUB_REPO_NAME para o destino.")
    token = os.getenv("DAGSHUB_USER_TOKEN")
    if not token:
        raise ValueError("Defina DAGSHUB_USER_TOKEN para autenticação sem interação.")

    from dagshub.auth.token_auth import HTTPBearerAuth
    from dagshub.common.api import RepoAPI, UserAPI
    from dagshub.common.api.repo import RepoNotFoundError

    host = "https://dagshub.com"
    # Equivalente à configuração MLflow de dagshub.init para um repositório já existente.
    auth = HTTPBearerAuth(token)
    try:
        RepoAPI(f"{owner}/{repo}", host=host, auth=auth).get_repo_info()
    except RepoNotFoundError as error:
        raise RuntimeError(f"Repositório DagsHub indisponível: {owner}/{repo}.") from error
    os.environ["MLFLOW_TRACKING_USERNAME"] = UserAPI.get_user_from_token(auth, host=host).username
    os.environ["MLFLOW_TRACKING_PASSWORD"] = token
    return f"{host}/{owner}/{repo}.mlflow"


def _track_evaluation(client, experiment_id: str, selection: Selection) -> str:
    import mlflow

    manifest = selection.manifest
    # Uma avaliação pode mudar mesmo quando os bytes do pipeline permanecem iguais.
    digest = hashlib.sha256()
    for filename in ("manifest.json", "metrics.csv"):
        digest.update(hashlib.sha256((selection.directory / filename).read_bytes()).digest())
    evaluation_id = digest.hexdigest()
    runs = client.search_runs(
        [experiment_id],
        filter_string=(
            f"tags.evaluation_sha256 = '{evaluation_id}' AND attributes.status = 'FINISHED'"
        ),
        max_results=1,
    )
    if runs:
        return runs[0].info.run_id
    tags = {
        "evaluation_sha256": evaluation_id,
        "model_sha256": manifest["model_sha256"],
        "operation": "register_existing_model",
    }
    if manifest.get("git_sha"):
        tags["training_git_sha"] = manifest["git_sha"]
    with mlflow.start_run(
        experiment_id=experiment_id, run_name=selection.directory.name, tags=tags
    ) as run:
        log_selection(selection)
        return run.info.run_id


def _publish(selection: Selection, uri: str, backend: str, name: str) -> dict:
    import mlflow
    from mlflow.tracking import MlflowClient

    manifest = selection.manifest
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    client = MlflowClient(tracking_uri=uri, registry_uri=uri)
    experiment_name = os.getenv("MLFLOW_EXPERIMENT_NAME") or "weather-forecast-next-day"
    if backend == "local" and client.get_experiment_by_name(experiment_name) is None:
        artifacts = project_root() / ".local" / "mlflow" / "artifacts"
        client.create_experiment(experiment_name, artifact_location=artifacts.as_uri())
    experiment = mlflow.set_experiment(experiment_name)
    run_id = _track_evaluation(client, experiment.experiment_id, selection)
    with TemporaryDirectory() as tmp:
        path = client.download_artifacts(run_id, "evaluation/model.joblib", dst_path=tmp)
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != manifest["model_sha256"]:
            raise ValueError("O pacote recuperado do MLflow diverge do SHA-256 da avaliação.")

    versions = mlflow.search_model_versions(filter_string=f"run_id = '{run_id}'")
    version = next((item.version for item in versions if item.name == name), None)
    if version is None:
        logged_uri = f"runs:/{run_id}/model"
        verify_predictions(selection, logged_uri)
        version = mlflow.register_model(logged_uri, name).version
    registered = client.get_model_version(name, version)
    if registered.run_id != run_id or registered.status != "READY":
        raise RuntimeError("O registry não confirmou uma versão pronta vinculada ao run.")
    model_uri = f"models:/{name}/{version}"
    verify_predictions(selection, model_uri)
    return {
        "tracking_uri": uri,
        "experiment_id": experiment.experiment_id,
        "run_id": run_id,
        "model_uri": model_uri,
        "model_sha256": manifest["model_sha256"],
        "registry_version": int(version),
        "status": registered.status,
    }


def register_selected_model(
    directory: Path, data: DataConfig, engine: Engine, *, backend: str, name: str
) -> dict:
    if not re.fullmatch(r"[\w-][\w.-]*", name):
        raise ValueError("Use letras, números, hífen, ponto ou sublinhado no nome do registro.")
    selection = load_selection(directory, data)
    manifest = selection.manifest
    uri = _tracking_uri(backend)
    # Serializa criações concorrentes de experimento, run e versão para este destino.
    with engine.begin() as conn:
        conn.execute(text("SELECT pg_advisory_xact_lock(hashtextextended(:uri, 0))"), {"uri": uri})
        result = _publish(selection, uri, backend, name)
        record_registration(
            conn,
            model_sha256=manifest["model_sha256"],
            candidate=manifest["selected_candidate"],
            dataset_sha256=manifest["dataset_sha256"],
            tracking_uri=uri,
            registered_name=name,
            registry_version=result["registry_version"],
            run_id=result["run_id"],
        )
    return result
