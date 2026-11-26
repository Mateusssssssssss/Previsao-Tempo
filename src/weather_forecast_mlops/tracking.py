"""Tracking de experimentos e carregamento da versão fixada no Registry do DagsHub."""

import json
import os
import re
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

import mlflow
import mlflow.pyfunc
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from mlflow.models import infer_signature
from sqlalchemy import Engine, text
from xgboost import XGBRegressor

from weather_forecast_mlops.config import DataConfig, project_root
from weather_forecast_mlops.data.registry import record_registration
from weather_forecast_mlops.features import FEATURES
from weather_forecast_mlops.modeling.artifact import ModelArtifact, load_model
from weather_forecast_mlops.modeling.tracking_artifacts import (
    Selection,
    load_selection,
    log_selection,
    verify_predictions,
)

MODEL_NAME = "aracaju-maxima-xgboost"


def configure_tracking(*, serving: bool = False, backend: str | None = None) -> str:
    """Configura tracking e registro no mesmo backend e retorna a URI usada.

    O DagsHub usa as credenciais do ambiente. O modo local dá ao treino um
    registro em disco para desenvolvimento e testes. A API exige o backend remoto.
    """
    backend = backend or os.getenv("TRACKING_BACKEND", "dagshub")
    if backend == "dagshub":
        owner = os.getenv("DAGSHUB_REPO_OWNER", "")
        repo = os.getenv("DAGSHUB_REPO_NAME", "")
        token = os.getenv("DAGSHUB_USER_TOKEN")
        if not all(re.fullmatch(r"[\w-][\w.-]*", item) for item in (owner, repo)) or not token:
            raise ValueError(
                "Configure DAGSHUB_REPO_OWNER, DAGSHUB_REPO_NAME e DAGSHUB_USER_TOKEN."
            )
        uri = f"https://dagshub.com/{owner}/{repo}.mlflow"
        # Autenticação não interativa da API MLflow hospedada pelo DagsHub.
        os.environ["MLFLOW_TRACKING_USERNAME"] = os.getenv("DAGSHUB_USERNAME") or owner
        os.environ["MLFLOW_TRACKING_PASSWORD"] = token
    elif backend == "local" and not serving:
        uri = Path(os.getenv("MLFLOW_LOCAL_DIR", "mlruns")).resolve().as_uri()
    else:
        raise ValueError("A API exige TRACKING_BACKEND=dagshub. O treino aceita dagshub ou local.")
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    return uri


def _model_name() -> str:
    name = os.getenv("MLFLOW_MODEL_NAME") or MODEL_NAME
    if not re.fullmatch(r"[\w-][\w.-]*", name):
        raise ValueError("Use letras, números, hífen, ponto ou sublinhado em MLFLOW_MODEL_NAME.")
    return name


@dataclass(frozen=True)
class RegisteredArtifact(ModelArtifact):
    """Acrescenta ao pipeline a URI registrada, o run ID e o SHA-256 do arquivo."""

    model_uri: str
    tracking_uri: str
    mlflow_run_id: str
    model_sha256: str


def _require_xgboost(artifact: ModelArtifact) -> None:
    """Confere o nome armazenado e o tipo do estimador na última etapa do pipeline."""
    if artifact.name != "xgboost" or not isinstance(artifact.pipeline.steps[-1][1], XGBRegressor):
        raise ValueError("A versão selecionada deve conter um pipeline de regressão XGBoost.")


def _verify_artifact_store(tracking_uri: str, artifact_uri: str) -> None:
    """No modo remoto, exige que o armazenamento pertença ao endpoint MLflow do DagsHub."""
    if tracking_uri.startswith("https://"):
        location = urlsplit(artifact_uri)
        proxy = tracking_uri + "/api/2.0/mlflow-artifacts/artifacts/"
        if not (
            (location.scheme == "mlflow-artifacts" and not location.netloc)
            or artifact_uri.startswith(proxy)
        ):
            raise ValueError("O modelo deve estar no armazenamento de artefatos do DagsHub.")


def register_report(directory: Path, config: DataConfig) -> str:
    """Registra o pipeline avaliado de uma pasta de execução e retorna sua URI no Registry.

    Publica métricas, previsões e manifesto, confere uma inferência após recarregar
    o pacote e grava o recibo local com a versão, o run ID e o hash.
    """
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    path = directory / "model.joblib"
    artifact = load_model(path, manifest["model_sha256"], config)
    _require_xgboost(artifact)
    if (
        manifest["selected_candidate"] != artifact.name
        or manifest["dataset_sha256"] != artifact.dataset_hash
    ):
        raise ValueError("O manifesto não corresponde ao modelo avaliado.")

    name = _model_name()
    tracking_uri = configure_tracking()
    mlflow.set_experiment(os.getenv("MLFLOW_EXPERIMENT_NAME") or "weather-forecast-next-day")
    with mlflow.start_run(run_name=directory.name) as run:
        _verify_artifact_store(tracking_uri, run.info.artifact_uri)
        params = manifest["train_config"]
        mlflow.log_params(
            {
                **params["models"]["xgboost"],
                "seed": params["seed"],
                "folds": params["folds"],
                "test_start": params["test_start"],
            }
        )
        mlflow.set_tags(
            {
                "algorithm": artifact.name,
                "dataset_sha256": artifact.dataset_hash,
                "model_sha256": artifact.version,
                "training_git_sha": manifest["git_sha"] or "unknown",
            }
        )
        for row in pd.read_csv(directory / "metrics.csv").itertuples():
            mlflow.log_metrics(
                {
                    f"{row.period}.{row.model}.{key}": getattr(row, key)
                    for key in ("mae_c", "rmse_c", "bias_c")
                },
                step=int(row.fold) if pd.notna(row.fold) else 0,
            )
        for report in ("manifest.json", "metrics.csv", "predictions.csv"):
            mlflow.log_artifact(str(directory / report), artifact_path="reports")

        # A linha sintética descreve o contrato do MLflow sem reutilizar dados do teste.
        sample = pd.DataFrame([[29.0, 30.0, 29.5, 24.0, 1.0, 0.0, 1.0]], columns=FEATURES)
        expected = artifact.pipeline.predict(sample)
        versions = manifest["versions"]
        loader = Path(__file__).with_name("modeling") / "mlflow_pipeline.py"
        model = mlflow.pyfunc.log_model(
            artifact_path="model",
            loader_module=loader.stem,
            data_path=str(path),
            code_paths=[str(loader)],
            input_example=sample,
            signature=infer_signature(sample, expected),
            pip_requirements=[f"{pkg}=={v}" for pkg, v in versions.items()]
            + [f"mlflow-skinny=={mlflow.__version__}"],
        )
        np.testing.assert_array_equal(
            mlflow.pyfunc.load_model(model.model_uri).predict(sample), expected
        )
        # O Registry cria uma versão. A API só muda quando o número no ambiente muda.
        version = mlflow.register_model(model.model_uri, name)
        uri = f"models:/{name}/{version.version}"
        mlflow.set_tag("registry_model_uri", uri)
    receipt = {
        "model_uri": uri,
        "mlflow_run_id": run.info.run_id,
        "tracking_uri": tracking_uri,
        "model_sha256": artifact.version,
    }
    (directory / "registry.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
    )
    return uri


def load_registered_model(config: DataConfig) -> RegisteredArtifact:
    """Carrega a versão numérica indicada por MLFLOW_MODEL_VERSION.

    Resolve a execução vinculada no Registry, baixa o pacote temporariamente
    e confere hash, contrato e origem. O pipeline carregado fica disponível em memória.
    """
    version = os.getenv("MLFLOW_MODEL_VERSION", "")
    if not re.fullmatch("[1-9][0-9]*", version):
        raise ValueError("MLFLOW_MODEL_VERSION deve ser uma versão numérica positiva do Registry.")
    name = _model_name()
    tracking_uri = configure_tracking(serving=True)
    uri = f"models:/{name}/{version}"
    client = MlflowClient()
    record = client.get_model_version(name, version)
    if record.status != "READY" or not record.run_id:
        raise ValueError("A versão ainda não está pronta ou não possui execução associada.")
    run = client.get_run(record.run_id)
    source = run.info.artifact_uri.rstrip("/") + "/model"
    if (
        record.source not in (source, f"runs:/{record.run_id}/model")
        or run.info.status != "FINISHED"
    ):
        raise ValueError("A execução associada à versão está incompleta ou tem outra origem.")
    _verify_artifact_store(tracking_uri, run.info.artifact_uri)
    if run.data.tags.get("operation") == "register_existing_model":
        artifact_path = "evaluation/model.joblib"
        expected_dataset_hash = run.data.params["dataset_sha256"]
    else:
        artifact_path = "model/data/model.joblib"
        expected_dataset_hash = run.data.tags["dataset_sha256"]
    with TemporaryDirectory() as directory:
        # A versão resolve a execução e o caminho acima. Baixa apenas o pacote dessa origem.
        package = client.download_artifacts(record.run_id, artifact_path, directory)
        artifact = load_model(Path(package), run.data.tags["model_sha256"], config)
    _require_xgboost(artifact)
    if artifact.dataset_hash != expected_dataset_hash:
        raise ValueError("O conjunto de dados do pacote difere da execução registrada.")
    # Uma mesma cópia pode ser registrada em duas versões; as emissões são distintas.
    identity = sha256(f"{tracking_uri}|{uri}|{record.run_id}".encode()).hexdigest()
    return RegisteredArtifact(
        artifact.pipeline,
        artifact.name,
        identity,
        artifact.dataset_hash,
        uri,
        tracking_uri,
        record.run_id,
        artifact.version,
    )


def _track_evaluation(client: MlflowClient, experiment_id: str, selection: Selection) -> str:
    manifest = selection.manifest
    # Uma avaliação pode mudar mesmo quando os bytes do pipeline permanecem iguais.
    digest = sha256()
    for filename in ("manifest.json", "metrics.csv"):
        digest.update(sha256((selection.directory / filename).read_bytes()).digest())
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
        _verify_artifact_store(mlflow.get_tracking_uri(), run.info.artifact_uri)
        log_selection(selection)
        return run.info.run_id


def _publish(selection: Selection, uri: str, backend: str, name: str) -> dict:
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
    _verify_artifact_store(uri, client.get_run(run_id).info.artifact_uri)
    with TemporaryDirectory() as tmp:
        path = client.download_artifacts(run_id, "evaluation/model.joblib", dst_path=tmp)
        if sha256(Path(path).read_bytes()).hexdigest() != manifest["model_sha256"]:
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
    if backend == "local":
        folder = project_root() / ".local" / "mlflow"
        folder.mkdir(parents=True, exist_ok=True)
        uri = f"sqlite:///{(folder / 'mlflow.db').as_posix()}"
    else:
        uri = configure_tracking(backend=backend)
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
