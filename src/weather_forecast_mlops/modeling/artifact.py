"""Empacota o pipeline avaliado e verifica o arquivo aprovado antes de abri-lo."""

import re
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version as package_version
from io import BytesIO
from pathlib import Path

import joblib
from sklearn.pipeline import Pipeline

from weather_forecast_mlops.config import MODEL_FAMILIES, DataConfig
from weather_forecast_mlops.features import FEATURES, TARGET


@dataclass(frozen=True)
class ModelArtifact:
    """Reúne o pipeline ajustado, seu identificador e o hash dos dados de treino."""

    pipeline: Pipeline
    name: str
    version: str
    dataset_hash: str


def model_library_versions() -> dict[str, str]:
    # As distribuições xgboost e xgboost-cpu expõem o mesmo módulo e formato de modelo.
    """Retorna as versões de bibliotecas que compõem o contrato de serialização."""
    import xgboost

    versions = {
        name: package_version(name) for name in ("numpy", "pandas", "scikit-learn", "joblib")
    }
    return {**versions, "xgboost": xgboost.__version__}


def _contract(config: DataConfig) -> dict:
    """Descreve as features em ordem, a fonte, a janela temporal e o ambiente esperados."""
    return {
        "format": 1,
        "features": FEATURES,
        "target": TARGET,
        "unit": "°C",
        "location": config.location,
        "latitude": config.latitude,
        "longitude": config.longitude,
        "timezone": config.timezone,
        "source_endpoint": config.endpoint,
        "product": config.product,
        "issue_time": config.issue_time.isoformat(),
        "horizon_days": config.horizon_days,
        "availability_lag_days": config.availability_lag_days,
        "versions": model_library_versions(),
    }


def save_model(
    path: Path, pipeline: Pipeline, name: str, dataset_hash: str, config: DataConfig
) -> str:
    """Cria o pacote Joblib com o pipeline e metadados e retorna o SHA-256 dos bytes gravados."""
    package = {
        "contract": _contract(config),
        "pipeline": pipeline,
        "name": name,
        "dataset_hash": dataset_hash,
    }
    with path.open("xb") as stream:
        joblib.dump(package, stream, compress=3)
    return sha256(path.read_bytes()).hexdigest()


def load_model(path: Path, version: str, config: DataConfig) -> ModelArtifact:
    """Confere SHA-256 e carrega um pacote Joblib de origem confiável.

    Valida o contrato meteorológico, a ordem das features e os metadados do treino
    antes de devolver o pipeline desserializado.
    """
    if not re.fullmatch("[0-9a-f]{64}", version):
        raise ValueError("O manifesto deve conter o SHA-256 em hexadecimal minúsculo.")
    content = path.read_bytes()
    if sha256(content).hexdigest() != version:
        raise ValueError("O SHA-256 do modelo difere do hash registrado.")
    # Desserializa exatamente os bytes verificados, mesmo se o arquivo for substituído.
    package = joblib.load(BytesIO(content))
    if not isinstance(package, dict) or package.get("contract") != _contract(config):
        raise ValueError("O contrato do modelo é incompatível com o ambiente de inferência.")
    pipeline = package.get("pipeline")
    name, dataset_hash = package.get("name"), package.get("dataset_hash")
    if (
        not isinstance(pipeline, Pipeline)
        or tuple(getattr(pipeline, "feature_names_in_", ())) != FEATURES
        or not isinstance(name, str)
        or name not in MODEL_FAMILIES
        or not isinstance(dataset_hash, str)
        or not re.fullmatch("[0-9a-f]{64}", dataset_hash)
    ):
        raise ValueError("Pipeline ou metadados do modelo incompatíveis.")
    return ModelArtifact(pipeline, name, version, dataset_hash)
