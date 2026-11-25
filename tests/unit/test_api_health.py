from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from weather_forecast_mlops.api import main


def test_liveness_and_docs_work_with_unavailable_dependencies(monkeypatch):
    """Confirma atividade e documentação HTTP quando banco e modelo estão indisponíveis."""
    monkeypatch.setenv("MLFLOW_MODEL_VERSION", "")
    monkeypatch.setattr(main, "database_engine", Mock(side_effect=RuntimeError("internal detail")))

    with TestClient(main.create_app()) as client:
        assert client.get("/health").json() == {"status": "ok"}
        assert client.get("/ready").status_code == 503
        assert client.get("/v1/model").status_code == 503
        response = client.get("/v1/forecasts", params={"target_date": "2026-01-02"})
        assert response.status_code == 503
        assert "internal detail" not in response.text
        schema = client.get("/openapi.json").json()
        assert "Weather data by Open-Meteo.com" in schema["info"]["description"]
        assert "CC BY 4.0" in schema["info"]["description"]


def test_serving_requires_remote_registry(monkeypatch):
    """Exige DagsHub e credenciais ao configurar o backend da API."""
    from weather_forecast_mlops.tracking import configure_tracking

    monkeypatch.setenv("TRACKING_BACKEND", "local")
    with pytest.raises(ValueError, match="dagshub"):
        configure_tracking(serving=True)
    monkeypatch.setenv("TRACKING_BACKEND", "dagshub")
    monkeypatch.delenv("DAGSHUB_USER_TOKEN", raising=False)
    with pytest.raises(ValueError, match="DAGSHUB_USER_TOKEN"):
        configure_tracking(serving=True)


def test_tracking_targets_the_configured_dagshub(monkeypatch):
    """Confere que tracking e registro apontam para o mesmo repositório DagsHub."""
    import mlflow

    from weather_forecast_mlops.tracking import configure_tracking

    monkeypatch.setenv("TRACKING_BACKEND", "dagshub")
    monkeypatch.setenv("DAGSHUB_REPO_OWNER", "equipe")
    monkeypatch.setenv("DAGSHUB_REPO_NAME", "tempo")
    monkeypatch.setenv("DAGSHUB_USER_TOKEN", "teste-offline")
    tracking = Mock()
    registry = Mock()
    monkeypatch.setattr(mlflow, "set_tracking_uri", tracking)
    monkeypatch.setattr(mlflow, "set_registry_uri", registry)
    monkeypatch.setenv("MLFLOW_TRACKING_USERNAME", "")
    monkeypatch.setenv("MLFLOW_TRACKING_PASSWORD", "")
    uri = configure_tracking(serving=True)
    assert uri == "https://dagshub.com/equipe/tempo.mlflow"
    tracking.assert_called_once_with(uri)
    registry.assert_called_once_with(uri)
