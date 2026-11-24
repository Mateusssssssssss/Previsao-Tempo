from unittest.mock import Mock

from fastapi.testclient import TestClient

from weather_forecast_mlops.api import main


def test_liveness_and_docs_work_with_unavailable_dependencies(monkeypatch):
    monkeypatch.delenv("MODEL_PATH", raising=False)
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
