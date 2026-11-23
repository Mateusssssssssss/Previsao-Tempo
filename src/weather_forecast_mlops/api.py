"""Read-only HTTP API; historical reference is ERA5 via Open-Meteo."""
from pathlib import Path
from fastapi import FastAPI, HTTPException
from sqlalchemy import select, text
from weather_forecast_mlops.config import database_engine, load_data_config
from weather_forecast_mlops.operations import predictions, production_metrics

app = FastAPI(title="Aracaju Weather Predictions", version="0.2.0")
@app.get("/health")
def health():
    return {"status": "ok"}
@app.get("/ready")
def ready():
    engine = database_engine()
    try:
        with engine.connect() as con:
            con.execute(text("SELECT 1"))
        return {"status": "ready"}
    except Exception:
        raise HTTPException(503, "Database unavailable") from None
    finally:
        engine.dispose()
@app.get("/predictions/latest")
def latest():
    config = load_data_config(Path("configs/data.yaml"))
    engine = database_engine()
    try:
        with engine.connect() as con:
            row = con.execute(select(predictions).where(predictions.c.location == config.location)
                              .order_by(predictions.c.issued_at.desc()).limit(1)).mappings().first()
        if row is None:
            raise HTTPException(404, "No forecasts available")
        return {"issued_at": row["issued_at"], "target_date": row["target_date"],
                "predicted_temperature_max_c": row["predicted_c"],
                "model_sha256": row["model_sha256"],
                "attribution": "Weather data by Open-Meteo.com (ERA5 reanalysis, CC BY 4.0)"}
    finally:
        engine.dispose()
@app.get("/metrics")
def metrics():
    config = load_data_config(Path("configs/data.yaml"))
    engine = database_engine()
    try:
        return production_metrics(engine, config.location)
    finally:
        engine.dispose()
