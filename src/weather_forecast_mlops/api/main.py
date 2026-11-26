"""Serviço HTTP para emitir e consultar previsões diárias de Aracaju."""

import logging
import os
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request, Response, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sqlalchemy import Engine
from sqlalchemy.exc import SQLAlchemyError

from weather_forecast_mlops.api.forecasts import (
    ForecastConflict,
    InferenceUnavailable,
    check_database,
    forecasts_on,
    get_forecast,
    issue_forecast,
)
from weather_forecast_mlops.api.schemas import (
    ErrorDetail,
    Forecast,
    ForecastRequest,
    Health,
    ModelInfo,
    Readiness,
)
from weather_forecast_mlops.config import DataConfig, database_engine, load_data_config
from weather_forecast_mlops.features import FEATURES, TARGET
from weather_forecast_mlops.tracking import RegisteredArtifact, load_registered_model

logger = logging.getLogger(__name__)
DB_UNAVAILABLE = "PostgreSQL indisponível. Verifique a conexão e as migrações."
MODEL_UNAVAILABLE = "Modelo indisponível. Confira o DagsHub e MLFLOW_MODEL_VERSION."


@dataclass
class Resources:
    """Guarda a conexão, a configuração meteorológica e o modelo na instância da API."""

    engine: Engine | None = None
    config: DataConfig | None = None
    model: RegisteredArtifact | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Prepara o banco e carrega o modelo uma vez na inicialização da API.

    Mantém disponíveis as rotas cujas dependências funcionam e libera o pool SQL
    no encerramento do processo.
    """
    resources = Resources()
    app.state.resources = resources
    try:
        try:
            resources.engine = database_engine(request_timeout_seconds=5)
        except (RuntimeError, ValueError, ImportError, SQLAlchemyError) as error:
            logger.error("%s (%s)", DB_UNAVAILABLE, type(error).__name__)
        try:
            resources.config = load_data_config(
                Path(os.getenv("WEATHER_DATA_CONFIG", "configs/data.yaml"))
            )
            resources.model = load_registered_model(resources.config)
        except Exception as error:
            # Um pacote ausente ou incompatível mantém a consulta ao histórico disponível.
            logger.error("%s (%s)", MODEL_UNAVAILABLE, type(error).__name__)
        yield
    finally:
        if resources.engine is not None:
            resources.engine.dispose()


def current_time() -> datetime:
    """Fornece o horário UTC da emissão e permite controlar o relógio nos testes."""
    return datetime.now(UTC)


def get_engine(request: Request) -> Engine:
    """Injeta o pool PostgreSQL na rota ou responde 503 se ele estiver indisponível."""
    engine = request.app.state.resources.engine
    if engine is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, DB_UNAVAILABLE)
    return engine


def get_model(request: Request) -> tuple[DataConfig, RegisteredArtifact]:
    """Injeta o pipeline carregado e sua configuração ou responde 503 quando faltarem."""
    resources: Resources = request.app.state.resources
    if resources.config is None or resources.model is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, MODEL_UNAVAILABLE)
    return resources.config, resources.model


Database = Annotated[Engine, Depends(get_engine)]
ActiveModel = Annotated[tuple[DataConfig, RegisteredArtifact], Depends(get_model)]
unavailable_response = {503: {"model": ErrorDetail, "description": "Dependência indisponível"}}
router = APIRouter(prefix="/v1", responses=unavailable_response)


@router.get("/model", tags=["Modelo"], summary="Consultar a versão carregada")
def model_info(active: ActiveModel) -> ModelInfo:
    """Expõe a origem, a versão e o contrato da máxima diária que a API prevê."""
    config, artifact = active
    return ModelInfo(
        name=artifact.name,
        version=artifact.version,
        dataset_hash=artifact.dataset_hash,
        model_uri=artifact.model_uri,
        mlflow_run_id=artifact.mlflow_run_id,
        tracking_uri=artifact.tracking_uri,
        model_sha256=artifact.model_sha256,
        features=FEATURES,
        target=TARGET,
        location=config.location,
        timezone=config.timezone,
        horizon_days=config.horizon_days,
    )


@router.get("/forecasts", tags=["Previsões"], summary="Consultar previsões pela data alvo")
def list_forecasts(target_date: date, engine: Database) -> list[Forecast]:
    """Atende a consulta ao histórico para a data alvo informada."""
    return forecasts_on(engine, target_date)


@router.get(
    "/forecasts/{prediction_id}",
    tags=["Previsões"],
    summary="Consultar uma previsão emitida",
    responses={404: {"model": ErrorDetail, "description": "Previsão inexistente"}},
)
def read_forecast(prediction_id: UUID, engine: Database) -> Forecast:
    """Retorna uma emissão pelo UUID e sinaliza com 404 quando ela estiver ausente."""
    forecast = get_forecast(engine, prediction_id)
    if forecast is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Previsão não encontrada.")
    return forecast


@router.post(
    "/forecasts",
    tags=["Previsões"],
    summary="Emitir a previsão da máxima de amanhã",
    status_code=status.HTTP_201_CREATED,
    responses={
        200: {"model": Forecast, "description": "Previsão já emitida pela versão carregada"},
        409: {"model": ErrorDetail, "description": "Data ou histórico incompatível com o corte"},
    },
)
def create_forecast(
    body: ForecastRequest,
    response: Response,
    engine: Database,
    active: ActiveModel,
    now: Annotated[datetime, Depends(current_time)],
) -> Forecast:
    """Traduz o resultado da emissão para 201 em criação e 200 em reaproveitamento.

    Também informa a URL da previsão e traduz conflitos de janela ou falta de
    inferência para os códigos 409 e 503, respectivamente.
    """
    config, artifact = active
    try:
        forecast, created = issue_forecast(engine, config, artifact, body.target_date, now)
    except ForecastConflict as error:
        raise HTTPException(status.HTTP_409_CONFLICT, str(error)) from error
    except InferenceUnavailable as error:
        logger.error("O modelo não produziu uma temperatura válida.")
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, MODEL_UNAVAILABLE) from error
    if not created:
        response.status_code = status.HTTP_200_OK
    response.headers["Location"] = f"/v1/forecasts/{forecast.prediction_id}"
    return forecast


def create_app() -> FastAPI:
    """Monta a aplicação FastAPI com rotas, ciclo de vida e tratamento de erros."""
    app = FastAPI(
        title="Previsão do Tempo em Aracaju",
        description=(
            "Emissão e histórico da temperatura máxima diária em °C. Dados de reanálise "
            "ERA5 do Copernicus Climate Change Service (C3S). "
            "[Weather data by Open-Meteo.com](https://open-meteo.com/), "
            "sob [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    @app.exception_handler(SQLAlchemyError)
    async def database_error(request: Request, error: SQLAlchemyError) -> JSONResponse:
        """Responde 503 para erros SQL e registra só o tipo da falha."""
        logger.error("Falha de banco na API (%s).", type(error).__name__)
        return JSONResponse({"detail": DB_UNAVAILABLE}, status_code=503)

    @app.exception_handler(RequestValidationError)
    async def invalid_input(request: Request, error: RequestValidationError) -> JSONResponse:
        """Responde 422 com detalhes de validação filtrados para o cliente."""
        details = [
            {
                "loc": item["loc"][:-1] if item["type"] == "extra_forbidden" else item["loc"],
                "msg": item["msg"],
                "type": item["type"],
            }
            for item in error.errors()
        ]
        return JSONResponse({"detail": details}, status_code=422)

    @app.get("/health", tags=["Operação"], summary="Verificar se o processo está ativo")
    def health() -> Health:
        """Confirma que o processo HTTP está ativo, independentemente de banco e modelo."""
        return Health(status="ok")

    @app.get(
        "/ready",
        tags=["Operação"],
        summary="Verificar o modelo e as tabelas necessárias",
        responses=unavailable_response,
    )
    def ready(engine: Database, active: ActiveModel) -> Readiness:
        """Confirma que o modelo está em memória e que as tabelas necessárias respondem."""
        check_database(engine)
        return Readiness(status="ready")

    app.include_router(router)
    return app


app = create_app()
