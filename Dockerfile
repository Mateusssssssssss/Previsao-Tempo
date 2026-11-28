FROM python:3.12.16-slim-trixie@sha256:191083cdf6c7bda8c76158983163ead5d5cf7b77cf3033e805bb0f5296f51b4b AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    GIT_PYTHON_REFRESH=quiet \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH"

# Instala as dependências em um ambiente copiável para a imagem de execução.
FROM base AS builder
WORKDIR /build
COPY pyproject.toml README.md LICENSE ./
COPY src/ src/
RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir pip==26.3 \
    && /opt/venv/bin/pip install --no-cache-dir ".[api]" \
    && /opt/venv/bin/pip check \
    && /opt/venv/bin/pip uninstall --yes pip

# A etapa final executa a API com usuário sem privilégios.
FROM base AS runtime
RUN apt-get update \
    && apt-get upgrade -y \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && /usr/local/bin/python -m pip uninstall --yes pip \
    && groupadd --gid 10001 weather \
    && useradd --uid 10001 --gid weather --no-create-home --shell /usr/sbin/nologin weather

WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY configs/ configs/
COPY alembic.ini ./
COPY alembic/ alembic/
RUN install -d -o weather -g weather /app/reports/metrics
USER weather
ARG SOURCE_REVISION
LABEL org.opencontainers.image.revision="${SOURCE_REVISION}"
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=4s --start-period=15s --retries=3 \
    CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/health', timeout=3).close()"]
CMD ["uvicorn", "weather_forecast_mlops.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
