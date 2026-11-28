# Arquitetura do projeto

A API estima a temperatura máxima de amanhã em Aracaju. A ingestão valida
a série da Open-Meteo e grava a reanálise ERA5 no PostgreSQL. O AutoML escolhe
o pipeline por validação temporal. Uma execução revisada pode ser registrada
no MLflow hospedado pelo DagsHub. A API carrega o modelo pelo número de versão
e grava a previsão com as features de emissão e o corte correspondente.

```mermaid
flowchart LR
    OpenMeteo["Open-Meteo / ERA5"] --> Ingestao["Ingestão validada"]
    Ingestao --> PostgreSQL["PostgreSQL"]
    PostgreSQL --> AutoML["AutoML e validação temporal"]
    AutoML --> Notebook["Notebook de métricas"]
    AutoML --> Registry["MLflow / DagsHub"]
    Registry --> API["FastAPI / Uvicorn"]
    API --> PostgreSQL
    PostgreSQL --> Drift["Dagster / Evidently"]
    Drift --> CT["CT no GitHub Actions"]
    GitHub["GitHub Actions"] --> Scan["Build, testes e Trivy"]
    Scan --> Imagem["Imagem validada"]
    Imagem --> Hub["Docker Hub"]
    Hub --> ACI["Azure Container Instances"]
    ACI --- API
```

O Compose local sobe PostgreSQL, API e, sob demanda, o serviço `tools`. No
Azure, o ACI usa diretamente a imagem pública da API e precisa de um
PostgreSQL alcançável pela rede e da credencial de leitura do Model Registry.
A publicação da imagem no Docker Hub é executada separadamente das verificações
do CI. [Guia Docker](docker/README.md) · [Implantação no Azure](deployment.md)

## Estrutura do repositório

```text
Previsao-Tempo/
├── .github/workflows/
│   ├── ci.yml                 # Testes, build, Trivy e smoke test
│   └── cd.yml                 # Publicação por release e deploy no Azure
├── alembic/                    # Migrações do PostgreSQL
├── configs/                    # Dados, treino e espaço de busca AutoML
├── docs/
│   ├── docker/README.md        # Docker, Docker Hub e ferramentas
│   ├── architecture.md
│   ├── cicd-ct.md
│   ├── deployment.md          # Azure Container Instances
│   ├── monitoring.md
│   └── operacao.md            # Coleta, AutoML, MLflow e rollback
├── notebooks/
├── src/weather_forecast_mlops/
│   ├── api/
│   ├── data/                   # Ingestão e persistência
│   ├── features/
│   ├── modeling/
│   ├── monitoring/            # Evidently e disparo de CT
│   ├── orchestration/         # CT mensal no Dagster
│   └── tracking.py
├── scripts/azure_aci_release.py
├── tests/
├── .env.example
├── .dockerignore
├── .gitignore
├── Dockerfile
├── compose.yaml
├── compose.production.yaml
├── pyproject.toml
├── AGENTS.md
├── SECURITY.md
├── README.md
└── LICENSE
```

O job `container` de `ci.yml` roda o Trivy após o build e guarda o relatório
completo no artefato `trivy-image`. O histórico meteorológico fica no
PostgreSQL. As saídas geradas no treinamento ficam em `reports/`.
