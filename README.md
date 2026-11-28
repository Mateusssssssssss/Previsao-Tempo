# Previsão do Tempo em Aracaju

Projeto de portfólio orientado pelo [AGENTS.md](AGENTS.md). O objetivo é prever, às
09h no fuso `America/Maceio`, a **temperatura máxima de amanhã em °C** para Aracaju (SE).
Cada linha representa um dia local. O alvo é a máxima diária a 2 m da reanálise
ERA5 fornecida pela Open-Meteo, uma estimativa meteorológica em grade.

## Tecnologias usadas

| Etapa | Ferramentas |
| --- | --- |
| Dados e persistência | Open-Meteo/ERA5, PostgreSQL, SQLAlchemy e Alembic |
| AutoML e relatórios | scikit-learn com busca de parâmetros e validação temporal, XGBoost, pandas, JupyterLab e Matplotlib |
| Tracking e registro | MLflow, Model Registry e integração com DagsHub |
| API e distribuição | FastAPI, Uvicorn, Docker Compose e Docker Hub |
| Qualidade e segurança | pytest, Ruff, GitHub Actions, Trivy e Docker Scout |
| Orquestração e monitoramento | Dagster e Evidently, com CT acionado pelo GitHub Actions em caso de data drift |

O CI usa **Trivy 0.76.2** para analisar os pacotes Debian e Python da imagem
após o build. O relatório completo fica no artefato `trivy-image` da execução.
Uma vulnerabilidade alta ou crítica com correção disponível reprova o job.
O Docker Scout foi usado na revisão da imagem publicada. O
[guia de operação](docs/operacao.md#varredura-de-vulnerabilidades) mostra como
reproduzir a varredura.

## Documentação

| Guia | Conteúdo |
| --- | --- |
| [Docker e Docker Hub](docs/docker/README.md) | Imagem pública, Compose, Trivy e Docker Scout |
| [Azure Container Instances](docs/deployment.md) | Campos do portal, porta 8000, variáveis seguras e teste da implantação |
| [CI, CD e treinamento contínuo](docs/cicd-ct.md) | Release, Docker Hub, OIDC no Azure, Trivy e agenda mensal no Dagster |
| [Arquitetura](docs/architecture.md) | Fluxo dos dados à API e estrutura atual do repositório |
| [Operação](docs/operacao.md) | PostgreSQL, AutoML, MLflow/DagsHub e publicação |
| [Monitoramento](docs/monitoring.md) | Rotas de saúde, drift por versão, Evidently e disparo do CT |
| [Segurança](SECURITY.md) | Varredura, segredos e comunicação de vulnerabilidades |

## Estrutura

| Caminho | Responsabilidade |
| --- | --- |
| `configs/` | Localização, fonte, horário de emissão, disponibilidade, cortes e modelos |
| `src/weather_forecast_mlops/data/` | Cliente Open-Meteo, validação da série e persistência no PostgreSQL |
| `src/weather_forecast_mlops/features/` | Agregados defasados e calendário |
| `src/weather_forecast_mlops/modeling/` | Backtesting, seleção e teste final |
| `src/weather_forecast_mlops/monitoring/` | Drift nas features, relatórios do Evidently e despacho do CT |
| `src/weather_forecast_mlops/tracking.py` | Tracking e Model Registry no MLflow local ou no DagsHub |
| `src/weather_forecast_mlops/api/` | FastAPI para emissão e consulta de previsões |
| `alembic/` | Migrações do histórico diário, das ingestões e das previsões emitidas |
| `Dockerfile` e `compose.yaml` | Imagem da API, PostgreSQL e comandos de preparação do ambiente |
| `notebooks/` | Exploração, treinamento sob demanda, métricas e análise de erros |
| `tests/` e `.github/workflows/ci.yml` | Testes com dados sintéticos e PostgreSQL isolado |

O treinamento exporta o pipeline selecionado. A CLI registra esse pipeline no
MLflow sob demanda. A API serve a versão indicada no ambiente e guarda no
PostgreSQL o histórico de emissões. O CD automatiza a publicação e a
atualização do Azure após configurar os ambientes protegidos. O Dagster
agenda novos candidatos para revisão em um ambiente com o daemon ativo.

### Fluxo de leitura do código

1. **Coleta.** [cli.py](src/weather_forecast_mlops/cli.py) recebe o comando.
   [open_meteo.py](src/weather_forecast_mlops/data/open_meteo.py) consulta e valida a
   série ERA5. [storage.py](src/weather_forecast_mlops/data/storage.py) grava as
   observações, as tentativas de coleta e as revisões no PostgreSQL.
2. **Treino e avaliação.** [features](src/weather_forecast_mlops/features/__init__.py)
   monta as entradas disponíveis até o corte. [train.py](src/weather_forecast_mlops/modeling/train.py)
   compara as receitas nas janelas cronológicas, avalia a receita selecionada
   no período de 2025 e salva o pipeline e os relatórios.
3. **Registro e carregamento.** [tracking.py](src/weather_forecast_mlops/tracking.py)
   registra o pipeline e as métricas no MLflow hospedado pelo DagsHub.
   [artifact.py](src/weather_forecast_mlops/modeling/artifact.py) define o pacote
   e valida o hash e o contrato. A API carrega na inicialização a versão indicada
   em `MLFLOW_MODEL_VERSION`.
4. **Previsão.** [main.py](src/weather_forecast_mlops/api/main.py) define as rotas.
   [forecasts.py](src/weather_forecast_mlops/api/forecasts.py) monta as entradas
   elegíveis, executa a inferência e grava a previsão e a versão utilizada em uma única transação.

## Execução local

Na raiz do projeto, com Python 3.12 e Docker disponíveis:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,api,notebooks,tracking,orchestration]"
Copy-Item .env.example .env
docker compose up -d --wait postgres
alembic upgrade head
weather-forecast backfill
# Preencha as variáveis do DagsHub no .env antes do treino.
weather-forecast train
```

Em Linux/macOS, use `source .venv/bin/activate` e `cp .env.example .env`.
Para usar PostgreSQL já instalado, crie um banco dedicado, configure `DATABASE_URL`
com uma URI `postgresql+psycopg://` e execute a migração. Caso mude a porta no
Compose, ajuste também a porta na URI. O exemplo de senha destina-se a uso local.

O backfill padrão cobre 2020 a 2025. É possível reparar uma janela com
`weather-forecast backfill --start 2024-06-01 --end 2024-06-30`. Depois do backfill,
`weather-forecast incremental` preenche dias novos e revisita a janela recente.
Cada lote é transacional. O histórico preserva uma linha por local, fonte,
produto e dia, registra revisões de valores e mantém a trilha das tentativas.
A carga consulta a API pública, com retentativas limitadas para falhas transitórias.

## AutoML com validação temporal

O [guia de operação](docs/operacao.md) reúne a migração do PostgreSQL, o AutoML,
o registro no MLflow/DagsHub e a execução da imagem do Docker Hub.

```powershell
weather-forecast train --train-config configs/automl.yaml
```

A busca compara XGBoost, Random Forest e Ridge com as mesmas features e três
janelas de 365 dias. A primeira receita de cada família serve de referência.
A busca amostra combinações sem reposição com a seed e o orçamento versionados.
O Ridge usa padronização ajustada dentro de cada janela. O menor MAE médio escolhe
os parâmetros e a família. O intervalo de seis dias protege a disponibilidade
dos rótulos. A receita selecionada é reajustada no desenvolvimento e avaliada
retrospectivamente em 2025, período já consultado pelo projeto.

O comando grava `search_trials.csv`, `metrics.csv`, `predictions.csv`,
`manifest.json` e `model.joblib` em uma nova pasta. O
[notebook de métricas](notebooks/03_model_metrics.ipynb) abre por padrão a execução
AutoML mais recente. O registro no MLflow é uma etapa explícita após a revisão.

## Importar uma avaliação anterior no MLflow

O comando `register-model` importa uma execução já avaliada. Informe a pasta em
`reports/metrics/` que contém `manifest.json`, `metrics.csv` e o `model.joblib`
gerado pelo treino. A importação reutiliza o pipeline ajustado, os folds de
validação e o teste congelado daquela execução. O run inclui parâmetros, hashes,
métricas, figuras disponíveis e o pipeline com a assinatura de inferência.

No ambiente virtual, instale as dependências de tracking. Aplique a migração ao
PostgreSQL indicado em `DATABASE_URL` para criar a tabela `model_registrations`.

```powershell
python -m pip install -e ".[tracking]"
alembic upgrade head
```

Para registrar no **DagsHub**, configure `DAGSHUB_REPO_OWNER`, `DAGSHUB_REPO_NAME`
e `DAGSHUB_USER_TOKEN` no ambiente ou no `.env` local. Use um token com acesso de
escrita ao repositório de destino. Substitua `<execução>` pelo nome da pasta.

```powershell
weather-forecast register-model "reports/metrics/<execução>" --backend dagshub
```

Para usar **MLflow local**, execute o mesmo comando com `--backend local`. O catálogo
SQLite fica em `.local/mlflow/mlflow.db` e os artefatos em `.local/mlflow/artifacts/`.
O argumento `--backend` tem precedência sobre `TRACKING_BACKEND`. O padrão é `local`.
O experimento padrão é `weather-forecast-next-day` e pode ser configurado com
`MLFLOW_EXPERIMENT_NAME`. A opção `--name` define o nome no Model Registry e tem como
padrão `aracaju-temperature-max-next-day`.

O comando recarrega a versão registrada, confere as previsões com as do pipeline
original e retorna o ID do run, a URI de tracking e a URI numérica do modelo
(`models:/<nome>/<versão>`). O PostgreSQL associa essa URI e o run ao SHA-256 do
pacote. Para ativar na API um modelo importado para o DagsHub com esse comando,
defina `MLFLOW_MODEL_NAME` com o nome utilizado no registro e `MLFLOW_MODEL_VERSION`
com o número retornado. A API verifica o pacote antes de carregar a versão.

## API de previsão

Para preparar uma instalação usando apenas Docker, execute na raiz do projeto
com um `.env` local criado a partir de `.env.example`. O serviço `tools`
executa as migrações sob demanda. O volume do PostgreSQL preserva o histórico.

```powershell
docker compose run --rm --build tools
docker compose up -d --no-build api
```

Em um banco novo, execute `docker compose run --rm tools weather-forecast backfill`
para carregar o histórico da Open-Meteo. Use `docker compose run --rm tools weather-forecast train`
para gerar uma execução em `reports/metrics/` e
`docker compose run --rm tools weather-forecast incremental` para atualizar as
observações. Apenas o serviço de ferramentas monta os relatórios.

### Imagem publicada e configuração de produção

O Compose de produção reutiliza a imagem da API para executar as migrações.
O PostgreSQL usa a imagem oficial, fica na rede interna e tem volume persistente.
Configure em `WEATHER_IMAGE` a tag versionada ou o digest da imagem publicada.
Use credenciais próprias do ambiente, uma conta de migração e uma conta de API
com as permissões descritas abaixo. Os tokens do DagsHub são fornecidos apenas
em runtime. Para migrar e iniciar, use Compose 2.24.4 ou mais recente.

```powershell
docker compose -f compose.yaml -f compose.production.yaml run --rm tools
docker compose -f compose.yaml -f compose.production.yaml up -d api
```

A API escuta no loopback do host. Um serviço público exige um proxy com HTTPS
e controle de acesso à emissão de previsões. O proxy pode verificar `/ready`
para encaminhar tráfego somente após a API carregar a versão aprovada.

No Linux, crie `reports/metrics` como seu usuário antes de subir o Compose
(`mkdir -p reports/metrics`). Para gravar o treino com o proprietário do
diretório, use `docker compose run --rm --user "$(id -u):$(id -g)" tools weather-forecast train`.
O serviço da API roda com UID 10001. O Compose local usa as credenciais do banco
de desenvolvimento por padrão. Para uma conta dedicada com permissões mínimas,
configure `API_DB_USER` e `API_DB_PASSWORD`, conceda leitura nas cinco tabelas
de ingestão e previsão e inserção em `model_versions`, `feature_snapshots` e
`model_predictions`. A conta de migração precisa ser proprietária das tabelas.

A documentação interativa fica em [Swagger UI](http://127.0.0.1:8000/docs)
quando a API está em execução. O fuso, a localização e a janela de disponibilidade
vêm de `configs/data.yaml`. Para usar outra configuração compatível no Compose,
salve-a em `configs/`, defina `WEATHER_DATA_CONFIG` com o caminho e use o
mesmo arquivo no CLI com `weather-forecast --data-config <caminho> train`.

| Método e rota | Uso |
| --- | --- |
| `GET /health` | Verifica se o processo HTTP responde. |
| `GET /ready` | Retorna 200 quando a versão selecionada está carregada e o esquema do PostgreSQL está acessível. |
| `GET /v1/model` | Identifica o modelo carregado, o hash do conjunto de dados do experimento e as features. |
| `POST /v1/forecasts` | Emite a máxima de amanhã em °C a partir do histórico elegível. |
| `GET /v1/forecasts?target_date=AAAA-MM-DD` | Lista as previsões emitidas para a data. |
| `GET /v1/forecasts/{prediction_id}` | Recupera a emissão original pelo UUID. |

### Registro e ativação do XGBoost

1. No DagsHub, abra o repositório que hospedará os experimentos. Configure em
   `.env` o `DAGSHUB_REPO_OWNER`, `DAGSHUB_REPO_NAME` e `DAGSHUB_USER_TOKEN` de um
   colaborador com escrita. Se o token pertencer a outro usuário, defina também
   `DAGSHUB_USERNAME`. O cliente usa o endpoint
   `https://dagshub.com/<owner>/<repo>.mlflow` para tracking e registro e o
   armazenamento padrão de artefatos do experimento no DagsHub.
2. Para publicar **a execução já validada**, use o comando abaixo com a pasta que
   contém `model.joblib`, `manifest.json`, `metrics.csv` e `predictions.csv`.
   Ele confere o SHA-256 do pacote e registra o pipeline sem repetir o treino.
   Relatórios antigos sem `model.joblib` exigem uma execução de
   `weather-forecast train`. O treino já registra o modelo ao terminar.

   ```powershell
   docker compose run --rm --build tools weather-forecast register --run-dir reports/metrics/<execução>
   ```

3. O registro grava em `registry.json` o run ID, o hash e uma URI como
   `models:/aracaju-maxima-xgboost/3`. Depois de revisar a execução, defina
   `MLFLOW_MODEL_VERSION=3` no `.env`, substituindo 3 pela versão real. O
   nome padrão é `aracaju-maxima-xgboost`. Se o registro usar outro nome,
   preencha `MLFLOW_MODEL_NAME` com o nome retornado. No
   Compose, `DAGSHUB_API_TOKEN` e `DAGSHUB_API_USERNAME` permitem usar outra
   credencial com leitura na API.
4. Aplique a migração e suba a API. A rota de metadados exibe a URI, run ID,
   hash do artefato e endpoint do tracking. Para voltar a uma versão anterior,
   atualize o nome e o número no ambiente e recrie o serviço.

   ```powershell
   docker compose run --rm --build tools
   docker compose up -d --build api
   Invoke-RestMethod http://127.0.0.1:8000/ready
   Invoke-RestMethod http://127.0.0.1:8000/v1/model
   ```

A API confere o hash antes de desserializar, valida o contrato de features e
mantém o modelo carregado em memória. Se o download ou a validação falhar,
a emissão e a prontidão retornam **503**. O histórico continua consultável
com o banco disponível. A versão operacional das novas emissões identifica a
combinação repositório, versão registrada e run. O campo `model_sha256` identifica os bytes.

No ambiente virtual, os mesmos comandos `weather-forecast register` e
`alembic upgrade head` estão disponíveis. Inicie a API com
`python -m uvicorn weather_forecast_mlops.api.main:app` na raiz do projeto.
Para testes do treino, `TRACKING_BACKEND=local` usa um MLflow isolado em
`MLFLOW_LOCAL_DIR` (padrão `mlruns/`). A API exige o backend DagsHub.

### Emissão e consulta pelo PowerShell

```powershell
$base = 'http://127.0.0.1:8000'
$amanha = python -c "from datetime import datetime, timedelta; from zoneinfo import ZoneInfo; print(datetime.now(ZoneInfo('America/Maceio')).date() + timedelta(days=1))"
$previsao = Invoke-RestMethod -Method Post -Uri "$base/v1/forecasts" `
    -ContentType 'application/json' -Body (@{target_date=$amanha} | ConvertTo-Json)
Invoke-RestMethod "$base/v1/forecasts/$($previsao.prediction_id)"
```

A emissão abre às **09h de Aracaju**. `issued_at` registra a emissão efetiva e
`feature_cutoff_at` fixa o corte às 09h. A carga dos oito dias de referência
precisa estar concluída até o corte, inclusive o último dia elegível (D−6).
Uma nova edição do dado recebida após o corte torna aquela linha inelegível.
Mantenha a coleta incremental em dia antes de emitir a previsão.

A primeira emissão retorna **201** e o cabeçalho `Location`. Repetições com o
mesmo local, data e versão retornam **200** e o mesmo UUID. O PostgreSQL guarda
o valor, as features, seu hash e o vínculo com a versão. A API retorna **409**
quando a data, o horário ou a disponibilidade dos dados impede a emissão,
**422** para entradas inválidas e **404** ao consultar um UUID inexistente.

## Protocolo inicial

- **Disponibilidade.** Para uma previsão emitida no dia D, o alvo é D+1 e as
  features meteorológicas vão até D−6. O atraso de seis dias é uma hipótese
  conservadora em relação ao atraso de cinco dias informado para ERA5.
  Usamos a versão do histórico disponibilizada no momento da coleta. Revisões
  posteriores limitam a reprodução da informação disponível em cada emissão histórica.
- **Features.** Última máxima e mínima elegíveis, máxima uma semana antes da
  última disponível, média móvel de máximas, soma de chuva em sete dias e
  posição no calendário anual. Os dois modelos recebem as mesmas features.
- **Modelos.** XGBoost e Random Forest com receitas iniciais fixadas em
  `configs/train.yaml`. As referências usam a máxima mais recente disponível
  (persistência) e a máxima da mesma data do ano anterior (sazonal).
- **Validação.** Três janelas sequenciais de 365 dias permitem avaliar cada
  estação com treino crescente. Seis dias são excluídos entre treino e avaliação
  para respeitar a disponibilidade do rótulo. O MAE médio no
  backtesting compara as receitas. O XGBoost selecionado é reajustado no histórico elegível
  e avaliado no período reservado de 2025, junto das referências.
- **Métricas.** MAE, RMSE e viés (previsto menos referência), em °C, com período
  e denominador. O teste de 2025 deve permanecer reservado para a receita
  congelada. Mudanças orientadas por ele pedem um novo período de confirmação.

Cada execução gera uma pasta em `reports/metrics/` com métricas por janela,
previsões retrospectivas e um manifesto com parâmetros, versões, cortes e hash
do dataset. O arquivo `model.joblib` contém o pipeline reajustado que produziu as
previsões do teste. Seu SHA-256 consta em `manifest.json`, na chave `model_sha256`.
Os relatórios gerados antes da implementação da API contêm apenas as saídas retrospectivas.

### Primeira execução com ERA5

Foram carregados 2.192 dias. A validação avaliou 1.095 previsões por candidato
ou referência. O teste reservado de 2025 avaliou 365 previsões por série.

| Candidato ou referência | MAE médio da validação (°C) | MAE no teste de 2025 (°C) |
| --- | ---: | ---: |
| XGBoost | 0,87 | 0,89 |
| Random Forest | 0,88 | — |
| Persistência | 1,05 | 1,07 |
| Sazonal anual | 1,21 | 1,19 |

O XGBoost foi selecionado pelo MAE da validação. As métricas foram calculadas
contra a reanálise ERA5. A execução local está em
`reports/metrics/20261122T221726Z-f5ec6ee3/`.

## Notebooks e verificações

Abra a interface com `.venv\Scripts\jupyter-lab.exe` no Windows ou `jupyter lab`
no Linux/macOS após carregar o histórico e executar `weather-forecast train`.
Use o kernel Python da `.venv`. O EDA e o treinamento leem o `.env` da raiz do
repositório mesmo quando o Jupyter inicia em `notebooks/`. Para reabrir o EDA,
mantenha em execução o PostgreSQL indicado em `DATABASE_URL`.

- [01 — Exploração](notebooks/01_eda.ipynb) lê o PostgreSQL e examina o histórico de desenvolvimento.
- [02 — Treinamento](notebooks/02_model_training.ipynb) explica o desenho e permite disparar o experimento explicitamente.
- [03 — Métricas](notebooks/03_model_metrics.ipynb) lê os relatórios de validação e teste.
- [04 — Erros](notebooks/04_error_analysis.ipynb) analisa meses e extremos do teste congelado.

Os notebooks de métricas e erros leem o relatório mais recente por padrão.
Defina a variável `WEATHER_REPORT_RUN` com o caminho de uma execução para
reproduzir uma análise específica. Os gráficos são salvos em `reports/figures/`.

```bash
python -m ruff check .
python -m ruff format --check .
python -m pytest
```

Para rodar a integração, aponte `WEATHER_TEST_DATABASE_URL` para um banco de
testes dedicado. O teste usa um schema temporário isolado. Sem essa variável,
apenas os testes unitários são executados.

## Dados e licenciamento

A reanálise ERA5 vem do Copernicus Climate Change Service (C3S).
O projeto valida e transforma a série em atributos e métricas para o experimento.
A licença dos dados é [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
e o acesso ao endpoint público segue os [termos da API](https://open-meteo.com/en/terms).

[Weather data by Open-Meteo.com](https://open-meteo.com/) ·
[Documentação da API histórica](https://open-meteo.com/en/docs/historical-weather-api) ·
[Créditos e licença da Open-Meteo](https://open-meteo.com/en/license).
O código autoral usa a [licença MIT](LICENSE).
