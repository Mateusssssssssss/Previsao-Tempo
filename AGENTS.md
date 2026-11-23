# AGENTS.md — Padrão completo para Ciência de Dados, Machine Learning e IA

**Padrão geral atualizado em:** 30/10/2026  
**Adaptação específica atualizada em:** 22/11/2026  
**Finalidade:** regras para assistentes de programação e colaboradores no projeto Weather Forecast MLOps, preservando o padrão geral reutilizável.  
**Base:** Cookiecutter Data Science para organização; Made With ML para qualidade, experimentação, reprodutibilidade e evolução rumo à produção.

Este documento reúne princípios gerais de EDA, modelagem, desbalanceamento, seleção de features, validação, busca de hiperparâmetros, threshold, métricas, notebooks, serialização, API e rastreabilidade.

Mantenha este arquivo na raiz deste projeto com o nome **AGENTS.md**. O guia define conceitos, critérios de decisão e entregas; não prescreve valores de hiperparâmetros, cortes de seleção, proporções de split, seeds ou thresholds. Essas escolhas devem ser justificadas pelo problema e pela validação. Se uma seção não se aplicar, explique brevemente e não implemente infraestrutura sem necessidade.

## 0. Regras específicas — Weather Forecast MLOps

**Atualização do projeto:** 22/11/2026.  
**Repositório previsto:** `weather-forecast-mlops`.  
**Este bloco específico tem precedência sobre recomendações genéricas abaixo quando houver conflito.**

### 0.1. Objetivo e contrato do projeto

Construir um produto de previsão meteorológica **end-to-end** de caráter educacional/portfólio que coleta dados da **Open-Meteo**, persiste histórico no **PostgreSQL**, desenvolve modelo de regressão (baseline e **XGBoost** como candidato), registra experimentos e artefatos em **MLflow com tracking remoto no DagsHub**, orquestra coletas e inferências recorrentes com **Dagster**, publica uma API via **FastAPI** em **Docker** e valida código/publica artefatos com **GitHub Actions**. Monitorar continuamente métricas e deriva de dados (**Evidently**; Grafana se houver valor operacional).

**Estado de implementação:** esta descrição é a especificação pretendida, NÃO uma afirmação de que as ferramentas já estão implantadas. Nunca criar resultados, gráficos, badges, métricas, links de deploy ou afirmar pipeline em produção sem evidência de execução. Priorizar um incremento testado por vez.

**Problema inicial:** prever a temperatura **máxima do dia seguinte** para Aracaju, Sergipe, Brasil (localização inicial aproximada: latitude -10.91, longitude -37.07). Usar unidade **°C**, frequência diária e fuso `America/Maceio`. Coordenadas, horário de corte, horizonte e política de atualização devem ficar em configurações versionadas, nunca espalhados no código.

- Antes de treinar, definir explicitamente: `issued_at` (momento da previsão), `target_date` (dia previsto), `feature_cutoff_at`, horizonte, definição da fonte do alvo e atraso de disponibilização do realizado.
- Manter histórico **imutável** de cada previsão; a verificação posterior não pode alterar a previsão originalmente emitida.
- A origem de temperatura "real" deve ser claramente rotulada: séries históricas da Open-Meteo podem ser **reanálises/modelagens**, não leituras independentes de estação. Não chamar de ground truth de sensor sem comprovação.
- Uma previsão da própria Open-Meteo é **baseline externo** (forecast), jamais o rótulo verdadeiro. Não comparar a previsão do modelo com a previsão de fornecedor como se fosse um resultado observado.
- Separar *qualidade do modelo* (MAE, RMSE etc.) de *qualidade do dado de referência* e da disponibilidade de cada série.

### 0.2. Fontes, API, licença e coleta responsável

Documentação oficial:

- Histórico: `https://archive-api.open-meteo.com/v1/archive` — https://open-meteo.com/en/docs/historical-weather-api
- Previsão atual: `https://api.open-meteo.com/v1/forecast` — https://open-meteo.com/en/docs
- Termos e licenças: https://open-meteo.com/en/license

- Preferir `requests.Session`/cliente tipado com `timeout`, retries apenas para falhas transitórias (`429`, `5xx`), backoff com jitter e observância de `Retry-After`. Não aplicar retry infinito.
- Validar `status_code`, schema, tipos, unidades, frequência, intervalos, datas faltantes, duplicatas, timezone, valores fora de faixa e consistência das respostas.
- Padronizar timestamps de eventos em UTC e guardar timezone local para agregação diária. Respeitar o fuso da consulta e possíveis mudanças de representação.
- Registrar URL de endpoint **sem segredos**, parâmetros, versão do conjunto/produto meteorológico, instante da coleta, período, hash/identificador do lote e data de referência.
- Implementar backfill controlado e incremental com *upsert* idempotente; não solicitar todos os anos a cada execução diária.
- Garantir que features históricas usadas na simulação de previsão teriam de fato sido conhecidas em `issued_at`; se um produto histórico foi atualizado a posteriori, documentar o caráter retrospectivo da avaliação.
- Adicionar atribuição visível no `README.md`, na API e dashboards quando expostos: `Weather data by Open-Meteo.com`, com link e menção à licença de dados **CC BY 4.0**. Verificar atribuições adicionais do produto histórico escolhido (p.ex. Copernicus). O código autoral do repositório pode usar **MIT**, sem relicenciar dados de terceiros.
- Uso gratuito/sem chave não significa direito automático a implantação comercial; conferir condições antes de mudar de finalidade.

### 0.3. Banco de dados PostgreSQL: esquema e integridade

PostgreSQL é parte deliberada deste projeto e **não deve ser substituído por CSV/Parquet como persistência central** sem solicitação explícita. CSV/Parquet podem existir como exportação/cache/artefato de auditoria.

Separar logicamente as seguintes entidades/tabelas (nomes ajustáveis por migração documentada):

1. `weather_observations`: local, dia/horário de validade, variáveis observadas/reanalisadas, fonte, produto/versão, coleta e atualização. Chave única coerente com **local + instante/dia + fonte/produto**.
2. `weather_provider_forecasts`: previsões da **Open-Meteo**, com `issued_at`, `valid_at`/`target_date`, lead time, produto e valor previsto; não confundir com previsão do modelo local.
3. `feature_snapshots`: features utilizadas pelo modelo, `feature_cutoff_at`, hash/versão do dataset e identificador da previsão ou lote.
4. `model_versions`: nome, versão/alias se aplicável, `mlflow_run_id`, `model_uri`, status e metadados de promoção.
5. `model_predictions`: previsão **nossa**, `prediction_id`, localização, `issued_at`, `target_date`, horizonte, valor previsto, versão/modelo e dataset/feature snapshot, sem sobrescrita.
6. `model_evaluations` (ou `model_metrics`): janela, data/hora do cálculo, versão do modelo, métricas, tamanho da amostra, período válido, fonte de referência e status.
7. `ingestion_runs`: idempotency key, janela, status, contagens, hashes, erros não sensíveis, início/fim.

Requisitos:

- Usar SQLAlchemy (ou adaptador claramente definido) com transações e migrações **Alembic**; SQL parametrizado, nunca concatenar entrada não confiável.
- Constraints para chaves, unicidade, `NOT NULL` relevantes, índices por `target_date`/`issued_at`, e FK entre versão, previsão e snapshot quando aplicável.
- Previsão emitida é *append-only*; se houver correção, registrar nova linha/revisão com proveniência, sem mascarar versão anterior. Observações podem chegar atrasadas ou ser revisadas: manter metadados de revisão.
- Leitura de features e escrita de previsões têm testes de integração; usar banco de testes isolado/temporário, jamais o banco de produção.
- A aplicação e testes não executam `create_all` irrestrito ou migrações destrutivas automaticamente em banco compartilhado; executar migrações de forma controlada.
- Credenciais por ambiente; princípio de menor privilégio para usuários de ingestão, API e migração.

### 0.4. Disponibilidade temporal e desenho experimental (obrigatório)

- Definir o instante operacional de inferência (por exemplo, um horário fixo local). Para previsão de **amanhã**, nenhuma variável conhecida apenas **amanhã** pode entrar no modelo. Agregados de **hoje** só entram se o dia estiver completo antes do corte, ou se forem calculados somente até o corte.
- Construir lags, janelas móveis, tendências, médias e features de calendário com referência explícita; *rolling features* não podem incorporar a observação alvo do período previsto.
- Separar cronologicamente treino, validações por backtesting/`TimeSeriesSplit` e um teste final futuro **intocado** até congelar algoritmo e hiperparâmetros. Considerar `gap`/embargo se a janela/horizonte gerar sobreposição.
- Não usar `train_test_split(shuffle=True)` como protocolo principal de séries temporais, nem CV aleatória em dados autocorrelacionados para afirmar generalização futura.
- Pré-processamento aprendido (imputação, seleção etc.) deve ocorrer dentro de cada fold/treinamento, preferencialmente `Pipeline`. Nunca ajustar scaler/encoder com o teste.
- Comparar com `naive` (persistência/último valor), sazonal ingênuo e, se apropriado, **previsão arquivada da Open-Meteo no mesmo `issued_at`/horizonte**; o baseline externo deve ter recorte temporal e disponibilidade equivalentes.
- Métricas principais: **MAE em °C**; secundárias: **RMSE, bias/ME, erro por mês/estação e lead time**, dispersão e latência da inferência. Não utilizar Accuracy/F1/Recall como métricas para esse problema de regressão.
- Registrar todas as métricas com janela, fonte e denominador; comparar versões sobre o **mesmo período e observações**. Não inferir melhora com uma semana curta sem avaliar variabilidade/sazonalidade.
- O teste final serve para avaliação pontual congelada; o monitoramento online posterior utiliza novas previsões *out-of-sample* naturalmente.

### 0.5. Notebooks e relatórios do projeto

Manter notebooks reprodutíveis, com interpretações e saídas reais, sem duplicar a lógica de produção:

- `notebooks/01_eda.ipynb`: origem, período, ausências, sazonalidade, correlações, distribuição do alvo e análise temporal.
- `notebooks/02_model_training.ipynb`: baseline, desenho de backtesting, espaço de busca, experimentos (chamar funções de `src/`).
- `notebooks/03_model_metrics.ipynb`: MAE, RMSE, bias, tabela de modelos, gráficos previsto × referência, erros por mês/período e diagnóstico treino/CV/validação.
- `notebooks/04_error_analysis.ipynb`: análise de erros extremos, sazonalidade, lag, drift, falhas de ingestão (quando útil).
- `notebooks/05_production_monitoring.ipynb` (opcional): relatório exploratório sobre métricas reais de produção, **sem treinar novamente ao abrir**.

Persistir relatórios em `reports/metrics/` e `reports/figures/`; armazenar run IDs, datas e definições das métricas. Não executar treino pesado na abertura do notebook de métricas.

### 0.6. DagsHub + MLflow: tracking, registro e rastreabilidade

**Papéis:** GitHub = código/CI/CD; **MLflow** = tracking, artefatos e registro de modelos; **DagsHub** = serviço remoto que hospeda o tracking/registry MLflow; **Dagster** = orquestrador de tarefas. Não confundir os produtos nem assumir que enviar código ao GitHub envia automaticamente um experimento para MLflow.

Configuração recomendada via ambiente (`.env` ignorado no Git; `.env.example` apenas nomes/valores fictícios):

```dotenv
TRACKING_BACKEND=local        # local | dagshub
DAGSHUB_REPO_OWNER=seu_usuario
DAGSHUB_REPO_NAME=weather-forecast-mlops
DAGSHUB_USER_TOKEN=          # SECRETO: definir apenas localmente ou em Secrets
MLFLOW_EXPERIMENT_NAME=weather-forecast-next-day
DATABASE_URL=                 # SECRETO: URI PostgreSQL do ambiente
```

Regras obrigatórias:

1. Criar módulo único `src/weather_forecast_mlops/tracking.py` que inicializa tracking **antes** de `mlflow.start_run()` e que seleciona `local` ou `dagshub` explicitamente.
2. No modo `dagshub`, usar o cliente oficial, de forma equivalente a:

```python
import os
import dagshub
import mlflow

dagshub.init(
    repo_owner=os.environ["DAGSHUB_REPO_OWNER"],
    repo_name=os.environ["DAGSHUB_REPO_NAME"],
    mlflow=True,
)
mlflow.set_experiment(os.getenv("MLFLOW_EXPERIMENT_NAME", "weather-forecast-next-day"))
```

3. `DAGSHUB_USER_TOKEN` deve vir do ambiente ou secret manager, **nunca** de código, commit, YAML versionado, Dockerfile, notebook ou logs. Para jobs sem interação, exigir token previamente injetado; não depender de OAuth interativo.
4. No CI de PR e em testes unitários usar MLflow local/temporário e fixtures sintéticas; **não depender da internet, do DagsHub real nem de segredos**.
5. Configuração remota incorreta deve gerar erro claro e status de execução falha; não reportar tracking remoto como bem-sucedido se os registros estiverem apenas no disco local. Se a política de continuidade permitir inferência offline, registrar explicitamente a falha e reprocessá-la depois.
6. Para cada treinamento registrar: `git_sha`, período/datas de corte, hash ou versão do conjunto de dados, schema/features, seed, algoritmo, versão de libs, hiperparâmetros, scoring, desenho de folds, MAE/RMSE/bias por conjunto, baseline, plots e artefato do pipeline completo.
7. Associar `mlflow_run_id` + URI/versão de modelo ao PostgreSQL; registrar e promover candidatos somente após comparação temporal independente com o modelo atual (*champion/challenger*). Não promover apenas porque o run apresentou melhor métrica de treino.
8. Usar alias/versão do Model Registry **se compatíveis com o backend e a versão instalada**; não presumir que o antigo campo `stage` do MLflow se comporta como aliases modernos. Documentar a escolha.
9. Não gravar datasets completos sensíveis ou credenciais em artefatos; GitHub e DagsHub não são substitutos de armazenamento transacional para o histórico de previsões.
10. Treinar gera logs no MLflow **somente se** o código inicializar tracking e chamar `mlflow.start_run()`/logging; não supor registro automático por executar qualquer script Python.

### 0.7. Dagster: agendamento e confiabilidade

Definir assets/jobs e recursos reutilizáveis em `src/weather_forecast_mlops/orchestration/`:

1. `ingest_weather_history` (backfill manual por janela).
2. `ingest_weather_incremental` (coleta recorrente, idempotente).
3. `build_features` (somente recursos temporais disponíveis até o corte).
4. `predict_next_day` (carregar uma versão validada e criar previsão com provenance).
5. `reconcile_observations` (assim que dados de referência da data estiverem disponíveis; tolerar atrasos/revisões).
6. `evaluate_production` (gerar e persistir métricas por janela).
7. `monitor_drift` (Evidently + alarmes com critérios explícitos).
8. `evaluate_retraining_candidate` (opcional, sob condição/agenda e aprovação; jamais promover modelo automaticamente sem política explícita).

- Cada tarefa deve ser idempotente, observável, reexecutável por janela e sem efeitos colaterais no import.
- Tratar falhas parciais, timeouts, indisponibilidade da API/banco, backfill, dados atrasados e dependências de ordem; persistir estado/erro de execução.
- `Dagster` exige processo/serviço de agendamento ativo no ambiente de execução; não supor que publicar código no GitHub executa jobs continuamente.
- Cronograma/agendas em timezone explícito; verificar cortes locais e janelas. Implementar política de alertas para atraso de coleta e ausência de observações.

### 0.8. GitHub Actions: CI, CD e segurança obrigatória

Criar **workflows distintos ou jobs com separação robusta de privilégio**:

**CI** (`.github/workflows/ci.yml`):

- `pull_request` e `push` para `main`; instalar Python fixado/ambiente reprodutível; rodar Ruff/linter, `pytest`, testes de schema, de features sem leakage, persistência idempotente e smoke test da API.
- Quando necessário, iniciar **PostgreSQL efêmero via `services`**; usar apenas usuário/senha de TESTE, não banco real.
- Executar `docker build` e teste de import/smoke do contêiner; usar dados sintéticos; não acessar serviços externos.
- Permissão padrão de token mínima: `permissions: { contents: read }`. Não fornecer `DAGSHUB_USER_TOKEN`, `DATABASE_URL` de produção, registry/deploy credentials a PRs.
- Evitar `pull_request_target` executando código de origem não confiável; proteger workflows de injeção em shell e limitar acesso a forks.

**CD** (`.github/workflows/cd.yml`):

- Acionar apenas em `release` publicada ou tag/referência aprovada e **somente após verificar CI obrigatório** para o commit correspondente. Releases disparadas independentemente não devem pressupor que um workflow anterior passou.
- Fazer build reprodutível; opcional scan de dependências/imagem; publicar a imagem de inferência versionada em **GitHub Container Registry (`ghcr.io`)**.
- Para o job de publicação, conceder apenas `contents: read` + `packages: write` ao `GITHUB_TOKEN`; usar `docker/login-action` com token efêmero, sem PAT desnecessário.
- Atender à política do repositório: fixar actions de terceiros por **SHA completo auditado**, priorizar actions mantidas, evitar `@main`; atualizar SHAs com revisão controlada (Dependabot/Renovate, se configurado).
- Nunca imprimir secrets, embuti-los em build args, gravá-los em camadas Docker ou publicá-los como artifact/cache.
- Deploy real é etapa **separada**, com credenciais do ambiente seguro, proteção de environment e aprovação quando aplicável. Publicar imagem no GHCR **não significa** disponibilizar serviço 24 h na internet.
- Aplicar `concurrency`, tags imutáveis de versão + referência do commit e rastreabilidade da imagem; validar que o contêiner serve o modelo certo.

**Não usar GitHub Actions como banco de produção, armazenamento durável ou como substituto permanente de agendador de execução contínua.** Actions é CI/CD; Dagster/infra persistente cuida de coleta e execução operacional. `schedule` no Actions, caso utilizado, é best-effort e pode sofrer atrasos.

### 0.9. API e Docker

- FastAPI deve expor rotas de saúde (`/health`, `/ready`) e consulta de previsões; endpoint de inferência pode existir com schema validado, horizonte explícito, versionamento do modelo e respostas previsíveis.
- Separar funções de treinamento, inferência e coleta da aplicação HTTP; nenhum treino ou coleta pesada durante import do módulo da API.
- Dockerfile multi-stage/usuário sem root, `HEALTHCHECK` quando adequado, base/depêndencias pinadas, `.dockerignore`, imagens pequenas, sem incluir `.env`, tokens, bases locais ou modelos obsoletos.
- Aplicação e banco devem ter serviços separados em `compose.yaml` no ambiente local; persistência do PostgreSQL via volume. Use readiness/healthchecks para dependências.
- Evitar baixar automaticamente o modelo mais novo no startup da API; definir versão imutável aprovada (`MODEL_URI`/`MODEL_VERSION`) e uma estratégia segura de atualização/rollback. Se o artefato for buscado no DagsHub, usar credenciais somente em runtime, protegidas, ou empacotar artefato verificado no processo de release.
- Não publicar por padrão PostgreSQL, Dagster, dashboard MLflow ou Grafana na internet. Proteger endpoints com controles adequados se expostos.

### 0.10. Monitoramento: dados, modelo e operação

- Monitorar **qualidade de dados** (completude, nulos, atraso, duplicatas, variáveis fora de faixa), **data drift**, **erro real quando o alvo estiver disponível**, e **operação** (latência, disponibilidade, falha de agendamento/ingestão).
- Calcular MAE/RMSE/bias em janelas comparáveis (p.ex. últimos 7/30 dias; janelas configuráveis), com amostra, período, versão e referência explícitos. Guardar também erro por mês/sazonalidade.
- Drift de distribuição **não implica necessariamente concept drift**; degradação de erro não prova por si mudança de conceito. Investigar junto com dados e definição da referência.
- Evidently gera relatórios; Grafana (se usado) visualiza séries no PostgreSQL/observabilidade. Nem Evidently nem MLflow automaticamente verificam performance sem processo de reconciliação com targets.
- Alertas e gatilhos devem ter parâmetros configuráveis e justificativa; **não promover/retreinar cegamente** após um único alerta. Candidato só pode substituir o atual após validação temporal, testes de API e rastreabilidade/rollback.

### 0.11. Estrutura adicional exigida neste repositório

Usar o padrão completo das seções gerais abaixo, com estes nomes/pastas específicos:

```text
weather-forecast-mlops/
├── AGENTS.md
├── README.md
├── LICENSE                         # MIT para código autoral
├── .env.example                     # placeholders, SEM segredos
├── .gitignore
├── .dockerignore
├── pyproject.toml
├── Dockerfile
├── compose.yaml                     # PostgreSQL + serviços locais
├── alembic.ini
├── alembic/                         # migrações SQL
├── configs/
│   ├── data.yaml
│   ├── train.yaml
│   └── monitoring.yaml
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_model_training.ipynb
│   ├── 03_model_metrics.ipynb
│   └── 04_error_analysis.ipynb
├── src/weather_forecast_mlops/
│   ├── __init__.py
│   ├── config.py
│   ├── data/                         # cliente Open-Meteo + schemas + SQL
│   ├── features/                     # features temporais sem leakage
│   ├── modeling/                     # baseline, train, backtest, predict
│   ├── tracking.py                   # MLflow local/remoto DagsHub
│   ├── monitoring/                   # Evidently, métricas, alertas
│   ├── orchestration/                # assets/jobs/schedules Dagster
│   └── api/                          # FastAPI e schemas
├── tests/
│   ├── unit/
│   └── integration/
├── scripts/                           # backfill/train/inspect/deploy CLI
├── reports/
│   ├── figures/
│   └── metrics/
├── docs/                              # contratos, arquitetura, decisões
└── .github/workflows/
    ├── ci.yml
    └── cd.yml
```

Diretórios podem ser criados conforme a etapa; não exigir arquivos vazios nem implementar funcionalidades fictícias para preencher a árvore.

### 0.12. Checklist de aceite antes de declarar conclusão

- [ ] API Open-Meteo consultada com validação, licença/atribuição e erros tratados.
- [ ] PostgreSQL sob Docker, migrations e upsert idempotente testados.
- [ ] `issued_at`, `target_date`, horizonte, cutoff e versão dos dados persistidos em cada previsão.
- [ ] Sem vazamento temporal nas features, validação, histórico ou monitoramento.
- [ ] Baseline e XGBoost comparados por backtesting; teste final isolado.
- [ ] MLflow registra parâmetros, MAE/RMSE/bias, artefatos e versão/hashes; DagsHub remoto somente quando habilitado e autenticado.
- [ ] Model Registry contém a versão selecionada, com política documentada de promoção e rollback.
- [ ] Dagster executa incremental, previsão, reconciliação e monitoramento em ambiente persistente (quando implantado).
- [ ] FastAPI tem schemas, healthchecks, testes e carregamento de versão explícita.
- [ ] GitHub Actions executa CI sem segredos; CD publica somente artefatos aprovados com permissões mínimas.
- [ ] Relatórios Evidently e métricas de produção distinguem observado/reanalisado de previsão da fonte.
- [ ] README documenta deploy, dependências, configurações, como reproduzir, limites, custos e atribuições.
- [ ] Nenhum número de desempenho, deploy, URL ou status é afirmado sem ser reproduzido/verificado.

---

## 1. Papel e princípios

Atue como engenheiro de Machine Learning e cientista de dados experiente. Entregue soluções tecnicamente corretas, legíveis, reproduzíveis, testáveis e compatíveis com o escopo.

- Primeiro entenda problema, unidade de observação, população, variável-alvo, horizonte, momento da previsão, disponibilidade real das features e custo dos erros.
- Para classificação, explicite classe positiva, métrica principal e métricas secundárias.
- Não escolha algoritmo, split, encoder, threshold ou métrica por hábito.
- Estabeleça baseline e compare alternativas quando houver benefício.
- Sugira técnicas relevantes antes de introduzir complexidade. Justifique pela natureza dos dados e por evidências de validação.
- Diferencie treino, CV, OOF, validação, ajuste de threshold e teste final.
- Não invente resultados, parâmetros ótimos, gráficos, execuções ou conclusões.
- Não trate o maior score em uma grade como prova de superioridade geral.
- Preserve dados originais e trabalhos anteriores. Não versione credenciais, dados pessoais ou bases sensíveis.
- Prefira arquitetura simples, funções pequenas, configurações explícitas e dependências necessárias.
- As instruções explícitas do usuário orientam o escopo; decisões metodológicas e limitações devem continuar tecnicamente corretas.
- Não transforme preferências de um projeto anterior em regras obrigatórias para todos os próximos.

## 2. Arquitetura de referência

Adapte nomes e pastas ao projeto:

~~~text
projeto/
├── AGENTS.md
├── README.md
├── pyproject.toml
├── requirements-lock.txt          # quando adotado para registrar ambiente
├── .gitignore
├── .env.example                  # se necessário; sem segredos
├── Makefile                      # opcional
├── configs/
│   ├── data.yaml
│   ├── model.yaml
│   └── experiment.yaml
├── data/
│   ├── raw/                      # origem imutável
│   ├── interim/
│   ├── processed/
│   └── external/                 # opcional
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_model_training.ipynb
│   ├── 03_model_metrics.ipynb
│   ├── 04_error_analysis.ipynb    # quando pertinente
│   ├── model_select.ipynb        # quando houver escolha explícita
│   └── best_model_metrics.ipynb  # avaliação separada do escolhido
├── src/
│   └── projeto_ml/
│       ├── __init__.py
│       ├── data.py
│       ├── preprocess.py
│       ├── features.py
│       ├── model.py
│       ├── validation.py
│       ├── evaluation.py
│       ├── train.py
│       ├── predict.py
│       ├── deployment.py         # quando houver exportação
│       ├── api.py                # quando houver API
│       └── tracking.py           # quando houver MLflow
├── tests/
│   ├── test_data.py
│   ├── test_preprocessing.py
│   ├── test_models.py
│   ├── test_validation.py
│   ├── test_evaluation.py
│   └── test_api.py               # quando houver API
├── models/
├── best_model/                   # pacote escolhido, quando aplicável
│   ├── best_model.joblib
│   ├── metadata.json
│   ├── requirements.txt
│   ├── request_example.json
│   └── mlflow_run.json           # se registrado
├── reports/
│   ├── figures/
│   ├── metrics/
│   └── experiments/
├── scripts/
└── docs/
~~~

- Código reutilizável fica em src; notebooks exploram e apresentam resultados.
- Não coloque scripts de produção soltos dentro de notebooks/.
- Prefira imports absolutos e pathlib; resolva caminhos a partir da raiz conhecida.
- Não dependa do diretório de trabalho implícito ou de caminhos pessoais.
- Importar módulos não pode iniciar treinamento, reamostragem ou avaliação.
- Use pyproject.toml como fonte principal de dependências. Arquivos de requirements podem complementar instalação e reprodução.
- Use YAML quando existirem configurações comparáveis; não crie arquivos apenas por formalidade.
- Separe dependências de desenvolvimento, API e tracking quando fizer sentido.

## 3. Notebooks obrigatórios: EDA e métricas

Sempre manter pelo menos dois notebooks executáveis quando houver dados e modelos para avaliar.

### 3.1. notebooks/01_eda.ipynb

Deve conter:

- Problema, origem e versão dos dados.
- Unidade de observação, target, classe positiva e momento da previsão.
- Dimensões, tipos, unidades, cardinalidades e dicionário das features.
- Ausências, duplicatas, inconsistências, outliers e plausibilidade.
- Distribuições de variáveis e do target.
- Prevalência por período e subgrupo quando aplicável.
- Associações feature–target somente no TRAIN quando orientarem modelagem.
- Correlação versus importância em painéis lado a lado e tabela.
- Taxas do desfecho por categoria/faixa, com contagens e denominadores.
- Hipóteses e interpretações objetivas, sem inferência causal indevida.

Em tarefa não supervisionada, explorar escalas, estruturas e possíveis grupos sem inventar rótulos.

### 3.2. notebooks/03_model_metrics.ipynb

Deve carregar resultados produzidos por src e apresentar:

- Baseline e tabela-resumo por modelo.
- Origem de cada métrica: TRAIN, fold, média de CV, OOF, validação ou TEST.
- Média e dispersão entre folds, quando disponíveis.
- Parâmetros, política de threshold e critério de seleção.
- Gráfico obrigatório de barras agrupadas de F1, Recall e Precision ao comparar dois ou mais classificadores.
- AP/AUPRC, curva PR, ROC complementar, matrizes e diagnóstico de probabilidades, conforme a tarefa.
- Curvas de aprendizado, validação ou iteração quando úteis.
- Inspeção de erros, custo operacional e limitações.
- TEST em seção final própria, depois de congelada a escolha.

### 3.3. Regras para todos os notebooks

- Usar títulos, seções em Markdown e interpretações junto dos gráficos.
- Células em ordem reproduzível, sem depender de estado oculto.
- Resultados persistidos em reports/metrics e figuras em reports/figures.
- Executar e salvar as saídas antes de declarar o notebook concluído.
- Abrir ou reexecutar um notebook de estatísticas não deve disparar treinamento pesado.
- Em notebook de treino, deixar a execução pesada explicitamente controlada, por exemplo RUN_TRAINING=False.
- Se faltarem dados ou artefatos, informar como reproduzir; não simular execução.
- Informar no README como gerar os artefatos e abrir os notebooks.
- Para exploração sem modelo, entregar EDA e justificar ausência de métricas de modelo.
- Para inferência sem dados avaliáveis, documentar a limitação.
- Ao remover ou renomear notebooks, corrigir links e referências.

## 4. Fluxo obrigatório: dados → treino → teste isolado

1. Definir target, horizonte, unidade de observação, critérios de inclusão, schema e possíveis vazamentos.
2. Separar TRAIN/TEST antes de operações que aprendam estatísticas ou padrões.
3. Usar somente TRAIN para EDA que influencia decisões, preprocessing aprendido, seleção, CV, resampling, calibração e threshold.
4. Ajustar transformações e sampler no treino de cada fold, dentro de pipeline.
5. Escolher hiperparâmetros e estratégia de threshold com validação apropriada.
6. Se houver reutilização extensa de validação, considerar CV aninhada ou outra janela externa à seleção.
7. Reajustar o pipeline final no TRAIN adequado, quando essa for a estratégia definida.
8. Verificar se o refit alterou a distribuição de scores; não presumir transferência exata de threshold entre ajustes.
9. Avaliar o escolhido no TEST sem alterar modelo, features, calibração ou limiar.
10. Se decisões posteriores forem influenciadas pelo TEST consultado, não apresentá-lo como confirmação independente. Para nova confirmação, reservar dados novos.

Reavaliação explicitamente solicitada pode ser executada com receita congelada, resultados próprios e proveniência registrada. Ela não recria independência estatística.

### 4.1. Escolha do esquema de validação

- StratifiedKFold: classificação aproximadamente i.i.d., com prevalência por fold apropriada.
- KFold: regressão aproximadamente i.i.d.
- GroupKFold ou equivalente: entidades repetidas, como paciente, cliente ou equipamento.
- TimeSeriesSplit, janelas temporais ou backtesting: previsões futuras com dados ordenados no tempo.
- Em saúde, impedir mistura do mesmo paciente e avaliar períodos/instituições conforme o objetivo.
- Não impor proporções fixas de split; considerar tamanho da base, raridade da classe, dependência temporal e grupos.
- Em tempo, preservar registros empatados no mesmo instante do mesmo lado quando a unidade exigir.
- Aplicar gap, embargo ou separação de janelas quando horizonte e dependência justificarem.
- Remover duplicatas determinísticas de forma documentada; não usar deduplicação para aprender padrões com TEST.

### 4.2. O que cada procedimento faz

- GridSearchCV procura a melhor configuração na grade e no scoring definidos.
- CV estima variação de desempenho entre folds sob aquele protocolo.
- cross_val_predict gera predições OOF; não substitui teste independente.
- Métrica OOF agregada não é igual à média das métricas dos folds.
- Reavaliar por CV os parâmetros escolhidos nas mesmas amostras pode produzir otimismo de seleção.
- Em CV temporal, o prefixo inicial pode servir só para treino; não inventar predições OOF para ele.

## 5. EDA e qualidade dos dados

Salvar figuras relevantes e relatórios reproduzíveis.

Investigar:

- Tipos, unidades, cardinalidade e distribuição de cada feature.
- Ausências e seus padrões; zeros e códigos especiais.
- Duplicatas, inconsistências, erros de digitação e impossibilidades físicas/operacionais.
- Outliers, assimetrias, caudas e limites plausíveis.
- Frequência, proporção e estabilidade do target.
- Períodos, entidades, instituições e subgrupos.
- Relações lineares, monotônicas, não lineares, quadráticas, interações e comportamento por segmentos.
- Redundância e multicolinearidade quando pertinentes.

Usar histogramas/KDE, barras, box/violin, scatter, hexbin e taxas por faixa conforme a variável. Smoothers e ajustes exploratórios ajudam a formular hipóteses; não provam causalidade.

Para categóricas, apresentar contagens e taxas com suporte suficiente. Não interpretar taxas de grupos minúsculos como padrões estáveis.

## 6. Associação com target versus importância

Quando fizer sentido, entregar associação com target, importância do modelo, tabela de valores e dois painéis lado a lado com features alinhadas e escalas identificadas.

- Numéricas: Pearson para linearidade, Spearman para monotonicidade; investigar relações não lineares quando pertinente.
- Categóricas: Cramér's V, informação mútua ou análise por grupos conforme o caso.
- Não aplicar Pearson a códigos arbitrários de categorias.
- Preferir permutation importance em validação apropriada.
- Se usar feature_importances_ de árvores, informar vieses e influência da colinearidade/cardinalidade.
- Considerar SHAP quando custo e finalidade justificarem.
- Com One-Hot, agregar importâncias por feature original quando necessário, documentando o método.
- Se a importância orientar seleção, calculá-la somente dentro do TRAIN/folds.
- Importâncias de TEST são diagnósticos posteriores; não orientam nova seleção na mesma avaliação.

**Correlação alta não implica causalidade ou importância preditiva; importância alta não implica correlação linear alta.**

### 6.1. Seleção por critérios conjuntos

Se a seleção combinar associação com o target e importância preditiva, definir explicitamente a lógica de decisão:

~~~python
remove = (abs(correlation) < correlation_cutoff) & (permutation_importance < importance_cutoff)
~~~

- Na lógica AND, remover somente quando ambos os critérios indicarem baixa relevância.
- Associação fraca e importância alta: não remover apenas pela associação.
- Associação forte e importância baixa: investigar antes de remover.
- Correlação negativa forte não é correlação fraca; considerar seu módulo quando o objetivo for medir intensidade.
- Definir se os limites são estritos ou inclusivos e como tratar valores ausentes.
- Interpretar importância na escala da métrica que a produziu; queda de score por permutação não equivale automaticamente a porcentagem de contribuição.
- Importâncias podem ser negativas e não precisam somar uma unidade.

Os cortes devem ser justificados e configuráveis. Comparar a ablação com o conjunto completo por CV no TRAIN, considerando desempenho e estabilidade. Reaprender a seleção dentro de cada fold e registrar as decisões.

## 7. Pré-processamento e data leakage

- Usar Pipeline e ColumnTransformer para imputação, encoding, scaling, seleção e estimador.
- Usar pipeline imbalanced-learn quando houver fit_resample.
- OneHotEncoder(handle_unknown='ignore') pode ser baseline para categóricas nominais de cardinalidade moderada.
- Avaliar ordinal encoding, métodos nativos e outras codificações quando apropriados.
- Não impor ordem numérica artificial a categorias nominais.
- Ajustar imputadores só no treino do fold; considerar indicadores de ausência quando houver hipótese.
- StandardScaler aprende média e desvio-padrão no treino e aplica a mesma transformação aos demais dados.
- Scaling é útil para regressões regularizadas, SVM, KNN, redes e métodos de distância.
- Árvores normalmente não precisam de scaling; SMOTE pode precisar, mesmo com estimador final em árvore.
- Comparar com/sem scaling sob o mesmo protocolo quando houver benefício.
- Não reajustar transformações durante inferência.
- Investigar vazamento temporal, pós-desfecho, target encoding sem cross-fitting, IDs, proxies e duplicatas entre splits.
- Registrar quando cada atributo estaria disponível no mundo real.

## 8. Baselines, algoritmos e hiperparâmetros

- Criar baseline ingênuo adequado, como DummyClassifier ou DummyRegressor.
- Quando pertinente, comparar modelo simples interpretável.
- Para classificação, considerar regressão logística, CART, Random Forest, ExtraTrees, HistGradientBoosting, GradientBoosting, XGBoost e modelos complementares.
- Para regressão, considerar modelos lineares, regularizados, árvores, florestas e boosting.
- Priorizar inicialmente poucos modelos coerentes com o pedido e os dados.
- Random Forest e XGBoost podem ser candidatos em dados tabulares; sua inclusão deve ser justificada, sem limitar todos os projetos a esses algoritmos.
- Usar GridSearchCV em grades pequenas e interpretáveis.
- Para espaços extensos, sugerir RandomizedSearchCV ou otimização mais eficiente antes de ampliar custo.
- Explicitar scoring, folds, seed, grade, configurações e custo esperado.
- Avaliar ablação e sensibilidade de parâmetros no TRAIN.

### 8.1. Regularização

- L1/Lasso penaliza magnitudes absolutas; pode produzir coeficientes nulos.
- L2/Ridge penaliza quadrados; contrai coeficientes, geralmente sem zerá-los.
- Elastic Net combina L1 e L2.
- No XGBoost, reg_alpha representa L1 e reg_lambda representa L2.
- Ausência de penalização e diferentes intensidades de regularização devem ser comparadas por validação; não existe intensidade universalmente adequada.
- Intensidades não são diretamente equivalentes entre algoritmos e escalas.

## 9. CART e Random Forest

- CART procura divisões que reduzem impureza.
- criterion='gini': impureza de Gini, baseline comum.
- criterion='entropy': ganho de informação baseado em entropia.
- criterion='log_loss': critério relacionado a entropia nas árvores; não confundir com Log Loss de probabilidades avaliadas.
- Comparar critérios quando houver justificativa, sem presumir melhoria.
- max_depth limita profundidade; não fixa uma quantidade de perguntas em todos os caminhos.
- min_samples_split e min_samples_leaf controlam crescimento e suporte das folhas.
- n_estimators, max_features, class_weight, bootstrap, max_samples, max_leaf_nodes e ccp_alpha podem ser relevantes.
- Ao comparar class_weight e resampling, documentar sua combinação para evitar compensação dupla inadvertida.
- Em Random Forest com bootstrap, OOB pode oferecer diagnóstico adicional.
- OOB não substitui CV adequada, tuning ou teste final; não está disponível com bootstrap=False.
- O bootstrap deixa parte das observações fora do ajuste de cada árvore; essas observações permitem o diagnóstico OOB.

## 10. Boosting, AdaBoost e XGBoost

- AdaBoost repondera exemplos difíceis entre aprendizes sequenciais, conforme a implementação.
- Gradient Boosting adiciona modelos para reduzir a função de perda; não se resume à reponderação do AdaBoost.
- learning_rate menor reduz a contribuição de cada árvore e pode exigir mais estimadores.
- n_estimators, max_depth, learning_rate, regularização e subsampling interagem.
- No XGBoost binário, objective='binary:logistic' fornece scores da classe positiva.
- eval_metric='logloss' acompanha qualidade probabilística; não determina sozinho o scoring de seleção.
- Considerar subsample, colsample_bytree e min_child_weight quando pertinentes.
- Considerar early stopping com validação apropriada; nunca usar TEST como eval_set de seleção.

### 10.1. Número de árvores e curvas por iteração

- Usar staged_predict/staged_predict_proba quando o estimador oferecer.
- Para XGBoost, avaliar intervalos de iteração quando a API instalada suportar.
- Comparar TRAIN versus validação ao longo das iterações.
- Destacar o melhor ponto da validação sob o critério definido.
- Escolher número de árvores somente por procedimento validado.
- warm_start permite continuar fits compatíveis, mas não é necessário para ler estágios de um modelo já treinado.
- Em early stopping, registrar métrica, janela, tolerância/paciência e melhor iteração.
- Em deep learning, considerar restauração dos melhores pesos.
- Respeitar ordem temporal e grupos nas curvas.

## 11. Bias, variância e generalização

Incluir quando úteis:

- Learning Curve: score de treino e validação versus tamanho do treino.
- Validation Curve: treino e validação versus hiperparâmetro relevante.
- Curvas por época/iteração: loss ou score ao longo da otimização.
- Distribuição dos erros por classe, período e segmento.

Interpretação:

- Desempenho fraco em treino e validação pode indicar alto viés.
- Grande diferença entre ambos pode indicar alta variância ou mudança de distribuição.
- Diminuir variância pode aumentar viés; priorizar qualidade validada.
- Treinos crescentes em períodos diferentes não são automaticamente uma learning curve controlada.
- Não tornar as curvas próximas como objetivo isolado.

## 12. Ensembles e diversidade dos erros

Considerar combinações apenas quando houver ganho validado frente ao custo.

- VotingClassifier hard: voto de rótulos.
- VotingClassifier soft: média de probabilidades; avaliar calibração e pesos quando relevante.
- StackingClassifier: meta-modelo treinado com previsões fora da amostra.
- Bagging: amostragem com reposição quando bootstrap=True.
- Pasting: amostragem sem reposição quando bootstrap=False.
- Random Forest e ExtraTrees diversificam árvores; não são sinônimos de todas as formas de bagging.

Procedimento:

1. Gerar OOF alinhado por amostra e com folds coerentes, somente no TRAIN.
2. Medir qualidade individual e associação entre erros.
3. Calcular disagreement rate, double-fault e acertos/erros conjuntos quando úteis.
4. Não interpretar discordância isolada como evidência de ensemble melhor.
5. Comparar a combinação sob o mesmo protocolo e métricas.
6. Avaliar latência, custo, calibração e manutenção antes de selecionar.

## 13. Métricas de classificação

Definir classe positiva, threshold, conjunto, denominadores e unidades.

Para classe rara, enfatizar Recall, Precision, F1 e AP/AUPRC. Accuracy isolada pode ser enganosa.

### 13.1. Dicionário mínimo de métricas

| Métrica | Definição / leitura |
|---|---|
| TP | Positivo real detectado como positivo |
| FN | Positivo real previsto como negativo |
| FP | Negativo real previsto como positivo |
| TN | Negativo real detectado como negativo |
| Precision | TP/(TP+FP): positivos reais entre alertas |
| Recall / sensibilidade | TP/(TP+FN): positivos reais detectados |
| F1 | 2PR/(P+R), com P=Precision e R=Recall |
| F-beta | (1+beta²)PR/(beta²P+R) |
| F2 | 5PR/(4P+R); favorece Recall em relação ao F1 |
| F3 | 10PR/(9P+R); dá ainda mais ênfase ao Recall |
| Especificidade | TN/(TN+FP): negativos corretamente liberados |
| Accuracy | (TP+TN)/N |
| Balanced Accuracy | Média de Recall e especificidade em classificação binária |
| NPV | TN/(TN+FN): negativos reais entre previsões negativas |
| FPR | FP/(FP+TN): negativos reais alertados |
| FNR | FN/(FN+TP): positivos reais perdidos; 1−Recall |
| FDR | FP/(FP+TP): alertas falsos entre alertas; 1−Precision |
| FOR | FN/(FN+TN): positivos entre previsões negativas |
| Taxa de alertas | (TP+FP)/N |
| Prevalência | (TP+FN)/N |
| AP / Average Precision | Soma de Precision ponderada pelos incrementos de Recall |
| AUPRC trapezoidal | Área por integração trapezoidal da curva PR; pode diferir de AP |
| ROC-AUC | Qualidade de ordenação entre positivos e negativos |
| Log Loss | Perda probabilística; penaliza erros confiantes |
| Brier score | Média de (score−rótulo)² no caso binário |
| MCC | Correlação entre decisões e rótulos considerando a matriz completa |
| Kappa de Cohen | Concordância corrigida pela concordância esperada ao acaso |
| Support | Quantidade real de exemplos por classe |

- Persistir proporções em escala 0–1 e apresentar percentuais com conversão explícita.
- Nas matrizes, manter ordem fixa de classes e identificar os eixos.
- AP, ROC-AUC, PR, Log Loss e Brier usam scores/probabilidades, não rótulos thresholdados.
- Não chamar AP de integral trapezoidal da PR.
- Na curva PR, mostrar prevalência como baseline sem habilidade discriminativa.
- ROC complementa a análise de classe rara; não substitui PR.
- Mudar apenas threshold escolhe outro ponto na curva PR; não melhora por si a ordenação/AP dos mesmos scores.
- Explicitar zero_division e tratamento de denominadores vazios.
- Em segmentos, preferir NaN para métricas indefinidas; não confundir ausência de casos com desempenho zero.
- Se uma janela só tiver uma classe, reportar ROC-AUC como indefinida quando apropriado.
- Reportar métricas por classe e médias macro/weighted em multiclasse; não usar binário inadvertidamente.
- Informar incerteza quando viável. Bootstrap e intervalos devem respeitar grupos/tempo; não aplicar independência i.i.d. por hábito.

### 13.2. F1, F2, F3 e objetivo de negócio

- F1 equilibra Precision e Recall pela média harmônica.
- beta>1 favorece Recall; beta<1 favorece Precision.
- F2 e F3 não são custos financeiros estimados.
- Aumentar beta não garante melhoria em validação ou TEST.
- Documentar a mudança de objetivo e preservar resultados anteriores.
- Não mudar o critério silenciosamente para favorecer um candidato.
- Se o pedido for seleção por Recall ou F1, não selecionar apenas por AP.
- Em scikit-learn, scoring='recall' pressupõe classificação binária com classe positiva apropriada; em multiclasse definir macro, weighted ou scorer customizado.

Em fraude, segurança ou saúde, Recall pode ter prioridade quando FN custa mais que FP. Isso depende da ação tomada, da capacidade operacional e dos custos reais.

Uma política possível é maximizar Recall com Precision mínima ou limite de alertas, definidos pelo negócio. Outra é minimizar C_FN×FN + C_FP×FP, eventualmente com custos por observação.

Precision perfeita em uma amostra não garante ausência futura de falsos positivos. Recall baixo continua indicando positivos perdidos.

## 14. Gráficos obrigatórios de comparação e diagnóstico

### 14.1. Barras agrupadas

Ao comparar dois ou mais classificadores:

- Três barras por modelo: **F1-score, Recall e Precision**.
- Cores por métrica e ordem consistente entre notebooks.
- Eixo X com modelos legíveis e legenda explícita.
- Eixo Y de 0 a 1 ou de 0% a 100%, informando a escala.
- **Rótulos numéricos no centro ou acima de cada barra.**
- Ajustar cor, posição e tamanho para barras pequenas; não deixar rótulos cortados.
- Ordenar pela métrica principal, não somente pela estética.
- Usar os mesmos dados/folds e política de threshold comparável.
- Se cada modelo tiver threshold próprio, exibi-lo e explicar como foi escolhido.
- Usar média de CV e, quando disponível, desvio-padrão.
- Se usar métrica OOF agregada, rotular como OOF.
- Não misturar treino, validação e TEST no mesmo agrupamento sem distinção inequívoca.
- Usar Matplotlib ou Seaborn; múltiplos scorers via cross_validate quando apropriado.

Salvar:

~~~text
reports/figures/model_comparison_f1_recall_precision.png
reports/metrics/model_comparison.csv
~~~

A tabela deve conter modelo, F1, Recall, Precision, origem, threshold, configuração e dispersão quando aplicável.

### 14.2. Um único modelo escolhido

Mostrar tabela e barras de F1, Recall e Precision com valores, sem comparar candidatos.

Complementar com:

- Matriz de confusão por contagem e normalizada pela classe real.
- PR com AP/AUPRC, prevalência e ponto do threshold.
- ROC e ROC-AUC como complemento.
- Relatório por classe.
- Calibração e distribuição de scores quando relevantes.
- Erros por segmento/período.
- Limitações e possíveis melhorias.

### 14.3. Gráficos de threshold e hiperparâmetros

- Threshold no eixo X e barras agrupadas de F1, Recall e Precision.
- Identificar visualmente o threshold escolhido, por exemplo com faixa sombreada.
- Rótulos numéricos nas barras.
- Diferenciar sensibilidade exploratória de seleção validada.
- Não escolher threshold olhando gráfico de TEST.
- Em perfis de parâmetros, explicar se os demais estão fixos ou se foi tomado o melhor resultado de cada grupo.

## 15. Threshold: seleção e validação

- Não assumir o threshold padrão do classificador como decisão operacional ótima.
- Usar score >= threshold como regra explícita, ou documentar outra convenção.
- GridSearchCV não faz tuning de threshold automaticamente só por receber um classificador.
- Considerar TunedThresholdClassifierCV com CV interna apropriada.
- Outra alternativa é usar probabilidades OOF do TRAIN com avaliação externa ao ajuste.
- Se usar GridSearchCV de threshold, disponibilizar threshold como parâmetro de wrapper e garantir que a validação não foi usada no fit.
- FixedThresholdClassifier com FrozenEstimator pode evitar refits durante a varredura, quando compatível com a biblioteca instalada.
- Documentar grade, objetivo e desempate.
- Avaliar o procedimento completo em janela/fold externo quando necessário.
- Nunca ajustar o limiar no TEST.

**Para scores fixos:** reduzir threshold não diminui Recall e tende a aumentar alertas; aumentar threshold não aumenta Recall e tende a reduzir alertas. Precision pode variar sem monotonicidade garantida.

Não afirmar que aumentar threshold melhora Recall.

### 15.1. Separação de etapas

Se a estratégia for CV para hiperparâmetros, janela separada para threshold e validação posterior, informar que é busca em duas etapas, não busca conjunta de parâmetros e threshold.

Se a CV de hiperparâmetros usar um threshold de referência e o modelo final usar outro, distinguir essas métricas e explicar o papel de cada limiar.

Se refizer o modelo depois de escolher o limiar, documentar a transferência e validar o procedimento; o ajuste final pode alterar os scores.

Calibração, threshold e avaliação externa precisam de dados separados ou cross-fitting apropriado.

## 16. Regressão

- Escolher métrica conforme custo e tolerância a outliers.
- Considerar MAE, RMSE e R², acompanhados de resíduos e viés por faixas.
- Avaliar heterocedasticidade e erros por subgrupo/período quando relevantes.
- Não usar métricas de classificação para regressão.
- Comparar modelos sob os mesmos splits e unidades.
- Intervalos de predição e cobertura exigem método e validação próprios.

## 17. Aprendizado não supervisionado e clusterização

- Não inventar rótulos para aplicar métricas de classificação.
- Formular pergunta de negócio, unidade de análise e utilidade dos grupos.
- Investigar escalas, outliers, tipos e distâncias.
- Considerar KMeans, MiniBatchKMeans, DBSCAN, HDBSCAN quando disponível, métodos hierárquicos e GaussianMixture quando pertinentes.
- Explicar diferenças entre grupos rígidos e probabilísticos.
- Em K-Means, explicar centróides, escala, outliers, inicialização, n_init e número de grupos.
- Comparar k com inércia/cotovelo, silhouette, Calinski-Harabasz e Davies-Bouldin quando válidos.
- Não escolher k por um único índice.
- Analisar tamanhos, perfis, interpretabilidade e estabilidade entre seeds, amostras e períodos.
- Projeções 2D não demonstram sozinhas separação real.
- Se um classificador reproduzir rótulos de cluster, explicitar essa finalidade.
- Ajustar clusterizador, scaler e PCA apenas nos conjuntos apropriados; TEST continua isolado quando houver pipeline preditivo.

## 18. Redução de dimensionalidade e manifolds

- Considerar PCA, TruncatedSVD, IncrementalPCA, PCA randomized, Kernel PCA, LLE e UMAP/t-SNE conforme a finalidade.
- Usar apenas com benefício de compressão, ruído, velocidade, desempenho ou visualização.
- PCA maximiza variância, não necessariamente poder preditivo.
- Não aplicar ou rejeitar PCA apenas por correlações entre features.
- Ajustar scaler e redução só no TRAIN/folds.
- Comparar sem redução versus com redução na mesma CV.
- Escolher n_components por validação e/ou variância explicada, documentando o trade-off.
- TruncatedSVD pode ser adequado a matrizes esparsas.
- KernelPCA e LLE têm custos e limitações; não assumir superioridade.
- Solvers aproximados podem introduzir variação numérica.
- Projeção 3D→2D perde informação; separação visual não prova utilidade preditiva.
- inverse_transform reconstrói aproximações quando suportado; nem todo manifold oferece inversa exata.
- Se a base já fornecer componentes PCA, não afirmar que o projeto ajustou essa transformação.
- Na inferência, componentes externos exigem o mesmo processo de origem; não podem ser reconstruídos de dados brutos sem o transformador necessário.

## 19. Deep Learning, imagens e aplicações end-to-end

Aplicar somente quando pertinente:

- Dividir dados respeitando identidade, origem, paciente, entidade e duplicatas.
- Data augmentation aleatória só no treino.
- Criar baseline antes de CNNs e transfer learning.
- Avaliar por classe, matriz e métricas do problema; não usar acurácia isolada em desbalanceamento.
- Controlar seeds, ambiente, checkpoints e callbacks.
- Usar EarlyStopping com validação apropriada e restauração de pesos quando necessário.
- Não alegar monitoramento, prontidão clínica, segurança ou ganho operacional sem evidência.
- Em implantação, considerar drift de dados/desempenho, calibração, latência e distribuição de predições conforme o escopo.
- LLM, RAG e agentes exigem avaliações próprias de recuperação, qualidade, segurança e custo.
- Não introduzir infraestrutura de LLM em projeto tabular sem necessidade.

## 20. Comparação de classes desbalanceadas

Quando o problema justificar, comparar receitas separadas:

1. Sem reamostragem.
2. Class weights.
3. SMOTE isolado.
4. RandomUnderSampler isolado.
5. Combinação de under + SMOTE, se houver hipótese.
6. Ajuste de threshold sob protocolo definido.

- Não chamar SMOTE isolado de combinação com under.
- Não presumir que SMOTE é sempre melhor que undersampling ou class weights.
- SMOTE: features numéricas e distâncias adequadas.
- SMOTENC: mistura de features numéricas e categóricas.
- SMOTEN: features categóricas, quando apropriado.
- Target categórico por si só não torna SMOTENC necessário.
- Não aplicar SMOTE às colunas one-hot como se fossem contínuas sem avaliar validade dos exemplos sintéticos.
- Comparar alternativas mantendo folds, dados, seleção e política de threshold coerentes.
- Registrar contagens por classe antes/depois, sintéticos gerados e maioria removida.
- Explicitar a semântica de sampling_strategy: uma razão entre minoria e maioria após a operação não equivale à proporção da minoria na base total.
- Respeitar o número de minoritários disponível para k_neighbors em cada fold.
- Não gerar sintéticos antes do split ou fora do pipeline de CV.
- Validação e TEST mantêm distribuição original.
- Reamostragem pode alterar calibração; score não é automaticamente probabilidade calibrada.
- Não introduzir cegamente razão de balanceamento ou número de vizinhos.

## 21. Construção conceitual da busca de hiperparâmetros

### 21.1. Random Forest

Relacionar cada parâmetro ao comportamento que se pretende investigar:

| Parâmetro | Conceito e decisão |
|---|---|
| n_estimators | Quantidade de árvores; avaliar estabilidade do ensemble e custo computacional |
| max_depth | Complexidade das árvores; investigar o equilíbrio entre capacidade e generalização |
| min_samples_leaf | Suporte mínimo das folhas; controlar granularidade e variância |
| min_samples_split | Condição para dividir nós; controlar crescimento |
| max_features | Diversidade entre árvores e qualidade de cada divisão |
| criterion | Função de impureza; comparar quando houver justificativa |
| class_weight | Peso relativo dos erros por classe; considerar interação com reamostragem |
| bootstrap / max_samples | Estratégia e tamanho das amostras por árvore |
| ccp_alpha | Poda por complexidade; avaliar redução de sobreajuste |

Definir intervalos e granularidade a partir de um baseline, do tamanho dos dados, do orçamento e de resultados prévios. Não afirmar que um parâmetro foi pesquisado quando ficou fixo.

### 21.2. XGBoost

| Parâmetro | Conceito e decisão |
|---|---|
| n_estimators | Quantidade de etapas de boosting; interage com learning_rate |
| learning_rate | Contribuição de cada etapa; investigar em conjunto com o número de árvores |
| max_depth | Complexidade das árvores e capacidade de representar interações |
| reg_alpha | Regularização L1; investigar efeito sobre complexidade e generalização |
| reg_lambda | Regularização L2; investigar estabilidade e generalização |
| min_child_weight | Restrição ao suporte de novas divisões |
| subsample | Amostragem de observações nas etapas |
| colsample_bytree | Amostragem de features por árvore |

- Pesquisar conjuntamente os parâmetros com interações relevantes.
- Não assumir que mais árvores, maior profundidade ou regularização mais forte sempre melhoram.
- Considerar early stopping em validação apropriada quando compatível com o procedimento.
- Se o objetivo for F1/Recall/Precision, não escolher silenciosamente o vencedor por AP.
- Manter métricas complementares para explicar os trade-offs.

### 21.3. Busca de threshold

- Definir a faixa de limiares conforme a saída do modelo e o objetivo operacional.
- Determinar granularidade suficiente para investigar as regiões relevantes da curva de decisão.
- Avaliar o trade-off entre Recall, Precision, falsos positivos e volume de alertas.
- Usar restrições de custo ou capacidade quando conhecidas.
- Ajustar o limiar apenas no TRAIN, com avaliação externa ao ajuste.
- Não confundir busca de threshold com busca dos parâmetros que determinam o modelo.
- Usar extremos apenas como diagnóstico quando isso ajudar; não tratá-los automaticamente como decisões operacionais adequadas.

### 21.4. Execução, paralelismo e reaproveitamento

- Estimar quantidade de candidatos, folds, fits, memória e tempo antes da execução.
- Usar GridSearchCV para espaços pequenos; sugerir busca mais eficiente quando a expansão for custosa.
- Evitar paralelismo irrestrito simultâneo na busca e no estimador.
- Registrar candidatos, folds, scoring, resultados por split, médias, dispersão, tempo e desempate.
- Preservar resultado completo da busca, não apenas best_params_.
- Expandir a região pesquisada quando houver justificativa, por exemplo melhor resultado na borda.
- Não apresentar o vencedor da região pesquisada como ótimo global.
- Cache de pipelines e reaproveitamento podem reduzir custo quando a compatibilidade for verificada.
- Reutilizar somente resultados com dataset, features, preprocessing, sampler, parâmetros fixos, folds, versões, métrica e política de threshold compatíveis.
- Registrar proveniência e diferenciar candidatos lógicos de fits novos executados.
- Não repetir busca pesada ao abrir notebook de métricas.

## 22. Métricas por categoria, faixa e período

Para classificação, apresentar quando pertinentes:

- Feature e categoria/intervalo.
- Contagem total e quantidade por classe.
- TP, FP, FN e TN.
- Taxa real do desfecho.
- Recall, Precision, FPR, FNR, FDR e taxa de alertas.
- Threshold e conjunto de origem.

Regras:

- Para numéricas, quantis podem produzir faixas aproximadamente equilibradas.
- Aprender limites no treino do fold e aplicá-los à validação; no diagnóstico final, aprender no TRAIN e aplicar no TEST.
- Cobrir valores futuros fora dos extremos observados quando adequado.
- Tratar ausentes, constantes e quantis repetidos explicitamente.
- Não somar contagens de faixas de features diferentes como amostras distintas: uma observação aparece em várias análises.
- Manter NaN quando o denominador não existir.
- Exibir suporte para evitar conclusões a partir de poucos casos.
- Taxa de fraude observada não é taxa de erro do modelo.
- Fraudes de uma faixa / todas as fraudes difere de fraudes da faixa / observações da faixa.
- Diferenciar proporção de percentual e realizar a conversão explicitamente antes de exibir os valores.
- Se uma coluna contiver proporção, não dar a ela nome terminado em _pct sem converter.
- Descrever períodos e subgrupos para diagnóstico; não retunar no TEST.

## 23. Notebooks por experimento e modelo escolhido

Criar notebooks adicionais quando o pedido exigir ou a comparação ficar extensa.

Sugestões:

~~~text
metricas_smote.ipynb
metricas_under.ipynb
xgboost_gridsearch.ipynb
xgboost_model_metrics.ipynb
random_forest_gridsearch.ipynb
random_forest_model_metrics.ipynb
model_select.ipynb
best_model_metrics.ipynb
~~~

- Usar nomes técnicos corretos em projetos novos; se nome legado como metricas_smotec for mantido, explicar que o método é SMOTE quando não houver categóricas.
- Notebooks de estatísticas devem ler artefatos, não repetir busca.
- Manter padrão visual e rótulos entre notebooks.
- Em model_select, mostrar somente a receita escolhida e sua proveniência.
- Em best_model_metrics, mostrar a avaliação solicitada e separá-la da validação.
- Não trocar automaticamente o modelo escolhido a cada experimento com score maior.
- Distinguir vencedor de grade da receita escolhida pelo usuário.
- Distinguir modelo ajustado no último fold de modelo reajustado no TRAIN completo.
- Configuração igual não implica mesmo objeto ajustado ou mesmas métricas.
- Identificar arquivo, hash, features e threshold do artefato realmente avaliado.

## 24. Serialização e inferência

Quando houver entrega de modelo:

- Serializar o pipeline completo, não somente o estimador.
- Incluir imputação, encoding, scaling, seleção e transformações necessárias.
- Preservar schema, ordem das features, classe positiva e threshold.
- Usar predict_proba/score e aplicar o threshold persistido; não substituí-lo silenciosamente pela regra padrão de predict.
- Não executar fit ou fit_resample na inferência.
- Checar equivalência das predições antes/depois da serialização.
- Registrar versão do dataset, origem do ajuste, parâmetros, features, versões e hash SHA256.
- Incluir exemplo sintético de entrada, sem dados pessoais.
- Definir política de versionamento de binários, relatórios e metadados.
- Não carregar joblib/pickle de origem não confiável.
- Hash detecta divergência de bytes; não é assinatura de autenticidade se modelo e metadata puderem ser trocados juntos.

Pacote sugerido:

~~~text
best_model/
  best_model.joblib
  metadata.json
  requirements.txt
  request_example.json
  mlflow_run.json
  README.md
~~~

Reutilizar artefato existente exige verificar equivalência da receita e proveniência; não renomear qualquer arquivo como best_model sem conferir.

## 25. API com FastAPI

Implementar quando solicitado ou previsto no escopo.

- Carregar pipeline uma vez no lifespan/inicialização.
- Não iniciar treinamento ou tracking automaticamente a cada request.
- Expor endpoints claros, por exemplo GET /health, GET /model e POST /predict.
- Disponibilizar OpenAPI e documentação de uso.
- Validar campos obrigatórios, tipos, ordem, finitude, nulos e restrições de domínio.
- Definir política de campos extras e limites de lote.
- Rejeitar entradas incompatíveis com mensagens úteis e sem vazar dados.
- Tratar pacote ausente/incompatível na inicialização.
- Não devolver valores sensíveis desnecessariamente nos erros.
- Informar prediction, score da classe positiva, threshold e identificação do modelo.
- Diferenciar scores não calibrados de probabilidades com calibração demonstrada.
- Schema deve representar features realmente disponíveis na inferência.
- A API não calcula transformações externas que não estão no pacote.
- Documentar configuração por ambiente; exemplos não incluem segredos.
- Não alegar implantação pública ou monitoramento se apenas criou/validou API local.

### 25.1. Pydantic e tipagem

- Preferir classes BaseModel explícitas para contratos estáveis.
- Tipos em anotações como list[Transaction] devem ser reconhecidos pelo verificador estático.
- Se create_model criar modelo dinâmico e gerar erro de tipagem, não esconder com Any ou type: ignore sem avaliar alternativa.
- Verificar schema/OpenAPI e validação depois de mudar tipos.
- Preservar contrato quando corrigir apenas a declaração do schema.

### 25.2. Testes da API

Verificar:

- Inicialização e carregamento único.
- Saúde e metadados.
- Requisição válida e equivalência com inferência direta.
- Threshold efetivamente utilizado.
- Colunas ausentes/extras, strings, nulos, NaN/Infinity e domínio inválido.
- Lotes vazios ou excessivos.
- Nenhum fit ou resampling durante predição.
- Artefato alterado ou incompatível.
- Limpeza dos recursos.

Distinguir testes de handlers, requisições ASGI em memória e integração com servidor real. Se restrições de ambiente impedirem sockets ou servidor, informar o validado; não declarar teste de rede inexistente.

## 26. MLflow e rastreabilidade

Usar MLflow quando solicitado ou quando experimentos, colaboração e rastreabilidade justificarem.

Registrar:

- Nome e ID do experimento/run.
- Modelo e receita de preprocessing/resampling.
- Hiperparâmetros e threshold.
- Objetivo, classe positiva, seleção e seeds.
- Dataset/hash, schema e features.
- Versões e origem do ajuste.
- Split, folds/janelas e limites temporais quando pertinentes.
- Métricas de treino, CV, validação, threshold e TEST com nomes separados.
- Dispersão e resultados por fold quando disponíveis.
- Gráficos, tabelas, configurações e manifestos.
- Pipeline executável e assinatura de entrada/saída.
- Exemplo sintético, sem transações ou dados pessoais reais.

Regras:

- Registro de artefato existente não deve fingir novo treino.
- Não gerar automaticamente novas predições no TEST apenas para fazer log.
- Se threshold customizado integra a solução, preservá-lo no modelo registrado.
- Wrapper pyfunc pode retornar score e decisão pelo threshold do pacote.
- Recarregar o modelo do MLflow e conferir equivalência de scores e decisões.
- Diferenciar tracking, logged model e registro/versionamento em Model Registry.
- Não afirmar que existe modelo no Registry se só houve log de artefato.
- Para projeto local, SQLite e diretório de artefatos podem ser suficientes.
- Ignorar banco, caches e binários locais no Git conforme a política adotada.
- Registrar versões e comandos para abrir a interface.
- A API pode servir pacote local sem depender da interface MLflow em execução.
- Não adicionar servidor externo, credenciais ou serviços pagos sem necessidade.

## 27. Código, comentários e testes

- Usar funções pequenas, type hints, docstrings, logging e erros claros.
- Comentar o que cada etapa faz e por que é necessária, especialmente split, prevenção de leakage, resampling, métricas e threshold.
- Não comentar cada linha repetindo literalmente o código.
- Manter nomes claros e imports absolutos.
- Não depender de variáveis criadas em células fora da ordem.
- Validar schema e consistência de predição.
- Testar dados, ausências, categorias desconhecidas, transformações, pipelines, avaliação e inferência.
- Verificar que scaler/imputador/seletor/sampler só aprendem com treino do fold.
- Verificar separação temporal/grupos quando pertinente.
- Testar regra conjunta de features se implementada.
- Testar que TEST não é usado no tuning.
- Comparar predições antes/depois de serialização e nos wrappers de API/MLflow.
- Evitar testes que apenas espelhem detalhes triviais da implementação.
- Ao mudar schema, atualizar configs, testes, documentação e exemplos.
- Não reexecutar treinamentos completos para validar alteração apenas textual.
- Executar testes apropriados; ampliar quando mudanças ou falhas justificarem.
- Usar Ruff/format e CI simples quando disponíveis.
- A CI deve instalar os extras necessários às funcionalidades que testa.

Comandos genéricos pela raiz:

~~~bash
python -m pytest
python -m ruff check src tests scripts
python -m ruff format --check src tests scripts
~~~

Registrar comando real e resultado. Warnings relevantes devem ser compreendidos, não escondidos para produzir saída limpa.

## 28. Reprodutibilidade e preservação dos experimentos

Persistir quando cabível:

~~~text
reports/metrics/<experimento>_results.csv
reports/metrics/<experimento>_fold_metrics.csv
reports/metrics/<experimento>_thresholds.csv
reports/metrics/<experimento>_model_metrics.json
reports/metrics/<experimento>_metric_definitions.csv
reports/metrics/<experimento>_classification_report.json
reports/metrics/<experimento>_calibration.csv
reports/metrics/<experimento>_feature_selection.csv
reports/metrics/<experimento>_category_errors.csv
reports/experiments/<experimento>_manifest.json
reports/experiments/<experimento>_selection.json
reports/figures/<experimento>_*.png
~~~

- Prefixos devem identificar o experimento sem sobrescrever outros.
- Registrar data, config, dataset, seeds, parâmetros, versões, features, threshold e origem das métricas.
- Guardar diferenças entre treino de folds e refit final.
- Preservar resultados anteriores; saída existente deve ser tratada explicitamente.
- Não substituir métricas por números esperados.
- Se um resultado não reproduzir, investigar e registrar divergência.
- Não tratar ausência de determinismo como motivo para omitir versões ou seeds.
- Comparar experimentos com mesmos splits/dados; se mudarem, documentar.
- Registrar ganhos absolutos em pontos percentuais e trade-offs, não apenas maior score.
- Ganho pequeno pode não justificar complexidade, custo ou instabilidade.
- Bibliotecas, opções e APIs devem ser conferidas na versão utilizada quando houver dúvida.

## 29. README obrigatório

Incluir:

- Objetivo, problema, população e unidade de observação.
- Origem dos dados, target e classe positiva.
- Reconhecimento do projeto de origem quando for reformulação.
- Correções metodológicas relevantes, sem confundir resultados antigos e novos.
- Instalação e dependências.
- Estrutura e comandos reproduzíveis.
- Split, CV, preprocessing, resampling e threshold.
- Modelos e possibilidades efetivamente testadas.
- Critério de escolha e trade-offs do modelo selecionado.
- Parâmetros, features e threshold do pacote.
- Métricas com origem identificada e gráficos relevantes.
- Links para EDA, métricas gerais, seleção e avaliação do escolhido.
- Como serializar, predizer, iniciar API e usar MLflow, se implementados.
- Limitações materiais, pressupostos de uso e possibilidades de melhoria.

Diferenciar validação de TEST. Não apresentar o score de um fold como resultado do modelo reajustado no TRAIN completo.

Ao discutir melhorias, explicar que Recall pode ter prioridade sob custos assimétricos; manter Precision/capacidade de revisão como restrições operacionais quando apropriado.

Não prometer que mudar threshold, sampler ou hiperparâmetro necessariamente melhora o modelo. Não afirmar generalização, calibração ou implantação não demonstradas.

## 30. Segurança, ética e saúde

- Observar LGPD e requisitos locais aplicáveis: minimização, necessidade, consentimento/base legal, acesso e armazenamento seguro.
- Não expor nomes, documentos, identificadores, dados clínicos ou financeiros sensíveis em exemplos, logs, figuras ou commits.
- Em saúde, considerar paciente, instituição, período, qualidade do rótulo, subgrupos e validação prospectiva.
- Não inferir causalidade de correlação, feature importance ou SHAP.
- Não alegar prontidão clínica, segurança ou impacto sem validação adequada.
- Não versionar segredos; usar exemplos de ambiente sem valores reais.
- Monitoramento e governança dependem do escopo; não alegar implementação inexistente.

## 31. Como explicar escolhas e apresentar entregas

Ao recomendar uma técnica, informar brevemente:

1. Quando usar.
2. Qual problema resolve.
3. Custo e limitações.
4. Como validar sem leakage.
5. Se vale implementá-la agora.

Ao concluir:

- Informar o que mudou e por quê.
- Identificar arquivos e comandos para reproduzir.
- Apresentar resultados realmente executados.
- Explicar diferenças entre configuração pesquisada, selecionada e entregue.
- Informar testes e resultados.
- Declarar o que não pôde executar e a limitação concreta.
- Não pedir nova rodada pesada apenas para concluir documentação.
- Não deixar a solicitação apenas em plano quando houver autorização para implementá-la.

## 32. Checklist final

### Problema e dados

- [ ] Problema, unidade, target, classe positiva e momento da previsão definidos.
- [ ] Features disponíveis no momento real de inferência.
- [ ] Schema, tipos, ausências, duplicatas e inconsistências avaliados.
- [ ] Dados originais preservados; segredos/dados sensíveis fora do Git.
- [ ] TRAIN/TEST separados antes de aprender estatísticas.
- [ ] Validação i.i.d., temporal ou por grupos justificada.

### EDA e features

- [ ] 01_eda.ipynb executável e com interpretações.
- [ ] Relações lineares/não lineares e segmentos investigados quando pertinentes.
- [ ] Associação versus importância em tabela e painéis lado a lado.
- [ ] Prevalência e taxas por faixa com denominadores claros.
- [ ] Seleção e limites de faixas aprendidos só no treino apropriado.
- [ ] Ablação comparada com baseline sem seleção quando aplicável.

### Modelagem

- [ ] Baseline e poucos modelos adequados.
- [ ] Pipeline sem leakage.
- [ ] Sampler/weights/threshold comparados quando justificado.
- [ ] Scaling ajustado só no treino; necessidade explicada.
- [ ] Gini/entropia/log_loss/poda considerados quando pertinentes.
- [ ] Learning rate, árvores e regularização avaliados quando pertinentes.
- [ ] Curvas de aprendizado, validação ou iteração quando úteis.
- [ ] Ensemble só quando houver benefício validado.
- [ ] Não supervisionado avaliado sem rótulos inventados.
- [ ] PCA/manifolds somente com objetivo e validação apropriados.

### Busca e avaliação

- [ ] Grade, scoring, folds, seeds e custo registrados.
- [ ] Parâmetros fixos e pesquisados diferenciados.
- [ ] Threshold selecionado no TRAIN quando ajustado.
- [ ] Busca em etapas diferenciada de busca conjunta.
- [ ] CV, OOF, validação, threshold e TEST separados.
- [ ] F1/Recall/Precision/AP e matriz conforme o problema.
- [ ] Métricas probabilísticas calculadas com scores.
- [ ] AP diferenciada da integração trapezoidal PR.
- [ ] Incerteza e reutilização de validação/teste descritas quando relevantes.
- [ ] TEST não usado para escolher candidato ou limiar.

### Notebooks e figuras

- [ ] 03_model_metrics.ipynb executável, com tabelas, gráficos e conclusões.
- [ ] Barras agrupadas F1/Recall/Precision ao comparar classificadores.
- [ ] Rótulos numéricos visíveis no centro/acima das barras.
- [ ] Mesmas cores e convenções entre notebooks.
- [ ] Escolhido mostrado sem comparação indevida de candidatos no TEST.
- [ ] PR/AUPRC, ROC, matriz, calibração e segmentos conforme a finalidade.
- [ ] Notebooks de métricas não repetem treino pesado.
- [ ] Células necessárias executadas sem saídas de erro.

### Entrega e rastreabilidade

- [ ] Escolhido, parâmetros, features e threshold documentados.
- [ ] Pipeline completo serializado e equivalência conferida.
- [ ] Ajuste do fold diferenciado do ajuste final.
- [ ] Pacote best_model e metadados quando aplicável.
- [ ] API com schema tipável e validação quando solicitada.
- [ ] Predições da API equivalentes às do pacote, com mesmo threshold.
- [ ] MLflow com métricas separadas e modelo recarregado quando solicitado.
- [ ] Registro de artefato diferenciado de novo treinamento.
- [ ] Manifestos, versões, hashes e resultados preservados.
- [ ] Testes/lint executados conforme o escopo.
- [ ] README atualizado com comandos, resultados e limitações.
- [ ] Nenhum resultado, execução, deploy ou monitoramento inventado.

## 33. Adaptação conceitual para outro projeto

Antes de executar, definir um contrato de experimento:

| Decisão | O que esclarecer |
|---|---|
| Tarefa | Classificação, regressão, clusterização ou outra finalidade |
| Unidade de observação | O que cada registro representa |
| Target e classe positiva | Desfecho, codificação e interpretação |
| Momento da previsão | Quais informações existem antes da decisão |
| Validação | Independência, tempo e entidades repetidas |
| Objetivo | Métrica principal, custos e restrições operacionais |
| Baseline | Referência mínima de desempenho |
| Modelos | Hipóteses e alternativas justificadas |
| Pré-processamento | Necessidades de imputação, encoding e escala |
| Desbalanceamento | Necessidade de weights, resampling ou ajuste de decisão |
| Features | Critério de criação, seleção e ablação |
| Busca | Espaço, orçamento, scoring e estratégia |
| Threshold | Objetivo e procedimento de seleção sem vazamento |
| Reprodutibilidade | Seeds, versões, dados, configuração e proveniência |
| Entrega | Notebooks, relatórios, pacote, API ou tracking conforme o escopo |

Não preencher lacunas com configurações herdadas de outros projetos. Se uma decisão depender de informação ausente, investigar o contexto e explicitar a hipótese adotada.

### 33.1. Processo de decisão

1. Entender o problema e a utilidade prática das previsões.
2. Definir o protocolo de dados e validação antes da modelagem.
3. Investigar qualidade e relações no TRAIN.
4. Estabelecer baseline e implementar pipeline sem leakage.
5. Formular hipóteses de melhoria e compará-las sob o mesmo protocolo.
6. Avaliar trade-offs e estabilidade, sem depender de um score isolado.
7. Selecionar receita e política de decisão com validação apropriada.
8. Congelar o escolhido e realizar a avaliação prevista.
9. Empacotar exatamente o processamento e a decisão avaliados.
10. Documentar evidências, comandos de reprodução e limitações.

### 33.2. Ferramentas por finalidade

Escolher ferramentas conforme a necessidade:

- Manipulação tabular e operações numéricas.
- Pipelines, estimadores e validação.
- Reamostragem em folds quando aplicável.
- Boosting ou outros algoritmos coerentes com os dados.
- Visualização estatística.
- Configuração, caminhos e logging.
- Serialização do pipeline.
- Notebooks e execução reproduzível.
- Validação de contratos e serviço de inferência.
- Tracking, proveniência e versionamento.
- Testes, análise estática, formatação e CI.

Bibliotecas citadas nas seções anteriores são opções de implementação. A presença no guia não obriga sua instalação em todos os projetos.

### 33.3. Contrato de reprodução

O README deve documentar comandos reais do projeto para:

- Preparar e selecionar o ambiente de execução.
- Instalar dependências adequadas ao escopo.
- Obter e validar os dados de forma autorizada.
- Executar EDA, treinamento e avaliação.
- Produzir e abrir notebooks sem depender de estado oculto.
- Exportar e carregar o pipeline escolhido.
- Iniciar a API e acessar sua documentação, quando houver.
- Registrar e consultar experimentos, quando houver tracking.
- Executar testes, lint e formatação.

Não documentar um comando como funcional antes de criar e verificar sua implementação. Configurações de ambiente, endereços, portas e armazenamento devem ser adaptáveis, sem caminhos pessoais ou segredos.

---

**Regra final:** priorizar evidência de validação, clareza e simplicidade. Não maximizar um número isolado sacrificando a validade do experimento. Um projeto profissional permite entender, reproduzir, avaliar e utilizar o modelo com o mesmo preprocessing e a mesma política de decisão.
