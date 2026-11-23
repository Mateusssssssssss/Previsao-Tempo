# Previsão do Tempo em Aracaju

Projeto de portfólio orientado pelo [AGENTS.md](AGENTS.md). O objetivo é prever, às
09h no fuso `America/Maceio`, a **temperatura máxima de amanhã em °C** para Aracaju (SE).
Cada linha representa um dia local. O alvo é a máxima diária a 2 m da reanálise
ERA5 fornecida pela Open-Meteo, uma estimativa meteorológica em grade.

## Estrutura

| Caminho | Responsabilidade |
| --- | --- |
| `configs/` | Localização, fonte, horário de emissão, disponibilidade, cortes e modelos |
| `src/weather_forecast_mlops/data/` | Cliente Open-Meteo, validação da série e persistência no PostgreSQL |
| `src/weather_forecast_mlops/features/` | Agregados defasados e calendário |
| `src/weather_forecast_mlops/modeling/` | Backtesting, seleção e teste final |
| `alembic/` | Migração explícita do histórico diário e das tentativas de ingestão |
| `notebooks/` | Exploração, treinamento sob demanda, métricas e análise de erros |
| `tests/` e `.github/workflows/ci.yml` | Testes com dados sintéticos e PostgreSQL isolado |

A base disponível cobre ingestão, modelagem e avaliação retrospectiva. O guia
descreve as etapas de MLflow/DagsHub, publicação de previsões, Dagster, FastAPI,
CD e monitoramento.

## Execução local

Na raiz do projeto, com Python 3.12 e Docker disponíveis:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,notebooks]"
Copy-Item .env.example .env
docker compose up -d --wait postgres
alembic upgrade head
weather-forecast backfill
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
  para respeitar a disponibilidade do rótulo. A escolha usa o MAE médio no
  backtesting. O vencedor entre os candidatos é reajustado no histórico elegível
  e avaliado no período reservado de 2025, junto das referências.
- **Métricas.** MAE, RMSE e viés (previsto menos referência), em °C, com período
  e denominador. O teste de 2025 deve permanecer reservado para a receita
  congelada. Mudanças orientadas por ele pedem um novo período de confirmação.

Cada execução gera uma pasta em `reports/metrics/` com métricas por janela,
previsões retrospectivas e um manifesto com parâmetros, versões, cortes e hash
do dataset. O candidato selecionado é um resultado do experimento.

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

## Experimento operacional (em desenvolvimento)

Esta branch adiciona rastreamento MLflow, candidato versionado e promoção manual,
previsões append-only e reconciliação com ERA5. Execute em ambiente de teste:

```bash
alembic upgrade head
weather-forecast candidate
weather-forecast approve
weather-forecast incremental
weather-forecast predict
weather-forecast reconcile
weather-forecast metrics
uvicorn weather_forecast_mlops.api:app --host 127.0.0.1 --port 8000
```

A previsão deve ser emitida após 09h locais e a ingestão incremental deve
anteceder o comando predict. O modelo só é aprovado mediante ação humana;
a API não treina nem carrega artefatos serializados automaticamente.
Variáveis de tracking: TRACKING_BACKEND=local (padrão) ou dagshub;
no remoto configurar DAGSHUB_REPO_OWNER, DAGSHUB_REPO_NAME e DAGSHUB_USER_TOKEN
fora do controle de versão. Nunca carregar .joblib não confiável.

Limitações: a referência é uma reanálise ERA5 obtida posteriormente, não uma
observação independente nem snapshot point-in-time. A reconciliação registra
a primeira revisão disponível. Para produção ainda faltam agendamento persistente,
alertas, versionamento de revisões, política de acesso à API e deployment.

Weather data by Open-Meteo.com — CC BY 4.0.

### Agendamento opcional com Dagster

Para executar o agendamento diário, instale a dependência opcional com
`python -m pip install -e ".[orchestration]"` e inicie o Dagster no ambiente
persistente. O job `daily_weather_job` é definido em
`weather_forecast_mlops.orchestration.definitions`; agenda às 09:15
no fuso America/Maceio. O daemon do Dagster precisa estar ativo, com
PostgreSQL, configurações e modelo aprovado disponíveis. Sem daemon, não há
execução automática. Não exponha a interface do Dagster à internet.
