# Treinamento, registro e publicação

O PostgreSQL guarda o histórico ERA5 da Open-Meteo e as previsões emitidas. O
AutoML escolhe uma receita de previsão. O MLflow registra a avaliação e a versão
do modelo. O Docker Hub distribui a aplicação. O Compose conecta esses serviços.

## 1. Preparar o banco

Use Docker com Compose 2.24.4 ou mais recente. Na raiz do projeto, crie um
`.env` a partir de [`.env.example`](../.env.example). Defina a senha e a
porta do PostgreSQL antes de iniciar. Para executar Python no host,
`DATABASE_URL` deve apontar para a mesma porta publicada pelo Compose.
Dentro do Compose, a API e as ferramentas usam o host interno `postgres:5432`.

```powershell
docker compose up -d --wait postgres
docker compose run --rm --build tools
docker compose run --rm tools weather-forecast backfill
```

Em um banco já preenchido, execute `weather-forecast incremental` para atualizar
as datas disponíveis e as revisões recentes. No Docker, rode pelo serviço
`tools`. A data alvo de cada dia é D+1 no fuso `America/Maceio`. Na emissão de
09h, o modelo usa a série disponível até D−6. Consulte
[`configs/data.yaml`](../configs/data.yaml) para localização, horário e atraso.
O dado de referência é uma reanálise meteorológica da ERA5.

**Migração local realizada.** O histórico de 2.192 dias de 2020 a 2025 foi copiado
com `pg_dump` e restaurado com `pg_restore --single-transaction` no volume
`previsao-tempo_postgres_data`. O hash da série restaurada coincide com o do
experimento AutoML. O `.env` desta máquina aponta para o PostgreSQL do Docker
em `127.0.0.1:15433`. O backup local fica em
`.local/era5-postgres-docker.dump`.

Para transferir um banco existente, faça um backup em formato custom do
PostgreSQL, restaure em um banco de destino vazio, aplique `alembic upgrade head`
e compare a contagem, as datas e o hash da série. Guarde os backups fora do
repositório e do contexto de build. Use `docker compose stop` para pausar os
serviços e conservar o volume. O argumento `down --volumes` apaga o volume.

Para criar um backup do banco em Docker no Windows, grave o arquivo no
contêiner e copie com `docker compose cp`. Assim o PowerShell preserva o
arquivo binário. O exemplo pressupõe que `.local/` existe no host.

```powershell
docker compose exec -T postgres sh -ec 'pg_dump -Fc -U "$POSTGRES_USER" -d "$POSTGRES_DB" -f /tmp/weather.dump'
docker compose cp postgres:/tmp/weather.dump .local/weather.dump
```

## 2. Rodar o AutoML e revisar as métricas

No ambiente Python 3.12 do projeto, instale os extras necessários para o
notebook e o registro. Com a conexão do PostgreSQL configurada, execute a
busca. O exemplo do Jupyter mantém a interface no loopback.

```powershell
python -m pip install -e ".[api,notebooks,tracking,dev]"
weather-forecast train --train-config configs/automl.yaml
python -m jupyterlab --ip=127.0.0.1 --no-browser
```

O comando também pode rodar via Compose local com
`docker compose run --rm tools weather-forecast train --train-config configs/automl.yaml`.
No Linux, execute o treino com o UID e GID do proprietário de `reports/metrics`
caso o UID do contêiner não possa gravar no diretório.

A [configuração AutoML](../configs/automl.yaml) define as famílias, o orçamento,
a seed e os espaços de busca. XGBoost, Random Forest, Ridge, persistência e
referência sazonal usam as mesmas datas. São três janelas cronológicas de 365
dias, com seis dias de embargo. O ajuste do Ridge inclui padronização dentro
de cada fold. O menor MAE médio define a receita, que é então reajustada no
desenvolvimento. As métricas de 2025 são uma reavaliação retrospectiva de um
período já consultado pelo projeto.

Na execução `20261127T220953Z-4eed7100`, o Ridge com `alpha=100` venceu entre
43 receitas. O MAE médio na validação foi 0,822 °C, ante 0,843 °C do Random Forest
ajustado e 0,850 °C do XGBoost ajustado. Nos 365 dias de 2025, o Ridge obteve
MAE de 0,843 °C, RMSE de 1,056 °C e viés de +0,110 °C.

Abra [`03_model_metrics.ipynb`](../notebooks/03_model_metrics.ipynb) para ver as
tabelas, os parâmetros, o erro mensal e o gráfico previsto × ERA5. O notebook
abre a busca AutoML mais recente por padrão. Para selecionar uma execução
específica, defina `WEATHER_REPORT_RUN` com o caminho da pasta, relativo à raiz
ou absoluto, antes de iniciar o Jupyter. Ele lê os arquivos produzidos pelo
treino.

| Arquivo em `reports/metrics/<execução>/` | Conteúdo |
| --- | --- |
| `search_trials.csv` | Parâmetros e métricas por fold de todas as tentativas. |
| `metrics.csv` | Melhor receita de cada família e referências na validação. Receita selecionada e referências em 2025. |
| `predictions.csv` | Previsão e referência por data, com emissão e corte simulados. |
| `manifest.json` | Configuração, versões, datas, algoritmo e SHA-256 da série e do artefato. |
| `model.joblib` | Pipeline ajustado da receita selecionada. |

Os gráficos ficam em `reports/figures/<execução>/`. Use apenas arquivos
`model.joblib` de execuções confiáveis.

## 3. Registrar a receita revisada no MLflow

O comando `register-model` importa uma avaliação existente. Ele confere o
pipeline e o manifesto, registra o run, recarrega a versão e testa a equivalência
das previsões de exemplo. Ao concluir, associa o SHA-256, o run ID e a versão ao
PostgreSQL. A migração da tabela `model_registrations` deve estar aplicada.

Para testar o fluxo com MLflow local, use `--backend local`. O catálogo fica em
`.local/mlflow/mlflow.db` e os artefatos em `.local/mlflow/artifacts/`. Para o
DagsHub, configure `DAGSHUB_REPO_OWNER`, `DAGSHUB_REPO_NAME` e
`DAGSHUB_USER_TOKEN` no ambiente seguro. Defina também `DAGSHUB_USERNAME` se o
login do token for diferente do proprietário do repositório.

```powershell
$run = "reports/metrics/20261127T220953Z-4eed7100"
weather-forecast register-model $run --backend local
weather-forecast register-model $run --backend dagshub
```

Execute o comando do destino desejado. O registro usa por padrão o nome
`aracaju-temperature-max-next-day`. A opção `--name` permite escolher outro.
Anote a URI numérica retornada, como `models:/aracaju-temperature-max-next-day/3`,
e o run ID. O registro de uma versão e sua ativação na API são etapas
distintas. Para servir, a API usa o Registry do DagsHub com nome e número
explícitos em `MLFLOW_MODEL_NAME` e `MLFLOW_MODEL_VERSION`.

## 4. Publicar a imagem da API no Docker Hub

Para automatizar a publicação de uma release aprovada e o deploy no Azure,
siga o [guia de CI, CD e treinamento contínuo](cicd-ct.md).

O [Dockerfile](../Dockerfile) instala a aplicação em uma etapa de build e
executa como UID 10001. O [`.dockerignore`](../.dockerignore) exclui credenciais,
backup, modelo e relatórios do contexto. O modelo selecionado é recuperado do
Registry quando a API inicia com a versão aprovada. O PostgreSQL é distribuído
pela imagem oficial `postgres:17.12-trixie`. O volume de cada ambiente guarda
os dados.

Use uma tag nova para cada publicação e a conta com acesso de escrita ao
repositório público. Em um computador de desenvolvimento, a autenticação
usa `docker login` e o gerenciador de credenciais do Docker. Verifique as
migrações, `/health`, a consulta de histórico e o carregamento de um modelo
de teste antes do push.

```powershell
$image = "mateusgab/previsao-tempo:<nova-tag>"
docker build --tag $image .
docker push $image
docker buildx imagetools inspect $image
```

Para baixar a versão desta entrega, use
`docker pull mateusgab/previsao-tempo:0.1.0-20261127.2`.
O manifesto respondeu a uma consulta anônima. Para fixar a mesma imagem
validada, use o digest abaixo em `WEATHER_IMAGE`.
O [Docker Hub](https://hub.docker.com/r/mateusgab/previsao-tempo/tags) lista as tags.

```dotenv
WEATHER_IMAGE=mateusgab/previsao-tempo@sha256:6bcbf52abe44275f9475f08c73870d3186cc3e88df038d2a2a95f53ea2fbae14
```

### Varredura de vulnerabilidades

O job `container` do [GitHub Actions](../.github/workflows/ci.yml) roda o Trivy
depois do build. O scanner analisa os pacotes Debian e Python da imagem
gerada no job. O artefato `trivy-image` contém os achados de todas as
severidades. Uma vulnerabilidade alta ou crítica com versão corrigida
disponível reprova o job. As entradas ainda sem correção ficam no relatório.

Em 27/11/2026, o Trivy comparou `0.1.0-20261127.1` e `0.1.0-20261127.2`
para `linux/amd64` com a mesma base de vulnerabilidades. Os números abaixo
contam cada combinação de vulnerabilidade e pacote afetado.

| Achados | Imagem original | Imagem corrigida |
| --- | ---: | ---: |
| Críticos | 9 | 0 |
| Altos | 140 | 53 |
| Altos ou críticos com correção disponível | 51 | 0 |
| Pacotes Python em todas as severidades | 20 | 0 |

A correção atualizou a base para Python 3.12.16 sobre Debian 13 e aplicou
as atualizações de sistema durante o build. As dependências Python passaram
a `urllib3==2.8.0`, `requests==2.34.2` e `python-dotenv==1.2.2`.
O `pip` instala as dependências durante o build e é removido do ambiente de execução.
Os 53 achados altos restantes pertencem aos pacotes Debian e estavam sem
versão corrigida indicada no relatório. Consulte o artefato de cada execução
para acompanhar mudanças na base de vulnerabilidades.

Para revisar uma imagem já publicada, rode o mesmo scanner com a referência da
imagem. Troque a tag por um digest para verificar uma compilação específica.

```powershell
docker run --rm aquasec/trivy:0.76.2 image --image-src remote --scanners vuln mateusgab/previsao-tempo:0.1.0-20261127.2
```

## 5. Executar com a configuração de produção

No host de destino, use `compose.yaml` e `compose.production.yaml` do projeto.
Crie o `.env` do ambiente a partir do exemplo e injete valores reais pelo
gerenciador de segredos do host. Um exemplo de referência imutável para
`WEATHER_IMAGE` é `mateusgab/previsao-tempo@sha256:<digest>`.

Configure `POSTGRES_DB`, `POSTGRES_USER` e `POSTGRES_PASSWORD` para a conta
de migração. A API usa `API_DB_USER` e `API_DB_PASSWORD` com uma conta de
privilégio reduzido. Use `DAGSHUB_API_TOKEN` e `DAGSHUB_API_USERNAME` para
leitura do Registry e fixe o nome e a versão aprovados. No Compose de produção,
o PostgreSQL só escuta na rede Docker e a API publica sua porta no loopback.

```powershell
$composeFiles = @("-f", "compose.yaml", "-f", "compose.production.yaml")
docker compose @composeFiles pull api postgres
docker compose @composeFiles run --rm tools
```

Depois da migração, crie uma função de login para a API como administrador
do banco. Defina sua senha interativamente no `psql` com `\password weather_api`
e associe as credenciais de runtime.

```sql
CREATE ROLE weather_api LOGIN;
GRANT USAGE ON SCHEMA public TO weather_api;
GRANT SELECT ON ingestion_runs, weather_observations, model_versions,
    feature_snapshots, model_predictions TO weather_api;
GRANT INSERT ON model_versions, feature_snapshots, model_predictions TO weather_api;
```

Restaure um backup validado ou faça o backfill pelo serviço `tools` em um banco
com o esquema migrado. Programe a coleta incremental antes do corte de emissão
e acompanhe a disponibilidade das referências. Inicie e verifique a API.

```powershell
docker compose @composeFiles up -d api
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8000/ready
Invoke-RestMethod http://127.0.0.1:8000/v1/model
```

`/health` verifica o processo. `/ready` retorna 200 quando o PostgreSQL e a
versão aprovada estão acessíveis. `/v1/model` confirma a URI, o run ID e o hash
carregados. Use um proxy com HTTPS, autenticação e controle de acesso para
expor a API. Para voltar a uma versão anterior, restaure o par nome/número do
modelo ou o digest anterior da aplicação, conforme o que mudou, e recrie a API.
As previsões emitidas ficam no volume.

| Sintoma | O que verificar |
| --- | --- |
| `/ready` retorna 503 | Migração, credencial da API no banco, nome e número da versão no Registry e credencial de leitura do DagsHub. |
| A emissão retorna 409 | Data alvo, horário do corte e conclusão da coleta e das revisões elegíveis antes do corte. |
| A imagem não baixa | Namespace, tag ou digest e visibilidade do repositório no Docker Hub. |

### Verificações executadas

- Busca AutoML e notebook executados com a série ERA5 do projeto.
- Hash do histórico restaurado no PostgreSQL Docker conferido. O Ridge
  recarregado reproduziu as 365 previsões de 2025.
- Imagem Linux testada com migrações, `/health` e consulta ao PostgreSQL.
  O pacote Ridge carregou em um teste offline. `/ready` retornou 503 com a
  versão de Registry em branco.
- A ativação do Ridge aguarda revisão e registro no DagsHub. A publicação da
  imagem distribui o software, com os artefatos de modelo no Registry.
