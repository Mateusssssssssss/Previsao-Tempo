# CI, CD e treinamento contínuo

O CI testa o código e a imagem. O CD publica essa mesma imagem no Docker
Hub e atualiza a API no Azure Container Instances. O treinamento contínuo
gera novas avaliações de modelos no Dagster. A versão que a API carrega
continua sendo escolhida no ambiente de produção.

## 1. O que o CI valida

1. A cada pull request e push em `main`, o workflow `ci.yml` roda Ruff e
   pytest com PostgreSQL descartável.
2. O job de contêiner constrói a imagem para Linux amd64 com o SHA do commit
   no rótulo OCI `org.opencontainers.image.revision`.
3. O Trivy 0.76.2 analisa a imagem. O relatório `trivy-image` fica disponível
   no GitHub Actions. Achados altos ou críticos com correção disponível
   reprovam o job.
4. O CI aplica as migrações e verifica a API por HTTP. Em um push aprovado
   em `main`, guarda a imagem testada e seu SHA-256 por 14 dias.

## 2. Preparar a publicação e o Azure

1. Nas configurações do GitHub, crie os ambientes `dockerhub-release` e
   `azure-production`. Restrinja os ambientes a tags de release, como
   `v*`. Configure revisores obrigatórios e impeça autoaprovação onde o
   plano do GitHub oferecer esses controles. Proteja `main` com as
   verificações do CI e restrinja quem pode criar tags e publicar releases.
2. No ambiente `dockerhub-release`, adicione os secrets
   `DOCKERHUB_USERNAME` e `DOCKERHUB_TOKEN`. Use um token dedicado com
   escrita no repositório público `mateusgab/previsao-tempo`. Habilite tags
   imutáveis no Docker Hub para as versões publicadas.
3. No Microsoft Entra, configure uma aplicação ou identidade gerenciada
   atribuída pelo usuário com credencial federada para o ambiente GitHub
   `azure-production`. Para o Azure público, o subject tem o formato
   `repo:<owner>/<repo>:environment:azure-production` e a audience é
   `api://AzureADTokenExchange`. Atribua à identidade permissões
   `Microsoft.ContainerInstance/containerGroups/read` e
   `Microsoft.ContainerInstance/containerGroups/write` no escopo mais
   restrito que permita atualizar o recurso.
4. Prepare um ACI Linux **privado**, com um contêiner de API na porta TCP
   8000 e uma sub-rede delegada. O workflow atualiza o ACI existente.
   A instância pública montada para testes pode continuar servindo para
   demonstração. O deploy de produção recusa um ACI público e configurações
   adicionais que ele não sabe preservar.
5. Configure um ponto de entrada **HTTPS** que encaminhe para o ACI privado,
   permita as verificações de leitura do workflow e proteja a emissão
   `POST /v1/forecasts`. O ACI precisa de saída de rede para o Docker Hub
   e DagsHub, além de acesso ao PostgreSQL migrado e preenchido. O runner do
   GitHub precisa alcançar o endereço HTTPS de verificação.

[Ambientes protegidos no GitHub](https://docs.github.com/en/actions/how-tos/deploy/configure-and-manage-deployments/manage-environments) · [OIDC no Azure](https://learn.microsoft.com/pt-br/azure/developer/github/connect-from-azure-openid-connect) · [Rede virtual no ACI](https://learn.microsoft.com/pt-br/azure/container-instances/container-instances-vnet) · [Tags imutáveis no Docker Hub](https://docs.docker.com/docker-hub/repos/manage/hub-images/immutable-tags/)

Preencha o ambiente GitHub `azure-production` com os dados abaixo.

| Tipo | Chaves | Valores |
| --- | --- | --- |
| Variável | `AZURE_CLIENT_ID`, `AZURE_TENANT_ID`, `AZURE_SUBSCRIPTION_ID` | IDs da identidade e da assinatura usados no login OIDC. |
| Variável | `AZURE_RESOURCE_GROUP`, `AZURE_ACI_NAME` | Grupo de recursos e nome do ACI privado existente. |
| Variável | `AZURE_HEALTH_ORIGIN` | Origem HTTPS para as verificações, como `https://tempo.exemplo.com`. |
| Variável | `DAGSHUB_REPO_OWNER`, `DAGSHUB_REPO_NAME`, `DAGSHUB_USERNAME` | Repositório de tracking e login do token, se diferente do proprietário. |
| Variável | `MLFLOW_MODEL_NAME`, `MLFLOW_MODEL_VERSION`, `MLFLOW_MODEL_SHA256` | Nome, número da versão aprovada e hash do artefato no Registry. Use o SHA-256 retornado pelo registro. |
| Secret | `DATABASE_URL` | Conexão `postgresql+psycopg://` com credencial da API e `sslmode=verify-full`. Configure a CA no cliente. |
| Secret | `DAGSHUB_USER_TOKEN` | Token dedicado de leitura dos artefatos do Registry. |

O job de deploy envia esses dois segredos ao ACI como `secureValue` em
runtime. O login no Azure usa a credencial federada do GitHub. A migração do
banco e o registro da versão aprovada são realizados pelo procedimento de
operação. [Variáveis seguras no ACI](https://learn.microsoft.com/pt-br/azure/container-instances/container-instances-environment-variables) · [Migrações e registro](operacao.md)

## 3. Publicar uma release e verificar o deploy

1. Envie o commit para `main` e espere o CI passar. Crie uma release estável
   nesse mesmo commit com tag no formato `vMAJOR.MINOR.PATCH`.
2. O `cd.yml` confirma que o último CI em `main` para o SHA da release
   passou. Ele baixa a imagem dessa execução e verifica checksum e rótulo
   OCI. Se o artefato tiver expirado, reexecute todos os jobs do CI no mesmo
   commit antes de tentar novamente.
3. O job de publicação recusa tags já existentes, envia a tag versionada ao
   Docker Hub e confere se o manifesto público tem o mesmo digest retornado
   pelo push.
4. Após a aprovação do ambiente Azure, o job atualiza o ACI pelo digest.
   Aguarda a instância em execução e confere `/health`, `/ready` e
   `/v1/model` por HTTPS. O nome, o número e o SHA-256 da versão servida
   precisam corresponder ao modelo aprovado.
5. Se somente o deploy falhar, corrija a configuração e reexecute **os jobs
   que falharam** para reutilizar a publicação. Se for preciso voltar
   atrás, use o digest anterior registrado no job e a configuração da
   versão anterior. A atualização reinicia o contêiner. [Atualizações no ACI](https://learn.microsoft.com/pt-br/azure/container-instances/container-instances-update)

## 4. Ativar o treinamento contínuo

O job `continuous_training` roda pelo Dagster. A agenda executa no
**dia 15 de cada mês às 10h no fuso `America/Maceio`**. A janela externa é
o mês anterior, já encerrado. O dia 15 permite aguardar a chegada da ERA5
segundo o atraso versionado. O job valida o atraso, atualiza a série até o
final do mês e exige que o histórico esteja completo antes de treinar.

Para configurar um teste local no Windows, use a raiz do projeto, com
`DATABASE_URL` apontando para um banco dedicado e já inicializado.

```powershell
python -m pip install -e ".[orchestration,tracking]"
$env:DAGSTER_HOME = Join-Path (Get-Location) '.local/dagster'
New-Item -ItemType Directory -Force $env:DAGSTER_HOME | Out-Null
dagster dev -m weather_forecast_mlops.orchestration.definitions
```

1. Abra a interface do Dagster e confira o job `continuous_training` e
   o schedule `monthly_candidate`.
2. Para executar manualmente no Launchpad, escolha um primeiro dia de mês
   posterior ao intervalo histórico e cuja referência esteja disponível.

```yaml
ops:
  train_monthly_candidate:
    config:
      holdout_start: "2026-10-01"
```

3. Para operação recorrente, mantenha um ambiente Dagster persistente com
   daemon ativo, conexão ao PostgreSQL, acesso à Open-Meteo e armazenamento
   persistente para os relatórios. Ative o schedule nesse ambiente. A
   execução agendada usa uma chave por mês.
4. Revise a pasta de saída indicada no log, incluindo manifesto,
   `search_trials.csv`, métricas e pipeline. O notebook 03 pode abrir a
   execução pelo caminho em `WEATHER_REPORT_RUN`. A busca escolhe o
   candidato nas janelas que antecedem o mês de avaliação e respeita o
   embargo configurado. O mês avalia o candidato congelado e as referências.
5. Se você aprovar um candidato, siga o registro no MLflow/DagsHub e atualize
   os três valores do modelo em `azure-production`. A agenda de treino
   termina na criação do candidato para revisão.

[Agendamentos no Dagster](https://docs.dagster.io/api/dagster/schedules-sensors) · [AutoML e registro](operacao.md)

## 5. Treinar quando o Evidently detectar drift

A agenda diária de monitoramento verifica as entradas reais da API por versão.
Quando abre um incidente de data drift, o Dagster dispara `ct.yml` em `main`
com um ID que o GitHub usa para deduplicar o evento. O workflow seleciona
o último mês completo de ERA5 que estaria disponível na data do alerta,
reutiliza `continuous_training` e publica um artefato de candidato. A agenda
mensal continua como opção para avaliações recorrentes.

O runner do GitHub baixa a ERA5 pública para um PostgreSQL descartável e
registra o resultado como artefato. O workflow recebe apenas metadados do
incidente. Cadastre o token de despacho no ambiente do Dagster e ative a
agenda diária conforme o [guia de monitoramento](monitoring.md#disparar-o-ct-no-github-actions).
