# Implantação no Azure Container Instances

Use a assinatura e o grupo de recursos que você já criou. O exemplo abaixo
publica a API como um contêiner Linux em um grupo do **Azure Container
Instances (ACI)**. A imagem vem do Docker Hub. O banco e o Model Registry são
dependências externas ao contêiner da API.

O build, o arranque e as rotas foram validados em Docker local. Esta
documentação usa valores sugeridos para os recursos do Azure. Consulte a
instância criada na sua assinatura para confirmar a região, o FQDN e o estado
do deploy. [Criação no portal do Azure](https://learn.microsoft.com/pt-br/azure/container-instances/container-instances-quickstart-portal)

## 1. Preencher o portal

No portal, abra **Instâncias de contêiner → Criar**. Use as opções abaixo.
Os nomes das abas podem variar com o idioma do portal.

| Aba | Campo | Valor |
| --- | --- | --- |
| Básico | Assinatura | Selecione a assinatura que você criou. |
| Básico | Grupo de recursos | Selecione o grupo de recursos existente. |
| Básico | Nome do contêiner | Por exemplo, `previsao-tempo-api`. |
| Básico | Região | Escolha uma região compatível com sua assinatura e próxima do PostgreSQL. |
| Básico | Origem da imagem | **Outro registro (Other registry)** para usar o Docker Hub. |
| Básico | Tipo de imagem | **Pública (Public)** para esta imagem. **Privada (Private)** é usada com um repositório privado e requer credenciais de pull do registro. |
| Básico | Nome da imagem | `docker.io/mateusgab/previsao-tempo:0.1.0-20261127.2`. |
| Básico | Tipo de SO | **Linux**. |
| Básico | Tamanho | Para o primeiro teste, se a região oferecer, use **1 vCPU** e **1,5 GiB** como ponto de partida e acompanhe o consumo. |
| Rede | Tipo de rede | **Público** para verificar a API via IP e DNS no teste inicial. |
| Rede | Rótulo do nome de DNS | Escolha um nome disponível na região, como `previsao-tempo-api-<sufixo>`. |
| Rede | Portas | **8000**, protocolo **TCP**. Se a lista vier com 80, troque a porta para 8000. |
| Avançado | Política de reinicialização | **Ao falhar (OnFailure)**, conforme o fluxo descrito. |
| Avançado | Variáveis de ambiente | Preencha conforme a seção abaixo para conectar o banco e carregar o modelo. |

O ACI pode incluir um hash no FQDN gerado. Copie o endereço da **Visão geral**
após criar o recurso. O protocolo para o teste direto nesta imagem é HTTP na
porta 8000. A opção **Ao falhar** reinicia o processo em saídas com erro.
Para uma API contínua que também precisa voltar após uma saída normal,
selecione **Sempre (Always)**. [Rede e DNS no portal](https://learn.microsoft.com/pt-br/azure/container-instances/container-instances-quickstart-portal) · [Políticas de reinicialização](https://learn.microsoft.com/pt-br/azure/container-instances/container-instances-restart-policy)

## 2. Configurar o PostgreSQL e o modelo

Para fazer apenas o teste de inicialização, crie a instância e acesse
`/health`. O modo completo exige um PostgreSQL alcançável a partir da rede
do ACI, com migrações aplicadas e histórico carregado. Uma opção é **Azure
Database for PostgreSQL Flexible Server**. Use o DNS real do servidor, TLS
e uma conta da API com os privilégios descritos no
[guia de operação](operacao.md#5-executar-com-a-configuração-de-produção).
O PostgreSQL local publicado pelo Compose fica no computador de
desenvolvimento. A instância do Azure usa sua própria rede. [TLS do PostgreSQL no Azure](https://learn.microsoft.com/en-us/azure/postgresql/security/security-tls)

Configure as variáveis abaixo em **Avançado → Variáveis de ambiente**. Use
valores seguros do Azure para a URL com senha e para o token. Se a interface
de criação que você estiver usando não expuser o tipo seguro, use
`secureValue` na definição do ACI ou `--secure-environment-variables` na
Azure CLI. No ACI, use os nomes que a aplicação lê diretamente.
[Variáveis de ambiente e valores seguros](https://learn.microsoft.com/pt-br/azure/container-instances/container-instances-environment-variables)

| Variável | Valor |
| --- | --- |
| `DATABASE_URL` | **Secreto**. URI PostgreSQL do ambiente, com usuário da API, senha e TLS. Exemplo de formato `postgresql+psycopg://<usuario>:<senha-codificada>@<servidor>:5432/<banco>?sslmode=verify-full`. Para verificação completa, configure a CA confiável no cliente. |
| `TRACKING_BACKEND` | `dagshub`. |
| `DAGSHUB_REPO_OWNER` | Proprietário do repositório DagsHub. |
| `DAGSHUB_REPO_NAME` | Nome do repositório DagsHub. |
| `DAGSHUB_USERNAME` | Login associado ao token, quando diferente do proprietário do repositório. |
| `DAGSHUB_USER_TOKEN` | **Secreto**. Token com permissão de leitura do modelo no DagsHub. |
| `MLFLOW_MODEL_NAME` | Nome exato retornado pelo Model Registry. |
| `MLFLOW_MODEL_VERSION` | Número da versão aprovada que você registrou no DagsHub. |

Execute a migração e a carga inicial a partir de um ambiente autorizado a
acessar o banco. A API carrega no startup a versão numérica aprovada. O
[guia de operação](operacao.md) mostra os comandos de migração, ingestão e
registro no MLflow.

## 3. Revisar, criar e verificar

1. Selecione **Revisar + criar** e confira assinatura, grupo, imagem, SO,
   rede e porta.
2. Após a validação do portal, selecione **Criar** e depois **Ir para o
   recurso**. Copie o FQDN da **Visão geral**.
3. Verifique primeiro a saúde do processo. Com PostgreSQL e Registry
   configurados, confira a prontidão e a versão carregada.

```powershell
$base = 'http://<FQDN-da-instancia>:8000'
Invoke-RestMethod "$base/health"
Invoke-RestMethod "$base/ready"
Invoke-RestMethod "$base/v1/model"
```

A interface Swagger fica em `http://<FQDN-da-instancia>:8000/docs`.
`/health` retorna 200 quando o processo responde. `/ready` retorna 503
enquanto o banco migrado ou a versão aprovada estiver indisponível. Use
**Contêineres → Logs** no recurso para diagnosticar problemas de pull,
inicialização e dependências. [Solucionar problemas no ACI](https://learn.microsoft.com/pt-br/azure/container-instances/container-instances-troubleshooting)

## 4. Atualizar e operar

Para testar uma atualização, crie ou atualize o contêiner com a nova tag e
confira `/health`, `/ready` e `/v1/model`. Registre o digest da imagem e a
versão numérica do modelo usados. Para rollback, reaplique o digest anterior
ou a versão anterior do modelo, conforme a alteração, e confira novamente as
rotas de verificação.

Para uso público contínuo, configure HTTPS na frente da API e restrinja a
rota de emissão `POST /v1/forecasts` com controle de acesso. O teste direto
com IP público usa HTTP. Para uma implantação privada, configure a rede
virtual e a conectividade com o banco e use um ponto de entrada autorizado
para servir tráfego. Ao encerrar um teste, gerencie a instância individual
para preservar outros recursos do mesmo grupo. [TLS no ACI](https://learn.microsoft.com/pt-br/azure/container-instances/container-instances-container-group-ssl) · [ACI em rede virtual](https://learn.microsoft.com/pt-br/azure/container-instances/container-instances-vnet)

[Automatizar por GitHub Actions](cicd-ct.md) · [Voltar ao README do Docker](docker/README.md) · [Verificação e monitoramento](monitoring.md)
