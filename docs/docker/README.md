# Docker, Docker Hub e Azure

A imagem Linux da API usa Python 3.12.16 sobre Debian 13, FastAPI e Uvicorn.
O Dockerfile instala as dependências em uma etapa de build e executa a aplicação
com o usuário 10001. A API escuta na porta **8000/TCP**. O PostgreSQL roda em
um serviço separado no Compose e guarda os dados em um volume persistente.

## Imagem publicada

| Campo | Valor |
| --- | --- |
| Registro | Docker Hub |
| Repositório | `mateusgab/previsao-tempo` |
| Visibilidade | Pública, com manifesto confirmado sem login |
| Tag corrigida | `0.1.0-20261127.2` |
| Plataforma validada | `linux/amd64` |
| Porta da aplicação | `8000/TCP` |

```powershell
docker pull --platform linux/amd64 mateusgab/previsao-tempo:0.1.0-20261127.2
```

Para fixar os bytes da imagem em uma implantação, use o digest. [Tags no Docker Hub](https://hub.docker.com/r/mateusgab/previsao-tempo/tags)

```text
docker.io/mateusgab/previsao-tempo@sha256:6bcbf52abe44275f9475f08c73870d3186cc3e88df038d2a2a95f53ea2fbae14
```

## Executar localmente

Na raiz do projeto, configure o `.env` a partir de `.env.example` se ele
ainda não existir. Use o serviço `tools` para aplicar as migrações. O
`compose.yaml` constrói uma imagem reutilizada pela API e pelo serviço de
ferramentas.

```powershell
docker compose up -d --wait postgres
docker compose run --rm --build tools
docker compose up -d --no-build api
Invoke-RestMethod http://127.0.0.1:8000/health
```

Use `docker compose run --rm tools weather-forecast backfill` para carregar
um banco novo. A API fica disponível no loopback na porta definida por
`API_PORT`, com padrão 8000. A consulta ao histórico usa o PostgreSQL e a
emissão depende da versão aprovada no Model Registry do DagsHub. Consulte o
[guia de operação](../operacao.md) para AutoML, registro e ativação.

Para testar em um host Docker a mesma imagem do Docker Hub, configure
`WEATHER_IMAGE` com a tag ou o digest acima. O arquivo
`compose.production.yaml` é aplicado sobre `compose.yaml`, exige credenciais
de runtime para a API e mantém a porta do PostgreSQL interna à rede Docker.

```powershell
$composeFiles = @("-f", "compose.yaml", "-f", "compose.production.yaml")
docker compose @composeFiles pull api postgres
docker compose @composeFiles run --rm tools
docker compose @composeFiles up -d api
```

## Azure Container Instances

No Azure, o **Container Instances (ACI)** inicia a imagem pública do Docker
Hub diretamente. A assinatura e o grupo de recursos são os que você já criou.
Use **Linux**, exponha **8000/TCP** para o teste público e consulte o FQDN
gerado na página da instância. O passo a passo inclui o formulário completo,
os segredos de runtime e a validação das rotas. [Implantação no portal do Azure](../deployment.md)

## Testes e segurança da imagem

| Ferramenta | Uso no projeto |
| --- | --- |
| GitHub Actions | Executa lint, testes Python e PostgreSQL, build, varredura e teste HTTP em contêiner. |
| Ruff e pytest | Verificam o código, a inferência, as migrações e a persistência. |
| Trivy 0.76.2 | Analisa os pacotes Debian e Python da imagem. O CI salva `trivy-image` e falha em achados altos ou críticos com correção disponível. |
| Docker Scout | Analisou a imagem pública original e gerou um relatório SARIF. |

Na comparação com Trivy, a tag corrigida passou de 9 para **0 achados críticos**
e de 51 para **0 achados altos ou críticos com correção disponível**. O relatório
indicou 53 achados altos em pacotes Debian sem versão corrigida na base usada
na varredura. [Resultados e reprodução da varredura](../operacao.md#varredura-de-vulnerabilidades)

```powershell
docker run --rm aquasec/trivy:0.76.2 image --image-src remote --scanners vuln mateusgab/previsao-tempo:0.1.0-20261127.2
docker scout cves --platform linux/amd64 registry://mateusgab/previsao-tempo:0.1.0-20261127.2
```

[Política de segurança](../../SECURITY.md) · [Monitoramento](../monitoring.md) · [Arquitetura](../architecture.md)
