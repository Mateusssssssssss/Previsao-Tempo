# Segurança

## Verificar a imagem

Consulte a tag, o digest e a plataforma da imagem ao revisar um achado.
O GitHub Actions usa Trivy para analisar a imagem criada pelo CI e guarda o
relatório completo como `trivy-image`. Achados altos ou críticos com versão
corrigida disponível reprovam o job. O Docker Scout foi usado como segunda
fonte para a imagem publicada originalmente.
[Procedimento e resultados](docs/operacao.md#varredura-de-vulnerabilidades)

## Reportar uma vulnerabilidade

Use um canal privado para avisar o mantenedor. Se a opção **Report a
vulnerability** estiver habilitada na aba **Security** do GitHub, use esse
formulário. Informe a versão ou o digest, o componente, o identificador do
achado, o impacto e a versão corrigida, se houver. Remova tokens, senhas e
URLs com credenciais de relatórios e logs.

## Segredos e acesso

Use variáveis seguras no ambiente de execução para a conexão PostgreSQL e
o token de leitura do DagsHub. As credenciais de migração ficam separadas
das credenciais da API. Para acesso público contínuo, use HTTPS e controle
de acesso na rota de emissão. [Configuração no Azure](docs/deployment.md)
