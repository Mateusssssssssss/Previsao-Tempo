# Verificação e monitoramento

Use a tabela ao validar um deploy e ao investigar uma falha. Para ACI, abra
**Contêineres → Logs** e confira o estado e os eventos do recurso. Para o
Compose, use `docker compose ps` e `docker compose logs api postgres`.

| Sinal | Uso |
| --- | --- |
| `GET /health` | Processo HTTP em execução. |
| `GET /ready` | Banco acessível e versão aprovada do modelo carregada. |
| `GET /v1/model` | Nome e URI do modelo, run ID e hash da versão em uso. |
| `GET /v1/forecasts?target_date=AAAA-MM-DD` | Consulta do histórico de previsões persistidas para uma data. |
| Logs de ingestão e `ingestion_runs` | Janelas coletadas, alterações da referência e falhas de coleta. |
| Artefato `trivy-image` do GitHub Actions | Achados Debian e Python da imagem construída na execução do CI. |

Em caso de 503, verifique se a API acessa o PostgreSQL migrado e se consegue
carregar o nome e a versão aprovados no Registry. A API carrega o modelo
durante o startup. Se o Registry falhar nessa etapa, restabeleça a conexão
e reinicie o contêiner para que a API tente carregar novamente. Um 409 na
emissão indica que a data, o horário ou a disponibilidade das referências
impede o cálculo. O [guia de implantação](deployment.md) inclui os comandos
de verificação.

Para interpretar desempenho, separe as métricas de backtesting do erro das
previsões emitidas. MAE, RMSE e viés em produção exigem reconciliar cada
previsão com a reanálise ERA5 correspondente quando ela estiver disponível.
O projeto possui notebook de avaliação retrospectiva e histórico de
emissões. Alertas contínuos, reconciliação recorrente e painéis operacionais
estão previstos no AGENTS.md.

[Logs e diagnóstico no ACI](https://learn.microsoft.com/pt-br/azure/container-instances/container-instances-troubleshooting) · [Guia de operação](operacao.md)
