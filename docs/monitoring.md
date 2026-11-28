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
| Job `monitor_drift` do Dagster | Mudanças nas distribuições das features das previsões emitidas. |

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
emissões. A reconciliação recorrente das previsões com a ERA5 e os painéis
operacionais estão previstos no AGENTS.md.

## Data drift com Evidently

O job `monitor_drift` usa as features realmente gravadas na emissão da
previsão. A agenda `daily_data_drift` roda às **08h em `America/Maceio`**
e termina a janela no último dia local completo. Cada versão de modelo é
avaliada separadamente.

Os parâmetros ficam em [`configs/monitoring.yaml`](../configs/monitoring.yaml).
A configuração inicial compara 30 dias alvo com as mesmas combinações de
mês e dia entre 2021 e 2024. A referência é reconstruída a partir da reanálise
ERA5 persistida e usa as mesmas defasagens das features do modelo. Revisões
da ERA5 podem alterar a referência em uma reexecução. O relatório registra
um hash da referência utilizada.

O Evidently mede a distância de Wasserstein normalizada. Uma feature tem
sinal de drift a partir de 0,3 e a janela dispara alerta quando pelo menos
40% das cinco features meteorológicas apresentam drift. As duas features
de calendário ficam fora da contagem. São necessários pelo menos 20
snapshots válidos da versão e 60 linhas de referência. Os limiares são
critérios operacionais para revisão e podem ser calibrados com o histórico.
[Algoritmos do Evidently](https://docs.evidentlyai.com/metrics/customize_data_drift)

Cada execução grava `summary.json` em `reports/monitoring/<data>/<execução>/`.
Com amostra suficiente, grava também o relatório HTML e o JSON do Evidently
por versão. O resumo indica dias sem previsão, entradas inválidas, tamanhos
das amostras e o status `no_predictions`, `insufficient_data`, `ok` ou
`drift`. O drift mede mudança nos dados. Para medir degradação do modelo,
compare também o erro com a referência quando ela estiver disponível.

### Disparar o CT no GitHub Actions

1. Envie [`ct.yml`](../.github/workflows/ct.yml) para `main`. Configure a
   identidade de despacho com permissão **Actions: write** somente para o
   repositório de destino.
2. No ambiente do Dagster, instale `.[orchestration]`, configure
   `WEATHER_DRIFT_GITHUB_REPOSITORY` como `owner/repo` e injete
   `WEATHER_DRIFT_GITHUB_TOKEN` como segredo do processo.
3. Aplique `alembic upgrade head` ao PostgreSQL desse ambiente. A conta do
   monitor precisa de leitura nos snapshots e no histórico e de
   `SELECT`, `INSERT` e `UPDATE` em `drift_notifications`.
4. Ative `daily_data_drift` no Dagster persistente. A primeira janela com
   drift abre um incidente e dispara o workflow. Janelas subsequentes com
   o mesmo drift mantêm o incidente. Uma janela `ok` permite abrir um novo
   incidente no próximo alerta. A reentrega usa o mesmo identificador.

O GitHub Actions recebe apenas o identificador do evento, a versão
monitorada e a data final da janela. O candidato é treinado com dados públicos
da ERA5 em PostgreSQL descartável. As métricas e o pipeline ficam no
artefato `candidate-<evento>` para revisão. A promoção continua no fluxo
de registro e aprovação do modelo.
[API de despacho do GitHub](https://docs.github.com/en/rest/actions/workflows#create-a-workflow-dispatch-event) · [CI, CD e CT](cicd-ct.md)

Para gerar um relatório manual no Launchpad, use a data alvo desejada com
`dispatch: false`. Informe uma data já encerrada no fuso do projeto.

```yaml
ops:
  evaluate_data_drift:
    config:
      window_end: "2026-11-27"
      dispatch: false
```

[Logs e diagnóstico no ACI](https://learn.microsoft.com/pt-br/azure/container-instances/container-instances-troubleshooting) · [Guia de operação](operacao.md)
