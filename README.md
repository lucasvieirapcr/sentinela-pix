# Sentinela PIX

Score de risco de PIX em tempo real, detecção de redes de contas laranja, fila de analistas com
explicações geradas por IA e monitoramento em produção, tudo sobre um **banco digital simulado**.

> **Aviso:** projeto educacional e de portfólio, construído inteiramente com dados sintéticos.
> Não representa sistemas, políticas ou dados de nenhuma instituição financeira real. Os padrões
> de fraude são simplificados e descritos em nível geral, com finalidade de prevenção.

## Status

| Fase | Entrega | Status |
|---|---|---|
| 1 | Simulador de banco e streaming | ✅ concluída |
| 2 | Features, linha de base com regras, LightGBM, curva de custo | ✅ concluída |
| 3 | Score em tempo real (FastAPI + Redis), p99 < 100 ms | ⏳ próxima |
| 4 | Grafo de contas laranja | — |
| 5 | Fila do analista e IA generativa | — |
| 6 | Observabilidade, deriva, campeão × desafiante | — |

## Como rodar

Pré-requisitos: Docker, [uv](https://docs.astral.sh/uv/) e `make`.

```bash
make install    # dependências Python (uv sync)
make up         # Postgres, Redpanda (+ Console), Redis, Grafana; cria o .env a partir do .env.example
make simulate   # gera 6 meses de histórico (Parquet em data/) e carrega no Postgres
make stream     # publica transações em pix.transactions (RATE=50 por segundo; Ctrl+C para parar)
make analyze    # gráficos e relatório em docs/fase1_analise.md
make model      # features, treino (registra no MLflow) e avaliação em docs/fase2_avaliacao.md
make test       # testes
make lint       # ruff
```

| Serviço | Endereço |
|---|---|
| PostgreSQL | `127.0.0.1:15432` (porta alta para não colidir com outros Postgres na máquina) |
| Redpanda (API Kafka) | `127.0.0.1:19092` |
| Redpanda Console | http://localhost:8080 |
| Grafana | http://localhost:3000 (fonte de dados PostgreSQL já provisionada) |
| Redis | `localhost:6379` |
| MLflow | http://localhost:5000 (treinos e o modelo `sentinela-pix-risco`, alias `campeao`) |

Para ver as mensagens chegando: abra o Console em http://localhost:8080 → *Topics* →
`pix.transactions`, ou rode
`docker compose exec redpanda rpk topic consume pix.transactions -n 3`.

## Fase 1: simulador e streaming

### O que o simulador gera

**Volume padrão:** 10 mil clientes, 6 meses de histórico. Os números finais ficam em
[docs/fase1_analise.md](docs/fase1_analise.md).

O simulador ([simulator/](simulator/)) funciona em duas etapas, sempre com seed fixa:

**1. O mundo**, montado uma vez em [world.py](simulator/world.py):
- **Clientes** de cinco perfis: assalariado, autônomo, aposentado, estudante e pequeno comerciante.
  Cada perfil tem renda log-normal, horários típicos (mistura de picos), valor típico, frequência
  de PIX e número de contatos.
- **Contas** com data de abertura. 3% das contas legítimas são abertas durante o período, para que
  "conta nova" não vire sinônimo de fraude.
- **Chaves PIX** e **dispositivos**, todos claramente fictícios: `cpf-sint-000123`,
  `cli_000123@exemplo.invalid`, `dev_…`. Há trocas legítimas de celular ao longo do tempo.
- **Rede de contatos:** cada cliente tem destinatários habituais com pesos de Zipf (o cônjuge
  recebe muito mais que o décimo contato). É essa estrutura que dá sentido a features como
  "destinatário novo".
- **Pagamentos recorrentes** (aluguel, escola), com dia fixo no mês.
- **A agenda de golpes**: quem é vítima, quando, e quais contas formam cada anel de laranjas.

**2. Os dias**, gerados em [behavior.py](simulator/behavior.py) e [fraud.py](simulator/fraud.py):
- **PIX por cliente por dia:** Poisson(taxa do perfil × atividade individual × sazonalidade). A
  sazonalidade é +50% nos dias 5 e 20, mais movimento na sexta e no sábado, queda no domingo e
  efeito de feriados e datas comemorativas.
- **Destinatário:** um contato habitual em 85% dos casos. Nos outros é alguém novo, em geral
  um comerciante.
- **Valor:** log-normal em torno do valor típico do cliente.
- **Ruído legítimo proposital:** compras altas para destinatários novos e troca de celular
  seguida de pagamento alto. Sem isso o modelo da Fase 2 teria um problema fácil demais.

| Fraude (nível geral) | Como aparece nos dados |
|---|---|
| `valor_alto_destino_novo` | PIX de 5 a 20× o valor típico da vítima para uma conta recente |
| `sequencia_rapida` | 3 a 8 PIX em até 20 minutos saindo da mesma conta |
| `troca_dispositivo` | dispositivo nunca visto e, minutos ou horas depois, transferência alta |
| `anel_laranja` / `anel_laranja_repasse` | contas recentes recebem de várias vítimas sem relação entre si e repassam de 80% a 95% para uma segunda camada |

**Mudança de tática** (`fraud.tactic_change`): a partir de 01/08/2026, já no período de streaming,
os golpes passam a usar valores ~65% menores, divididos em 2 a 4 transações para destinos
diferentes. Esse é o insumo para o teste de deriva da Fase 6.

**Gabarito separado:** a transação não carrega `is_fraud`, `fraud_type` nem `ring_id`. Esses
campos ficam em `sim.ground_truth`, `sim.ring_accounts` e no tópico `sim.ground_truth`. Um teste
garante que o evento publicado em `pix.transactions` rejeita qualquer campo de rótulo.

### Lote e streaming

- `make simulate` gera os dias 0 a 179 em Parquet (`data/bank/*.parquet`,
  `data/sim/*.parquet`) e carrega tudo no Postgres via `COPY`.
- `make stream` continua **o mesmo mundo** a partir do dia 180 e publica em `pix.transactions`
  (chave = conta de origem) e o rótulo em `sim.ground_truth`.

Cada dia tem seu próprio gerador aleatório, derivado de `(seed, dia)`. Por isso o streaming
começa no dia 180 sem regerar o histórico, e o resultado é idêntico ao que o lote produziria.

### Decisões técnicas

- **Redpanda em vez de Kafka:** usa a mesma API, então o código com `confluent-kafka` funcionaria
  num Kafka real. Roda em um binário único, sem ZooKeeper e sem configurar cluster, com pouca
  memória: dá para subir tudo com `docker compose up` num notebook.
- **Chave da mensagem = conta de origem:** todas as transações de uma conta caem na mesma
  partição e chegam em ordem. As features por janela ("PIX nos últimos 5 min") dependem disso.
- **Tempo do evento × tempo de processamento:** `ocorrida_em` segue o calendário simulado e a
  taxa (`RATE`) controla só a vazão. As janelas de features usarão o tempo do evento, como
  em sistemas reais com eventos atrasados.
- **Produtor idempotente com `acks=all`:** se houver nova tentativa, não há duplicatas nem perdas.
- **Contratos com Pydantic (`extra="forbid"`):** um rótulo que vaze para o evento é barrado antes
  da publicação.
- **Parquet + COPY:** Parquet é colunar e rápido para a análise e o treino. `COPY` é o caminho de
  carga em massa do Postgres. Nas tabelas grandes, a chave primária e os índices são removidos
  durante a carga e recriados no fim. Medido: a carga de 3,2 milhões de transações caiu de **21 min** para **4 min**.
- **Vetorização com numpy:** um dia inteiro (~18 mil PIX) é gerado com operações em arrays, sem
  laço por transação.
- **Ids aleatórios** para dispositivos e chaves aleatórias: um id sequencial revelaria a ordem de
  criação e poderia vazar quem é laranja.

### Os dados se parecem com comportamento real?

Veja [docs/fase1_analise.md](docs/fase1_analise.md): horários e valores por perfil, sazonalidade,
fraudes por tipo, sinais que distinguem fraude (e onde eles se confundem com compras legítimas) e
o desenho de um anel de laranjas.

![Anel de laranjas](docs/img/fase1_anel.png)

### Limitações conhecidas (Fase 1)

- Todas as contas são do mesmo banco. Na vida real, boa parte dos PIX vai para outras
  instituições, sobre as quais o banco sabe pouco.
- Não há saldo: os valores têm teto proporcional à renda, mas não se acompanha o dinheiro
  disponível.
- A taxa de fraude (~0,1% das transações) é maior que a real, para haver exemplos de treino.
- O cadastro carregado no Postgres inclui contas que só serão abertas no período de streaming.
  As consultas de tempo real filtram por `aberta_em`.

## Fase 2: features e modelo

### Resultado no teste (junho, um mês que o modelo nunca viu)

| | Alertas | Precisão | Recall (qtd) | Recall (R$) | Falsos positivos | Custo do mês |
|---|---:|---:|---:|---:|---:|---:|
| Regras (linha de base) | 2.368 | 8,1% | 38,7% | 74,2% | 2.176 | R$ 133.638 |
| **LightGBM** | **749** | **63,7%** | **96,2%** | **95,0%** | **272** | **R$ 23.753** |

PR-AUC 0,904. O modelo gera 1,4 alerta a cada mil PIX e o custo do mês cai 82% em relação às
regras. Relatório completo, com recall por tipo de golpe, curva de custo e SHAP:
[docs/fase2_avaliacao.md](docs/fase2_avaliacao.md).

![Curva de custo](docs/img/fase2_curva_custo.png)

### Como funciona

1. **Features** ([features/historical.py](features/historical.py)): 24 colunas por PIX, todas
   calculadas só com o que aconteceu antes dele. Valor em relação ao histórico do cliente,
   destinatário novo, idade da conta e da chave de destino, janelas de 5 min, 1 h, 24 h e 30 dias,
   dispositivo novo e quantos pagadores distintos a conta destino recebeu em 24 h. O contrato
   fica em [features/spec.py](features/spec.py), para a Fase 3 calcular igual no Redis.
2. **Linha de base** ([model/rules.py](model/rules.py)): quatro regras do tipo que uma equipe de
   prevenção escreveria sem modelo.
3. **LightGBM** ([model/train.py](model/train.py)) com validação no tempo: treino de fevereiro a
   abril, validação em maio, teste em junho.
4. **Limiar pelo custo** ([model/metrics.py](model/metrics.py)): custo = fraude que passa + falsos
   positivos × R$ 15. O limiar sai da validação; o teste só mede.
5. **MLflow** guarda parâmetros, métricas e o modelo, registrado com o alias `campeao`, que a
   Fase 3 vai carregar.

### Decisões técnicas

- **Por que LightGBM:** dados tabulares, com relações não lineares ("valor alto" só é suspeito se
  o destino for novo). Árvores com boosting são o padrão do mercado para isso: treinam 1,5 milhão
  de linhas em segundos, aceitam valores faltantes e pontuam em menos de um milissegundo.
- **Por que validação no tempo:** fraude muda com o tempo. Embaralhar as datas deixaria o modelo
  "ver o futuro" e daria números otimistas que não se repetem em produção.
- **Por que o limiar não é 0,5:** o que importa é dinheiro. Uma fraude perdida custa o valor do
  PIX; um falso positivo custa atrito. O limiar ótimo ficou em 0,008, bem abaixo de 0,5, porque
  deixar passar uma fraude de R$ 2 mil custa muito mais do que incomodar um cliente.
- **Por que SHAP:** cada score vem com a contribuição de cada feature. É a base da explicação para
  o analista (Fase 5) e um requisito de explicabilidade em decisões automatizadas (LGPD, art. 20).
  O LightGBM calcula o SHAP exato (TreeSHAP) com `pred_contrib=True`, sem biblioteca extra.
- **Por que PR-AUC e não acurácia:** com 0,09% de fraude, um modelo que aprova tudo tem 99,9% de
  acurácia e não serve para nada.

### Um erro que a validação no tempo pegou

A primeira versão tinha a feature "quantos PIX o cliente já fez". No teste, 60 fraudes óbvias
(valor em média 8x acima do normal, conta destino com cerca de 30 dias) receberam score perto de
zero. O motivo: essa contagem só cresce com o tempo. Em junho esses clientes tinham de 500 a 2 mil
PIX, um histórico maior do que o visto no treino, e o modelo tinha aprendido que "muito histórico
= cliente seguro". Troquei
por "PIX nos últimos 30 dias", que não depende de quando a simulação começou. O recall foi de
86% para 96% e o PR-AUC de 0,84 para 0,90. Com embaralhamento aleatório esse erro não apareceria.

### Limitações conhecidas (Fase 2)

- Os sinais do simulador são fortes (as contas destino das fraudes são recentes). Num banco real
  os números seriam menores; o que vale é o método e a comparação com as regras.
- O custo do falso positivo é uma premissa: o relatório mostra o limiar para R$ 5, R$ 15 e R$ 50.
- A feature de grafo ("pertence a um anel") entra na Fase 4.

## Estrutura

```
simulator/        mundo, comportamento normal, fraudes, lote, carga, streaming, análise
streaming/        contratos dos eventos e produtor Kafka
common/           configurações lidas do .env
features/         features históricas e o contrato das features
model/            regras de base, treino, métricas e curva de custo
evals/            avaliação no teste e relatório
infra/postgres/   schemas e tabelas (executados na criação do volume)
observability/    provisionamento do Grafana
tests/            pytest
docs/             análises e imagens
```

As pastas das próximas fases (`scoring_api/`, `graph/`, `ai/`...) entram
quando cada fase começar.

## Solução de problemas

- **`uv` não encontrado no Windows:** o Makefile já usa `python -m uv` no Windows. Para chamar
  o `uv` direto no terminal, adicione `%APPDATA%\Python\Python312\Scripts` ao PATH.
- **Use `127.0.0.1`, não `localhost`:** no Windows, `localhost` pode resolver para IPv6 (`::1`),
  onde outro programa pode estar escutando na mesma porta. A conexão abre e nunca responde. Por
  isso o `.env.example` e o Redpanda (`--advertise-kafka-addr`) usam `127.0.0.1`.
- **Porta ocupada:** troque `POSTGRES_PORT` no `.env`. O Grafana (3000) e o Redpanda Console (8080)
  usam as mesmas portas de outros projetos comuns; para treinar basta subir o necessário:
  `docker compose up -d --wait postgres mlflow`.
- **Erro 500 do Docker durante o treino:** o Docker Desktop ficou sem memória. Pare outros
  containers e reinicie o Docker Desktop.
- **`&&` não funciona no PowerShell 5.1:** use `make check` (lint + testes) ou
  `make test; if ($?) { make lint }`.
