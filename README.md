# Sentinela PIX

Score de risco de PIX em tempo real, detecção de redes de contas laranja, fila de analistas com
explicações geradas por IA e monitoramento em produção, tudo sobre um **banco digital simulado**.

> **Aviso:** projeto educacional e de portfólio, construído inteiramente com dados sintéticos.
> Não representa sistemas, políticas ou dados de nenhuma instituição financeira real. Os padrões
> de fraude são simplificados e descritos em nível geral, com finalidade de prevenção.

## O problema

O PIX cai na hora e quase nunca volta. O banco tem poucos milissegundos para decidir se libera,
pede confirmação ou segura, e os dois erros custam: a fraude que passa vira prejuízo, e o
cliente honesto parado vira atrito. Este projeto monta o caminho inteiro dessa decisão e mede
cada parte: dados, modelo, tempo real, fila de analistas e o que acontece quando o golpe muda.

## Resultados

| Pergunta | Resposta medida |
|---|---|
| O modelo vale a pena? | Custo do mês 82% menor que o das regras (R$ 23,8 mil contra R$ 133,6 mil) |
| Dá tempo de decidir? | p99 de 10 ms por PIX com o computador livre; passou de 100 ms em um pico com tudo ligado |
| Acha redes de laranjas? | 12 de 12 anéis no teste, com 1 conta legítima marcada |
| Percebe quando o golpe muda? | Sim, em 17 dias, pelo recall. O PSI de todos os PIX nunca avisou |
| Retreinar resolveu? | Pega 97% das fraudes contra 88%, mas perdeu um golpe grande: não foi promovido |

## Arquitetura

```mermaid
flowchart LR
    SIM[Simulador] -->|pix.transactions| K[(Redpanda)]
    K --> C[Consumidor de score]
    R[(Redis<br/>janelas por conta)] <--> C
    ML[MLflow<br/>campeão e desafiante] --> C
    C -->|pix.decisions| K
    C --> PG[(PostgreSQL)]
    C -.->|modo sombra| PG
    API[API de score<br/>FastAPI] <--> R
    PG --> Q[Fila do analista<br/>+ explicação do LLM]
    Q -->|rótulos| T[Retreino<br/>Prefect]
    T --> ML
    G[Grafo de laranjas] --> R
    PG --> G
    C --> P[Prometheus]
    API --> P
    P --> GR[Grafana<br/>painéis e alertas]
    D[Monitor de deriva] --> PG
    PG --> GR
```

## Status

| Fase | Entrega | Status |
|---|---|---|
| 1 | Simulador de banco e streaming | concluída |
| 2 | Features, linha de base com regras, LightGBM, curva de custo | concluída |
| 3 | Score em tempo real (FastAPI + Redis + Kafka), p99 de 10 ms por PIX | concluída |
| 4 | Grafo de contas laranja: 12 de 12 anéis no teste, 1 conta legítima marcada | concluída |
| 5 | Fila do analista e IA generativa (Claude), com checagem de números | concluída |
| 6 | Painéis e alertas, detecção de deriva, desafiante em modo sombra | concluída |

## Como rodar

Pré-requisitos: Docker, [uv](https://docs.astral.sh/uv/) e `make`.

```bash
make install    # dependências Python (uv sync)
make up         # Postgres, Redpanda (+ Console), Redis, Grafana; cria o .env a partir do .env.example
make simulate   # gera 6 meses de histórico (Parquet em data/) e carrega no Postgres
make stream     # publica transações em pix.transactions (RATE=50 por segundo; Ctrl+C para parar)
make analyze    # gráficos e relatório em docs/fase1_analise.md
make model      # features, treino (registra no MLflow) e avaliação em docs/fase2_avaliacao.md
make online-warm   # prepara o Redis com o cadastro e o histórico (antes do tempo real)
make parity        # confere que as features em tempo real batem com as do treino
make api           # API de score em http://127.0.0.1:8000 (make api-4: 4 processos)
make score-stream  # consumidor: pix.transactions -> score -> pix.decisions + Postgres
make load-test     # teste de carga com Locust (com a API no ar)
make latency-report  # docs/fase3_latencia.md
make graph         # detecta anéis no histórico -> risk.rings, Redis e data/graph/
make graph-eval    # avalia a detecção no ano inteiro: docs/fase4_grafo.md
make challenger    # treina o desafiante (com a feature do grafo) e compara: docs/fase4_desafiante.md
make promote       # desafiante vira campeão (make promote-revert volta o anterior)
make cases         # abre os casos e prepara a fila (make cases-demo: analista simulado decide)
make analyst-ui    # tela do analista em http://localhost:8501
make ai-eval       # avalia a IA: docs/fase5_ia.md
make routines      # agenda as rotinas diária e semanal (Prefect)
make drift-features  # features do 2º semestre, depois da mudança de tática
make retrain       # retreina o desafiante e compara: docs/fase6_desafiante.md
make drift         # monitor de deriva: docs/fase6_deriva.md e painéis
make shadow-report # custo e resultado do modo sombra: docs/fase6_sombra.md
make test       # testes
make lint       # ruff
```

| Serviço | Endereço |
|---|---|
| PostgreSQL | `127.0.0.1:15432` (porta alta para não colidir com outros Postgres na máquina) |
| Redpanda (API Kafka) | `127.0.0.1:19092` |
| Redpanda Console | http://localhost:8080 |
| Grafana | http://localhost:3000 (pasta *Sentinela PIX*: 5 painéis e 5 alertas prontos; porta em `GRAFANA_PORT`) |
| Redis | `127.0.0.1:6379` |
| MLflow | http://localhost:5000 (treinos e o modelo `sentinela-pix-risco`, alias `campeao`) |
| API de score | http://127.0.0.1:8000/docs (`POST /score`, `/health`, `/metrics`) |
| Prometheus | http://127.0.0.1:9090 (métricas da API e do consumidor) |
| Tela do analista | http://localhost:8501 (`make analyst-ui`) |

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
diferentes. É o que a detecção de deriva da Fase 6 precisa perceber.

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

## Fase 3: score em tempo real

Cada PIX publicado em `pix.transactions` recebe, em poucos milissegundos, um score do modelo
campeão e uma decisão: **aprovar**, **confirmar** (o cliente confirma no app), **segurar** (vai
para análise) ou **bloquear**. A decisão sai em `pix.decisions` e fica gravada em
`risk.scores` e `risk.decisions`, com as features usadas e as que mais pesaram.

```
pix.transactions ──► consumidor ──► features (Redis) ──► LightGBM ──► faixa de risco
                         │                                              │
                         └──── risk.scores / risk.decisions ◄───────────┴──► pix.decisions
```

### Resultados

Medido num notebook (Windows, Docker Desktop), com tudo rodando na mesma máquina.
Detalhes em [docs/fase3_latencia.md](docs/fase3_latencia.md).

| Medida | Resultado |
|---|---|
| Score por PIX, dentro do processo | p50 5,3 ms · p95 7,9 ms · p99 10,3 ms |
| API, 1 processo, 1 usuário | 143 PIX/s · p50 6 ms · p99 19 ms |
| API, 4 processos, 16 usuários | 486 PIX/s · p50 22 ms · p99 83 ms, nenhuma falha |
| Consumidor (1 processo), 20 mil PIX | 162 PIX/s · p99 12,6 ms por PIX |
| Paridade com o treino (20 mil PIX de junho) | 0 valores diferentes nas 24 features |

No trecho de streaming havia 18 fraudes: 16 foram bloqueadas, 1 foi para confirmação e 1 foi
segurada; nenhuma foi aprovada direto. É uma amostra pequena (poucas horas simuladas); a medida
de qualidade do modelo continua sendo a da Fase 2.

![Tempo por etapa](docs/img/fase3_etapas.png)

### Faixas de decisão

Os cortes saíram da precisão por faixa na validação (maio) e ficam em
[scoring_api/config.yaml](scoring_api/config.yaml):

| Score | Fraude na faixa (validação) | Decisão |
|---|---:|---|
| abaixo de 0,0081 (limiar de custo da Fase 2) | 0,0025% | aprovar |
| 0,0081 a 0,20 | 8% a 24% | confirmar |
| 0,20 a 0,95 | 34% a 69% | segurar |
| 0,95 ou mais | 95% | bloquear |

### Como funciona

1. **Features no Redis** ([features/online.py](features/online.py)). Por conta, o Redis guarda
   os PIX dos últimos 30 dias, a soma e a soma dos quadrados do log do valor, os destinatários e
   dispositivos já usados, e os pagadores das últimas 24 h de cada conta destino. Cada PIX custa
   duas idas ao Redis: uma leitura e uma escrita.
2. **Aquecimento** (`make online-warm`). O estado é montado de uma vez a partir do histórico,
   com pandas, em vez de reprocessar 3 milhões de PIX um a um: 35 s.
3. **Paridade** (`make parity` e [tests/test_online.py](tests/test_online.py)). Os PIX
   seguintes a um corte passam um a um pelo cálculo em tempo real e são comparados com as
   features do treino. Se as duas versões divergirem, o modelo erra sem avisar ninguém.
4. **Score** ([scoring_api/service.py](scoring_api/service.py)). A API e o consumidor usam o
   mesmo código. O modelo vem do MLflow pelo alias `campeao`; se o MLflow estiver fora do ar, a
   versão local é usada, com aviso no log.
5. **Consumidor** ([scoring_api/consumer.py](scoring_api/consumer.py)). Lê em lotes, publica as
   decisões, grava no Postgres com COPY e só então confirma o offset: entrega "pelo menos uma
   vez". Se cair no meio do lote, o banco ignora o que já existe e o Redis reconhece os PIX já
   vistos, então nenhuma janela conta o mesmo PIX duas vezes.
6. **Métricas** ([scoring_api/metrics.py](scoring_api/metrics.py)). Latência por etapa,
   decisões por tipo, distribuição do score, erros e atraso do consumidor, coletados pelo
   Prometheus. Os painéis do Grafana entram na Fase 6.

### Três gargalos que o teste de carga mostrou

A primeira rodada deu 6 PIX/s com 1 usuário e 90 ms de mediana. Medindo cada etapa:

- **`localhost` no endereço do Redis:** no Windows, cada ida ao Redis custava o dobro. Com
  `127.0.0.1`, as features caíram de 9,7 ms para 4,2 ms.
- **LightGBM abrindo várias threads para uma linha só:** com `num_threads=1`, o modelo caiu de
  2,7 ms para 0,5 ms. Sob carga, a disputa de threads chegava a travar requisições por segundos.
- **SHAP em todo PIX:** a explicação custava mais que o score (6 ms). Agora só é calculada
  quando a decisão não é aprovar, ou seja, quando alguém vai olhar o caso.

Depois disso: 143 PIX/s com 1 usuário e 6 ms de mediana.

### Limitações conhecidas (Fase 3)

- Tudo roda no mesmo notebook: o Locust disputa CPU com a API, então a vazão máxima medida é
  um piso, não o teto.
- Um consumidor faz cerca de 160 PIX/s, limitado pelas duas idas ao Redis por PIX. O tópico tem
  6 partições (chave = conta de origem), então dá para rodar até 6 consumidores em paralelo.
  Com mais de um, as janelas da conta destino podem receber PIX de partições diferentes fora de
  ordem por alguns milissegundos.
- Com vários processos na API, cada um expõe as próprias métricas em `/metrics`; para somar
  tudo seria preciso o modo multiprocesso do cliente Prometheus.
- Se um PIX for reprocessado depois de uma queda, o score é recalculado com o estado que já o
  inclui (o banco mantém o primeiro score gravado).

## Fase 4: grafo de contas laranja

Um golpe com contas laranja não aparece num PIX isolado: aparece no desenho do dinheiro. Várias
pessoas sem relação entre si pagam contas abertas há pouco tempo, que repassam quase tudo em
poucas horas para as mesmas contas agregadoras. A Fase 4 procura esse desenho no grafo de
transferências, uma vez por dia, e devolve o resultado ao modelo como uma feature nova.

![Anel detectado](docs/img/fase4_anel.png)

### Resultados

Os parâmetros foram escolhidos olhando só o 1º semestre (o histórico). O 2º semestre, com 12
dos 20 anéis, foi gerado pelo mesmo simulador e ficou como teste.

| | 1º semestre (escolha) | 2º semestre (teste) |
|---|---|---|
| Anéis encontrados | 9 de 9 | 12 de 12 |
| Contas de anel marcadas | 77 de 81 | 114 de 114 |
| Contas legítimas marcadas | 0 | 1 |
| Laranjas avulsas marcadas por engano | 0 | 0 |
| Atraso mediano até a 1ª marcação | 52 h | 14 h |
| PIX de vítimas que chegaram a uma conta já marcada | 124 de 206 | 592 de 797 |

Relatório completo em [docs/fase4_grafo.md](docs/fase4_grafo.md).

### O modelo com a feature nova (desafiante)

Mesmo teste da Fase 2 (junho, 528 mil PIX, 496 fraudes, 94 delas de anel). Cada modelo usa o
próprio limiar, escolhido na validação.

| | Campeão (v2, 24 features) | Desafiante (v4, 25 features) |
|---|---|---|
| PR-AUC | 0,904 | 0,918 |
| Fraudes pegas | 477 | 481 |
| Fraudes de anel pegas | 92 de 94 | 94 de 94 |
| Prejuízo que passou | R$ 19.673 | R$ 7.298 |
| Falsos positivos | 272 | 361 |

O desafiante deixa passar R$ 12 mil a menos em fraudes e gera 89 alertas falsos a mais (cerca
de R$ 1,3 mil de atrito, ao custo de R$ 15 cada). Com esse
resultado, promovi a versão 4 (`make promote`): é ela a campeã nas Fases 5 e 6. Detalhes em [docs/fase4_desafiante.md](docs/fase4_desafiante.md).

### Como funciona

1. **Janela de 7 dias, sem olhar o futuro.** A detecção do dia D roda à meia-noite e só vê PIX
   anteriores a D. Um teste confere que PIX posteriores não mudam nada.
2. **Contas candidatas**: abertas há até 90 dias, que receberam de pagadores novos e
   repassaram pelo menos metade desse valor em até 4 horas.
3. **Grafo** (NetworkX): cada repasse rápido vira uma aresta, com peso igual ao valor. Contas
   com mais de 30 pagadores na janela (lojas, empresas) ficam de fora.
4. **Comunidades** com Louvain (seed fixa). Vira anel a comunidade com pelo menos 2 candidatas
   que repassam para as mesmas agregadoras e pelo menos 4 contas no total.
5. **Saída**: `risk.rings` e `risk.ring_accounts` no Postgres, o hash `sp:anel` no Redis e
   `data/graph/marcacoes.parquet` para o treino.
6. **Feature `destino_em_anel`**: 1 se a conta destino foi marcada antes do PIX. No treino e no
   Redis ela guarda o instante da marcação, então dá o mesmo valor nos dois lados (paridade
   conferida nas 25 features, em 20 mil PIX de um dia com anel ativo).

### Decisões técnicas

- **Regra simples antes do Louvain.** O Louvain sozinho no grafo inteiro acha milhares de
  comunidades normais (família, trabalho). O filtro de contas candidatas reduz o grafo a algumas
  dezenas de nós por dia, e o Louvain só separa um anel do outro.
- **Resolução 0,5 no Louvain.** Com o valor padrão, um anel pequeno e todo ligado (4 laranjas
  pagando 2 agregadoras) era partido em dois pedaços de 3 contas, abaixo do mínimo. O teste com
  anel plantado pegou isso.
- **Mínimo de 4 contas por anel.** Com 3, apareciam 7 "anéis" falsos no 1º semestre (21 contas
  legítimas) e nenhum anel verdadeiro a mais.
- **Campeão e desafiante separados.** O retreino com a feature nova é registrado no MLflow com
  o alias `desafiante`. A troca do `campeao` é um comando separado (`make promote`), com volta
  (`make promote-revert`). A API aceita os dois modelos: cada um usa as features que conhece.
- **O 2º semestre foi gerado em lote** (`data/graph/segundo_semestre.parquet`) com o mesmo
  simulador do streaming. Sem isso só 9 dos 20 anéis estariam no histórico.

### Limitações conhecidas (Fase 4)

- O gabarito vem do mesmo simulador que gera os anéis, e os anéis simulados seguem um molde só.
  Num banco real os anéis mudam de forma, e os parâmetros precisariam de revisão constante.
- A detecção é diária: o primeiro dia de um anel passa sem marcação. Esse começo fica com o
  modelo da Fase 2, que já reconhece a maior parte dessas fraudes pelo comportamento do PIX.
- A marcação não bloqueia nada sozinha: vira uma feature do modelo e, na Fase 5, um alerta para
  o analista.
- O agendamento diário entrou na Fase 5 (`make routines`).

## Fase 5: fila do analista e IA generativa

Todo PIX que o score não aprova vira um caso numa fila. O analista vê o caso já explicado, com
o relato do cliente classificado, decide, e a decisão volta para o treino como rótulo.

### Como funciona

1. **Fila** (`risk.cases`): prioridade = perda esperada = score × valor, dobrada se a conta
   destino está num anel detectado. Um PIX de R$ 5 mil com 60% de risco vem antes de um de
   R$ 200 com 90%.
2. **Explicação** pelo Claude (`claude-opus-5-5`, saída estruturada validada com Pydantic). O
   prompt recebe uma lista de fatos já formatados (score, as 3 maiores contribuições SHAP e o
   contexto do PIX) e só pode citar números dessa lista.
3. **Checagem de números**: o sistema extrai cada número do texto e confere com os fatos. Se
   algum não estiver lá, pede de novo; se falhar outra vez, usa um texto padrão montado sem
   LLM. O analista vê a origem do texto.
4. **Relato do cliente** classificado numa taxonomia de 6 tipos (`ai/fraud_types.yaml`). O
   relato é tratado como dado: o prompt manda ignorar instruções dentro dele.
5. **Rascunho do MED** quando o analista confirma fraude, sempre com a marca "RASCUNHO –
   revisão humana obrigatória".
6. **Rótulos**: a decisão do analista substitui o gabarito no treino (`model/dataset.py`).
7. **Rotinas** (Prefect 3): diária às 03:00 (anéis, fila, rótulos) e semanal às segundas
   (features, retreino do desafiante, comparação). Nenhuma rotina promove modelo.

Toda chamada ao LLM vai para `ops.llm_calls` (tokens, custo estimado, latência, erro de
formato). Com `LLM_PROVIDER=offline`, tudo roda sem chave e sem custo, com respostas fixas: é o
modo dos testes e a linha de base das avaliações.

### Resultados (provedor offline)

Medido com `LLM_PROVIDER=offline`, porque ainda não há chave da Anthropic no `.env`. Os
números com o Claude entram em [docs/fase5_ia.md](docs/fase5_ia.md) ao rodar `make ai-eval`
com a chave.

| | Resultado |
|---|---|
| PIX do 2º semestre pontuados pelo stream | 140.000 |
| Casos abertos na fila | 241 |
| Chamadas registradas em `ops.llm_calls` | 770, nenhuma falha |
| Classificação por palavras-chave (linha de base, 120 relatos) | 75% de acerto |
| Pior tipo da linha de base | compra ou venda falsa, 50% |

Concordância com o analista (simulado, 95% de acerto), por decisão do modelo:

| Decisão do modelo | Confirmados como fraude |
|---|---|
| bloquear | 89% |
| segurar | 55% |
| confirmar | 14% |

A faixa "confirmar" pede confirmação ao cliente e acerta pouco: 86% desses casos eram
legítimos. É o preço de não bloquear direto, e é o próximo ajuste de limiar a medir.

### Decisões técnicas

- **Os números vêm do sistema, o texto vem do LLM.** A explicação é o ponto mais arriscado:
  um valor errado leva o analista a decidir errado. Por isso o LLM não calcula nada e o texto
  só passa se todos os números baterem.
- **Plano B sem LLM em todas as tarefas.** Se a API cair, recusar ou devolver formato
  inválido, a fila continua andando com texto padrão e classificação por palavras-chave.
- **Recusa por política**: as chamadas usam o fallback do servidor da Anthropic
  (`fallbacks="default"`), que tenta de novo num modelo de reserva na mesma chamada.
- **Prompts versionados** em `ai/prompts/` (`explicacao_v1`...). A versão vai junto em cada
  linha de `ops.llm_calls`, para comparar custo e qualidade entre versões.
- **Sem Langfuse.** A versão atual pede ClickHouse e armazenamento de objetos, muito para um
  notebook. `ops.llm_calls` cobre custo, tokens, latência e erros, com painel no Grafana.

### Um problema que esta fase encontrou

O Redis do Docker não tinha persistência. Depois de um reinício, ele voltou vazio e o
consumidor pontuou milhares de PIX com o cadastro em branco: toda conta parecia nova, e quase
tudo caiu em "confirmar", sem nenhum erro. Corrigido de dois jeitos: o Redis agora grava em
disco (volume + `appendonly`), e a API e o consumidor se recusam a começar se o Redis não
estiver aquecido (`sp:aquecido`).

### Limitações conhecidas (Fase 5)

- Os relatos e o analista que decide em `make cases-demo` são simulados a partir do gabarito,
  para a fila ter volume. Ficam marcados (`analista_simulado`) e não entram em nenhuma métrica
  do modelo.
- Os casos são de julho em diante, e o treino usa o 1º semestre. Por isso os rótulos dos
  analistas ainda não mudam o modelo: entram quando a janela de treino avançar. Hoje eles
  servem para medir a concordância analista × modelo.
- A classificação é avaliada em relatos sintéticos curtos, escritos para o teste. Relatos
  reais são mais longos e confusos.
- O agendamento usa o servidor temporário do Prefect: para rodar sem parar, seria preciso um
  servidor Prefect próprio.

## Fase 6: observabilidade e deriva

Em 01/08 o simulador muda a tática das fraudes: valores menores, espalhados em mais PIX e mais
destinos. Ninguém avisa o modelo. As perguntas são: quanto ele piora, quem percebe e o que fazer.

### Quanto piora

| | Julho | Agosto |
|---|---:|---:|
| Fraudes pegas | 98,0% | 89,0% |
| PR-AUC | 0,939 | 0,889 |
| Prejuízo que passou | R$ 1.694 | R$ 25.538 |

### Quem percebe

| Sinal | Alarmes falsos em julho | Dias até detectar |
|---|---:|---|
| PSI em todos os PIX | 0 de 25 dias | não detectou (máximo de 0,05; limite 0,2) |
| PSI só nos PIX alertados | 12 de 25 dias | já estava em alarme antes da mudança |
| Volume de alertas, 3 desvios | 0 de 31 dias | 20 |
| **Recall com rótulos atrasados em 10 dias** | **0 de 8 dias** | **17** |

![Sinais de deriva](docs/img/fase6_deriva.png)

O PSI é o indicador mais usado para deriva, e aqui ele não serviu. Fraude é cerca de 0,1% dos
PIX: ela pode mudar por completo sem mexer na distribuição geral. Medido só nos alertados ele
reage, mas também dispara com um anel novo, com o modelo indo bem. O que funcionou foi
acompanhar o acerto, mesmo esperando os rótulos. Detalhes em
[docs/fase6_deriva.md](docs/fase6_deriva.md).

### O que fazer: retreino e modo sombra

O desafiante (v5) aprende com abril a agosto, já com a tática nova, e roda em modo sombra:
pontua os mesmos PIX do campeão sem afetar nenhuma decisão. De 11/10 a 31/12, período que
nenhum dos dois viu:

| | Campeão (v4) | Desafiante (v5) |
|---|---:|---:|
| Fraudes pegas | 88,2% | 97,1% |
| Falsos positivos | 969 | 1.934 |
| Prejuízo que passou | R$ 86.228 | R$ 80.469 |
| Custo total | **R$ 100.763** | R$ 109.479 |

O desafiante pega mais fraudes e, mesmo assim, custa mais. Mais da metade do prejuízo dele vem
de um golpe só: 4 PIX de um comerciante na madrugada de 19/12, somando R$ 46,5 mil. O campeão deu
99% de risco a eles; o desafiante, quase zero. Treinado com fraudes de valor menor, ele aprendeu
que "muito movimento no mês = seguro". Sem esse cliente, ele custaria 38% menos que o campeão.

**Por isso não promovi a v5.** Num teste comum de "qual pega mais" ela venceria. Um próximo treino
precisa manter exemplos da tática antiga com peso maior. Comparação completa em
[docs/fase6_desafiante.md](docs/fase6_desafiante.md).

### Painéis e alertas

Cinco painéis no Grafana, em `observability/dashboards/`: tempo real, risco, operação, modelo e
IA generativa.

![Painel do modelo](docs/img/fase6_painel_modelo.png)

| Alerta | Como provoquei |
|---|---|
| p99 acima de 100 ms | pausas de 150 ms no Redis |
| Volume de alertas a 3 desvios da última hora | rajada de PIX de golpe na API |
| PSI acima de 0,2 | uma linha de teste em `ops.drift_daily`, apagada depois |
| Consumidor parado | derrubei o processo |
| Recall abaixo do esperado | disparou sozinho: a deriva é real |

Os quatro provocados voltaram ao normal quando a causa acabou.

### Latência com tudo ligado

| Medição | p99 |
|---|---:|
| Só o score, sem a sombra | 12 ms |
| Só o score, com a sombra | 10 ms |
| Streaming com todos os serviços no mesmo notebook, valor típico | 43 a 72 ms |
| Idem, no pior momento | cerca de 300 ms |

A sombra não pesa: 0,1 ms por PIX, e a diferença entre as duas primeiras linhas é ruído. O que pesa
é a máquina. Com 16 GB divididos entre 7 contêineres, o streaming e o navegador, a vazão ficou entre
60 e 95 PIX/s (162 na Fase 3) e a meta de 100 ms estourou por cerca de um minuto. O alerta de p99
disparou nessa hora, antes de eu provocá-lo.

### Decisões técnicas

- **A sombra roda depois da decisão.** O consumidor publica, grava e confirma o lote; só então o
  desafiante pontua, com as features já calculadas. Se ele falhar, perde-se a comparação, não a
  decisão. Um teste cobre isso. Custo medido em [docs/fase6_sombra.md](docs/fase6_sombra.md).
- **Limites fixados antes do resultado.** Os do PSI e dos desvios são os de mercado. Não ajustei o
  PSI dos alertados depois de ver os alarmes falsos: julho é o controle, e ajustar o limite nele
  esconderia o problema.
- **O piso do recall depende do volume.** Com poucas fraudes na janela a oscilação é maior, então
  o limite é a referência menos 3 erros-padrão, e não um número fixo.
- **Features do 2º semestre calculadas em partes.** São 6,6 milhões de PIX, e a conta inteira não
  cabe na memória do notebook. Separar por conta de origem e por conta de destino dá o mesmo
  resultado: 0 diferenças em 270 mil PIX comparados com o arquivo do treino.

### Um problema que esta fase encontrou

Ao ligar, o consumidor informava um atraso de 263 mil mensagens que não existia. Antes da
primeira leitura ele não tem posição, e o cálculo usava o tamanho do tópico inteiro. Só apareceu
quando a métrica virou painel. Agora ele parte do último offset confirmado, com teste.

### Limitações conhecidas (Fase 6)

- A mudança de tática é uma só, com data marcada. Na vida real ela é gradual e vem misturada.
- O recall em produção também depende de a vítima reclamar. Aqui todo rótulo chega em 10 dias, o
  que é otimista.
- O monitor percorre o semestre simulado de uma vez (`make drift`); não está nas rotinas do
  Prefect.
- A diferença de custo entre os modelos depende de poucos golpes grandes. Um período maior
  poderia mudar a conta.
- O painel de IA generativa mostra custo zero porque só rodei o modo offline, sem chave de LLM.
- Os alertas aparecem no Grafana, mas nenhum destino (e-mail, Slack) está configurado.

## LGPD e explicabilidade

- **Nenhum dado pessoal.** Clientes, contas e chaves são gerados (`cli_000123`, `acc_000123`).
- **Decisão automatizada (art. 20).** Todo PIX não aprovado guarda o score, a regra, a versão do
  modelo e as três features que mais pesaram (SHAP). Dá para explicar e revisar cada caso.
- **Revisão por uma pessoa.** Casos vão para a fila do analista, e o rascunho do MED sai sempre
  marcado para revisão. Nenhuma rotina troca o modelo sozinha.
- **O que faltaria num banco real:** prazo de retenção para `risk.scores`, controle de acesso por
  perfil e avaliação de viés por grupo de clientes, já que `perfil` é uma feature do modelo.

## Demonstração

Roteiro de 10 minutos em [docs/demo.md](docs/demo.md).

## Estrutura

```
simulator/        mundo, comportamento normal, fraudes, lote, carga, streaming, análise
streaming/        contratos dos eventos e produtor Kafka
common/           configurações lidas do .env
features/         contrato das features, cálculo histórico, tempo real (Redis) e aquecimento
scoring_api/      API de score, consumidor, faixas de decisão, métricas e gravação no banco
loadtest/         teste de carga com Locust
model/            regras de base, treino, métricas e curva de custo
evals/            avaliação do modelo, latência, IA e modo sombra
infra/postgres/   schemas e tabelas (executados na criação do volume)
drift/            features do 2º semestre, sinais de deriva e retreino
observability/    Prometheus, painéis e alertas do Grafana
graph/            detecção de anéis no grafo, avaliação contra o gabarito e figura
ai/               cliente do LLM, prompts versionados, taxonomia de golpes e checagem de números
cases/            fila de casos, rótulos dos analistas e o "mundo de fora" simulado
analyst_ui/       tela do analista (Streamlit)
flows/            rotinas agendadas (Prefect)
tests/            pytest
docs/             análises e imagens
```


## Solução de problemas

- **Grafana não sobe (porta 3000 ocupada):** troque `GRAFANA_PORT` no `.env`.
- **`uv` não encontrado no Windows:** o Makefile já usa `python -m uv` no Windows. Para chamar
  o `uv` direto no terminal, adicione `%APPDATA%\Python\Python312\Scripts` ao PATH.
- **Use `127.0.0.1`, não `localhost`:** no Windows, `localhost` pode resolver para IPv6 (`::1`),
  onde outro programa pode estar escutando na mesma porta. A conexão abre e nunca responde. Por
  isso o `.env.example` e o Redpanda (`--advertise-kafka-addr`) usam `127.0.0.1`. No Redis, além
  disso, `localhost` dobrava o tempo de cada ida (medido na Fase 3).
- **Porta ocupada:** troque `POSTGRES_PORT` no `.env`. O Redpanda Console (8080) usa uma porta
  comum em outros projetos; para treinar basta subir o necessário:
  `docker compose up -d --wait postgres mlflow`.
- **Erro 500 do Docker durante o treino:** o Docker Desktop ficou sem memória. Pare outros
  containers e reinicie o Docker Desktop.
- **API ou consumidor sem métricas no Prometheus:** eles rodam fora do Docker; o Prometheus os
  encontra por `host.docker.internal` nas portas 8000 e 9101. Veja em http://127.0.0.1:9090/targets.
- **Features zeradas no tempo real:** o Redis está vazio. Rode `make online-warm` antes da API
  ou do consumidor.
- **`&&` não funciona no PowerShell 5.1:** use `make check` (lint + testes) ou
  `make test; if ($?) { make lint }`.
