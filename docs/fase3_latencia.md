# Fase 3: latência do score em tempo real

Gerado por `make latency-report` em 15/12/2026 10:51, com o modelo versão 2. Tudo roda num notebook (Windows, Docker Desktop): API, Redis, Redpanda, Postgres e o próprio gerador de carga disputam a mesma CPU.

## 1. Tempo por etapa (dentro do processo, sem HTTP)

5.000 PIX de junho pontuados um a um, com o estado do Redis aquecido até 31/05 e atualizado a cada PIX.

| Etapa | p50 | p95 | p99 |
|---|---:|---:|---:|
| Features (1 ida ao Redis) | 2,8 ms | 4,7 ms | 6,3 ms |
| Modelo (LightGBM) | 0,38 ms | 0,56 ms | 0,69 ms |
| Explicação (SHAP, só se não aprovar) | 0,01 ms | 0,01 ms | 0,03 ms |
| Atualizar o estado (1 ida ao Redis) | 2,1 ms | 2,8 ms | 4,1 ms |
| **Total** | 5,3 ms | 7,9 ms | 10,3 ms |

![Tempo por etapa](img/fase3_etapas.png)

## 2. Teste de carga da API (Locust)

Cada usuário virtual manda um PIX, espera a resposta e manda o próximo, sem pausa. O teste usa `atualizar_estado=false` para não mexer nas janelas das contas.

| API | Usuários | Requisições | Falhas | PIX/s | p50 | p95 | p99 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 processo | 1 | 4.344 | 0 | 143 | 6 ms | 11 ms | 19 ms |
| 1 processo | 8 | 8.814 | 0 | 250 | 30 ms | 42 ms | 50 ms |
| 1 processo | 16 | 8.110 | 0 | 213 | 63 ms | 98 ms | 140 ms |
| 1 processo | 32 | 4.068 | 0 | 138 | 190 ms | 340 ms | 1100 ms |
| 4 processos | 8 | 11.565 | 0 | 381 | 14 ms | 36 ms | 120 ms |
| 4 processos | 16 | 14.819 | 0 | 486 | 22 ms | 61 ms | 83 ms |
| 4 processos | 32 | 16.698 | 0 | 461 | 50 ms | 81 ms | 110 ms |

![Carga](img/fase3_carga.png)

## 3. Streaming de ponta a ponta

O simulador publicou PIX em `pix.transactions`; o consumidor pontuou 20.000, publicou as decisões em `pix.decisions` e gravou `risk.scores` e `risk.decisions`.

- Vazão do consumidor (1 processo): **162 PIX/s** (20.000 em 123 s)
- Tempo de score por PIX: p50 4,7 ms, p95 7,7 ms, p99 12,6 ms

| Decisão | PIX | Fraudes (gabarito) | Parte que era fraude |
|---|---:|---:|---:|
| aprovar | 19.973 | 0 | 0,0% |
| confirmar | 9 | 1 | 11,1% |
| segurar | 2 | 1 | 50,0% |
| bloquear | 16 | 16 | 100,0% |

Das 18 fraudes do trecho, 18 não foram aprovadas direto (100,0%). O gabarito vem do tópico `sim.ground_truth` e só é lido aqui, para avaliar; o score nunca o vê.

Amostra pequena: 20 mil PIX são poucas horas do calendário simulado. A medida de qualidade do modelo continua sendo a da Fase 2 (junho inteiro, `docs/fase2_avaliacao.md`); este trecho só mostra que o caminho em tempo real decide como o modelo treinado.
