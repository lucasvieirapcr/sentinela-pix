# Fase 6: desafiante em modo sombra

Gerado por `make shadow-report`. Campeão v4, desafiante v5.

## Quanto custa

3.750 PIX, cada um pontuado com e sem a sombra, em lotes alternados. A decisão sai antes de o desafiante rodar.

| | Decisão p50 | Decisão p95 | Decisão p99 | Tempo total por PIX |
|---|---:|---:|---:|---:|
| Sem sombra | 3,0 ms | 8,2 ms | 12,1 ms | 4,0 ms |
| Com sombra | 3,1 ms | 7,0 ms | 10,2 ms | 4,1 ms |

## O que ele faria no streaming

68.349 PIX consumidos do tópico, de 11/10/2026 a 15/10/2026 no calendário simulado, com 113 fraudes.

| | PIX | Eram fraude | Prejuízo envolvido |
|---|---:|---:|---:|
| Os dois alertam | 136 | 98 | R$ 28.121 |
| Só o campeão alerta | 12 | 3 | R$ 559 |
| Só o desafiante alerta | 58 | 12 | R$ 2.440 |
| Os dois aprovam | 68.143 | 0 | R$ 0 |

São poucos dias de streaming. A comparação que vale para decidir a troca é a do período inteiro, em [fase6_desafiante.md](fase6_desafiante.md).
