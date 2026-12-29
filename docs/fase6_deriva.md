# Fase 6: deriva do modelo

Gerado por `make drift`. Campeão: versão 4, limiar 0,0037. Em 01/08/2026 o simulador muda a tática das fraudes: valores menores, espalhados em mais transações e destinos. O monitor percorre o semestre dia a dia sem saber disso.

## Quanto o desempenho cai

| Mês | Fraudes | PR-AUC | Recall (qtd) | Recall (R$) | Alertas | Prejuízo que passou |
|---|---:|---:|---:|---:|---:|---:|
| 07/2026 | 548 | 0,939 | 98,0% | 99,6% | 912 | R$ 1.694 |
| 08/2026 | 1.052 | 0,889 | 89,0% | 93,1% | 1.255 | R$ 25.538 |
| 09/2026 | 785 | 0,866 | 89,2% | 94,2% | 1.060 | R$ 15.939 |
| 10/2026 | 1.640 | 0,879 | 88,8% | 91,3% | 1.857 | R$ 38.892 |
| 11/2026 | 1.199 | 0,872 | 88,2% | 93,2% | 1.434 | R$ 28.769 |
| 12/2026 | 806 | 0,850 | 87,6% | 91,9% | 1.036 | R$ 27.671 |

## Quem avisa, e quando

| Sinal | Alarmes falsos em julho | Dias até detectar | Dias em alarme depois |
|---|---:|---:|---:|
| PSI em todos os PIX | 0 de 25 dias | não detectou | 0 de 153 |
| PSI só nos PIX alertados | 12 de 25 dias | já estava em alarme | 153 de 153 |
| Volume de alertas (3 desvios) | 0 de 31 dias | 20 | 4 de 153 |
| Recall com rótulos atrasados | 0 de 8 dias | 17 | 136 de 153 |

![Sinais de deriva](img/fase6_deriva.png)

## Maior PSI de cada feature depois da mudança

| Feature | Todos os PIX | Só os alertados |
|---|---:|---:|
| `n_pix_30d` | 0,002 | 0,448 |
| `remetentes_distintos_destino_24h` | 0,006 | 0,637 |
| `valor_sobre_renda` | 0,000 | 0,412 |
| `idade_conta_destino_dias` | 0,049 | 0,357 |
| `valor_sobre_media_cliente` | 0,000 | 0,701 |
| `idade_chave_destino_dias` | 0,049 | 1,020 |
| `n_recebidos_destino_24h` | 0,006 | 0,211 |
| `valor` | 0,000 | 0,499 |
| `valor_pix_1h` | 0,002 | 0,474 |
| `valor_pix_5min` | 0,000 | 0,300 |

## Como cada sinal é calculado

- **Referência:** junho, o mês de teste. Recall de referência: 97,0%.
- **PSI:** janela de 7 dias contra a referência, nas 10 features de maior ganho. Alerta acima de 0,2.
- **Volume:** alertas do dia contra os 28 dias anteriores.
- **Recall:** janela de 14 dias, com rótulos que chegam 10 dias depois. Alerta abaixo da referência menos 3 erros-padrão.

Julho serve de controle: a tática ainda não mudou, então qualquer disparo é alarme falso.
Nos alertados, o PSI disparou no fim de julho pela idade das contas e chaves de destino: um anel novo começou a operar e mudou a mistura das fraudes, com o modelo indo bem. O sinal serve para investigar, não para acionar ninguém de madrugada.
