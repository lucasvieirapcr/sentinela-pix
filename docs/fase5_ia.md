# Fase 5: avaliação da IA do analista

Gerado por `make ai-eval` com o provedor **offline** (modelo offline).

## Classificação de relatos

120 relatos sintéticos (20 por tipo), com o tipo certo conhecido.

| Tipo | palavras_chave |
|---|---|
| Conta ou aparelho invadido | 100% |
| Falsa central do banco | 75% |
| Compra ou venda falsa | 50% |
| Falso investimento | 75% |
| Falso parente ou conhecido | 75% |
| Não é golpe | 75% |
| **Total** | **75%** |

## Explicações com checagem de números

Provedor offline: todas as explicações são o texto padrão, sem LLM.

## Custo e desempenho do LLM

| Etapa | Chamadas | Tokens entrada (média) | Tokens saída (média) | Custo (US$) | Latência p50 (ms) | Erros de formato | Falhas |
|---|---|---|---|---|---|---|---|
| explicacao | 40 | 0 | 0 | 0.0000 | 0 | 0 | 0 |

## Concordância analista × modelo

241 casos decididos. Parcela confirmada como fraude, por decisão do modelo:

| Decisão do modelo | Confirmados como fraude |
|---|---|
| bloquear | 89% |
| segurar | 55% |
| confirmar | 14% |

Em `make cases-demo` quem decide é um analista simulado que acerta 95% das vezes, então a tabela mede sobretudo a precisão de cada faixa do modelo.
