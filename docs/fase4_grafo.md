# Fase 4: anéis de contas laranja no grafo

Gerado por `make graph-eval` (360 dias de detecção em 69 s).

## Como a detecção funciona

Uma vez por dia, à meia-noite, só com os PIX dos 7 dias anteriores:

1. **Contas candidatas**: abertas há até 90 dias, que receberam de pagadores
   novos (que nunca tinham pago aquela conta) e repassaram pelo menos
   50% desse valor em até 4 horas.
2. **Grafo** (NetworkX): cada repasse rápido de uma candidata vira uma aresta, com peso igual
   ao valor. Contas que recebem de mais de 30 pagadores na janela
   (lojas, empresas) ficam de fora.
3. **Comunidades** com Louvain (seed fixa). Vira anel a comunidade com pelo menos
   2 candidatas que repassam para as mesmas contas (as agregadoras) e pelo
   menos 4 contas no total.
4. Anéis de dias diferentes que dividem contas são o mesmo anel.

## Resultado contra o gabarito

Os parâmetros foram escolhidos olhando só o 1º semestre. O 2º semestre é o teste.

| | 1º semestre (escolha dos parâmetros) | 2º semestre (teste) |
|---|---|---|
| Anéis encontrados | 9 de 9 (100%) | 12 de 12 (100%) |
| Contas de anel marcadas | 77 de 81 (95%) | 114 de 114 (100%) |
| PIX de vítimas para conta já marcada | 124 de 206 (60%) | 592 de 797 (74%) |
| Contas legítimas marcadas | 0 | 1 |
| Laranjas avulsos marcados | 0 | 0 |
| Atraso mediano até a 1ª marcação (h) | 52.0 | 13.9 |
| Atraso máximo (h) | 151.8 | 159.5 |

- Atraso: do primeiro PIX do anel até a primeira conta marcada. Como a detecção roda uma vez
  por dia, o atraso mínimo possível é o que falta para a meia-noite.
- "PIX de vítimas para conta já marcada" é o teto do que a feature `destino_em_anel` pode
  ajudar: são os PIX que chegaram a uma conta depois de ela ter sido marcada.

## Limitações

- O gabarito vem do mesmo simulador que gera os anéis. Num banco real os anéis mudam de forma
  e os parâmetros precisariam de revisão constante.
- A detecção é diária: o primeiro dia de um anel passa sem marcação. Quem pega esse começo é o
  modelo da Fase 2, que já reconhece a maior parte dessas fraudes pelo comportamento do PIX.
- Uma conta marcada não é bloqueada automaticamente: a marcação vira uma feature do modelo e
  um alerta para análise humana.
