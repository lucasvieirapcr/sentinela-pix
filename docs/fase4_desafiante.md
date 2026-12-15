# Fase 4: campeão x desafiante

Gerado por `make challenger`. Mesmo conjunto de teste da Fase 2 (528,615 PIX, 496 fraudes, 94 de anel). Cada modelo usa o próprio limiar, escolhido na validação.

O desafiante tem uma feature a mais: `destino_em_anel`, que vem da detecção diária de anéis no grafo.

| | Campeão | Desafiante |
|---|---|---|
| Versão no MLflow | 2 | 4 |
| Features | 24 | 25 |
| PR-AUC | 0.904 | 0.918 |
| Alertas | 749 | 842 |
| Fraudes pegas | 477 | 481 |
| Falsos positivos | 272 | 361 |
| Fraudes de anel pegas | 92 | 94 |
| Recall (valor) | 95.0% | 98.1% |
| Prejuízo evitado (R$) | 371,520 | 383,895 |
