# Fase 6: desafiante retreinado depois da deriva

Gerado por `make retrain`. O desafiante aprende com abril a agosto, escolhe o limiar em setembro e é medido em um período que nenhum dos dois modelos viu.

Teste: 11/10/2026 a 01/01/2027, 1.516.072 PIX, 3.295 fraudes.

| | Campeão (v4) | Desafiante (v5) |
|---|---:|---:|
| Limiar | 0,0037 | 0,0001 |
| PR-AUC | 0,871 | 0,927 |
| Alertas | 3.875 | 5.132 |
| Precisão | 75,0% | 62,3% |
| Recall (qtd) | 88,2% | 97,1% |
| Recall (R$) | 92,1% | 92,7% |
| Falsos positivos | 969 | 1.934 |
| Prejuízo que passou | R$ 86.228 | R$ 80.469 |
| Custo total | R$ 100.763 | R$ 109.479 |

Custo total = prejuízo que passou + falsos positivos × R$ 15. A troca do campeão continua sendo uma decisão de uma pessoa (`make promote`).

## Onde o desafiante mais perde

Um único cliente concentra R$ 46.546 do prejuízo que o desafiante deixou passar: 4 PIX entre 19/12/2026 00:40 e 19/12/2026 04:07. O campeão deu score de pelo menos 0,99 a todos; o desafiante, praticamente zero.

| Custo total | Campeão | Desafiante |
|---|---:|---:|
| Com esse cliente | R$ 100.763 | R$ 109.479 |
| Sem esse cliente | R$ 100.763 | R$ 62.933 |
