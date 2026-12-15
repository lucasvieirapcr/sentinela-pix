# Fase 2: avaliação do modelo de risco

Gerado por `make eval`. Todos os números são do período de **teste (junho de 2026)**, que não
foi usado nem para treinar nem para escolher o limiar.

## Dados e períodos

| Conjunto | Período | Transações | Fraudes |
|---|---|---:|---:|
| Treino | fev a abr | 1.564.753 | 1.341 |
| Validação | mai | 565.321 | 482 |
| Teste | jun | 528.615 | 496 |

Janeiro fica de fora: é o aquecimento do histórico (no começo, todo destinatário parece novo).

## Modelo × regras

Limiar do modelo: **0,0081**, escolhido na validação pelo menor custo com
R$ 15 por falso positivo. Melhor iteração do LightGBM: 264.

| | Alertas | Precisão | Recall (qtd) | Recall (R$) | Falsos positivos | Fraude que passou | Custo total |
|---|---:|---:|---:|---:|---:|---:|---:|
| Regras | 2.368 | 8,1% | 38,7% | 74,2% | 2.176 | R$ 100.998 | R$ 133.638 |
| LightGBM | 749 | 63,7% | 96,2% | 95,0% | 272 | R$ 19.673 | R$ 23.753 |

PR-AUC do modelo no teste: **0,904**. Taxa de falso positivo: 0,052% dos PIX legítimos (1,42 alertas a cada mil PIX).
Custo total do mês: R$ 23.753 com o modelo contra R$ 133.638 com as regras (**82% menor**).

![Precisão × recall](img/fase2_precisao_recall.png)

### Por tipo de fraude (recall em quantidade)

| Tipo | Transações | Regras | LightGBM |
|---|---:|---:|---:|
| `anel_laranja` | 47 | 72,3% | 95,7% |
| `anel_laranja_repasse` | 47 | 27,7% | 100,0% |
| `sequencia_rapida` | 255 | 3,1% | 95,3% |
| `troca_dispositivo` | 32 | 100,0% | 96,9% |
| `valor_alto_destino_novo` | 115 | 91,3% | 96,5% |

### PIX legítimos que se parecem com golpe

Parte do ruído do simulador é proposital: compras altas para destinatários novos e troca de
celular seguida de pagamento alto. A tabela mostra quanto de cada cenário legítimo vira alerta.

| Cenário legítimo | Transações | Regras | LightGBM |
|---|---:|---:|---:|
| `compra_alta` | 311 | 0,64% | 0,00% |
| `normal` | 522.173 | 0,40% | 0,05% |
| `recorrente` | 5.553 | 0,50% | 0,22% |
| `troca_aparelho_pagamento` | 82 | 51,22% | 0,00% |

### Qual regra disparou (teste)

| Regra | O que ela olha | Alertas |
|---|---|---:|
| `valor_alto_para_conta_nova` | destinatário novo, valor 5x acima da média e conta destino < 90 dias | 270 |
| `rajada_de_pix` | 3 ou mais PIX na última hora e destinatário novo | 462 |
| `aparelho_novo_valor_alto` | primeiro PIX com o dispositivo e valor 3x acima da média | 114 |
| `conta_recebendo_de_muitos` | conta destino < 90 dias com 4 ou mais pagadores distintos em 24 h | 1.522 |

## Curva de custo e escolha do limiar

![Curva de custo](img/fase2_curva_custo.png)

Limiar baixo segura muito PIX legítimo; limiar alto deixa fraude passar. O ponto ótimo depende
de quanto custa incomodar um cliente legítimo. Sensibilidade (limiar escolhido na validação,
medido no teste):

| Custo por falso positivo | Limiar | Alertas | Precisão | Recall (R$) | Falsos positivos |
|---:|---:|---:|---:|---:|---:|
| R$ 5 | 0,0002 | 1.413 | 34,6% | 96,6% | 924 |
| R$ 15 | 0,0081 | 749 | 63,7% | 95,0% | 272 |
| R$ 50 | 0,0081 | 749 | 63,7% | 95,0% | 272 |

## Precisão por faixa de score (base para as decisões da Fase 3)

| Faixa de score | Transações | Fraudes | Precisão |
|---|---:|---:|---:|
| 0,000 a 0,001 | 527.583 | 12 | 0,00% |
| 0,001 a 0,005 | 229 | 6 | 2,62% |
| 0,005 a 0,020 | 135 | 8 | 5,93% |
| 0,020 a 0,100 | 112 | 25 | 22,32% |
| 0,100 a 0,500 | 113 | 55 | 48,67% |
| 0,500 a 1,000 | 443 | 390 | 88,04% |

## Explicabilidade (SHAP)

Valores SHAP calculados pelo próprio LightGBM (`pred_contrib=True`, TreeSHAP exato), numa
amostra de 100.000 PIX legítimos do teste mais todas as fraudes.

![SHAP](img/fase2_shap.png)

**Exemplo:** PIX de R$ 2.242 do tipo `troca_dispositivo`, score 1,000.
As cinco features que mais empurraram o score:

| Feature | Valor no caso | Contribuição (log-odds) | Significado |
|---|---:|---:|---|
| `idade_conta_destino_dias` | 43,38 | +7,00 | dias desde a abertura da conta que recebe |
| `idade_chave_destino_dias` | 43,38 | +5,30 | dias desde a criação da chave PIX usada |
| `valor_sobre_media_cliente` | 6,21 | +2,18 | valor ÷ média geométrica dos PIX anteriores do cliente |
| `destinatario_novo` | 1,00 | +2,18 | 1 se é o primeiro PIX deste cliente para esta conta |
| `remetentes_distintos_destino_24h` | 2,00 | +1,39 | pagadores distintos da conta destino nas últimas 24 h |

É desta tabela que a Fase 5 vai partir para o texto do analista: todo número citado pela IA
precisa estar aqui.

## Limitações

- O simulador tem sinais fortes (a conta destino das fraudes é recente). Num banco real os
  números seriam mais baixos; o que vale aqui é o método e a comparação com as regras.
- O prejuízo conta só o PIX da vítima. O repasse entre laranjas é fraude, mas não soma prejuízo
  de novo.
- O custo do falso positivo é uma premissa. Por isso a tabela de sensibilidade.
- A feature de grafo (pertence a anel) entra na Fase 4.
