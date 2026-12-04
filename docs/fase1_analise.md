# Fase 1: os dados simulados se parecem com comportamento real?

> Gerado por `make analyze` a partir de `data/`. Dados 100% sintéticos.

**Resumo do histórico:** 3.209.320 transações de 10.100 contas,
de 01/01/2026 a 29/06/2026. Fraudes: 2.811 transações
(0,088%), somando R$ 2.634.344.

## 1. Cada perfil tem a sua rotina

![Horário por perfil](img/fase1_horarios.png)

Aposentados concentram os PIX de manhã, estudantes à noite (inclusive depois das 22h), e
assalariados têm os três picos clássicos: antes do trabalho, almoço e noite.

![Valores por perfil](img/fase1_valores.png)

| perfil | clientes ativos | PIX/cliente/dia | valor mediano (R$) | valor p95 (R$) | % entre 22h e 6h |
|---|---|---|---|---|---|
| assalariado | 3.976 | 1,33 | 96,92 | 627,09 | 4,0 |
| autonomo | 2.099 | 2,51 | 123,02 | 1.412,53 | 4,1 |
| aposentado | 1.475 | 0,50 | 95,82 | 528,41 | 1,7 |
| estudante | 1.577 | 1,73 | 36,16 | 248,62 | 22,5 |
| pequeno comerciante | 973 | 3,73 | 272,97 | 2.335,35 | 1,0 |

Os valores seguem uma distribuição log-normal: a maioria dos PIX é pequena e há uma cauda longa de
valores altos, como em dados reais de pagamento.

## 2. Sazonalidade

![Volume diário](img/fase1_volume_diario.png)

O volume sobe ~50% nos dias 5 e 20 (pagamento), cai aos domingos e tem picos em datas
comemorativas. Esses ciclos importam para a Fase 6: um alerta de volume precisa comparar com o
mesmo dia da semana, não com a média geral.

## 3. Fraudes injetadas

| tipo | transações | % do total | valor total (R$) | valor mediano (R$) |
|---|---|---|---|---|
| sequencia_rapida | 1.414 | 0,044 | 593.044 | 282,54 |
| valor_alto_destino_novo | 703 | 0,022 | 1.320.034 | 1.130,25 |
| troca_dispositivo | 282 | 0,009 | 336.997 | 896,58 |
| anel_laranja | 206 | 0,006 | 204.411 | 640,57 |
| anel_laranja_repasse | 206 | 0,006 | 179.857 | 552,60 |

![Fraudes por tipo](img/fase1_fraudes_por_tipo.png)

A taxa de fraude foi aumentada em relação à vida real para haver exemplos suficientes de treino;
isso é documentado e será tratado na Fase 2 (métricas de precisão por faixa e limiar por custo).

## 4. O problema não é trivial (de propósito)

![Valor relativo](img/fase1_valor_relativo.png)

| grupo | transações | % destinatário novo | valor ÷ mediana do cliente (mediana) | idade da conta destino (mediana, dias) | % entre 22h e 6h |
|---|---|---|---|---|---|
| normal | 2.646.955 | 17,3 | 1,0 | 1.845 | 6,2 |
| legítimo alto | 1.996 | 97,1 | 10,2 | 1.898 | 6,0 |
| fraude (vítima) | 2.160 | 60,3 | 4,6 | 31 | 16,5 |

*Estatísticas a partir do dia 30, para que "destinatário novo" não seja inflado pelo
começo do histórico.*

O sinal mais forte é a **idade da conta destino**: fraudes vão para contas de semanas, PIX normais
para contas de anos. Fraudes também vão mais para destinatários novos, acontecem mais de
madrugada e têm valor bem acima do padrão do cliente. Mas nenhum sinal separa sozinho:

- compras legítimas altas ficam *mais* fora do padrão em valor do que as fraudes e vão quase
  sempre para destinatários novos;
- na sequência rápida, só o primeiro PIX vai para um destinatário novo; os seguintes repetem o
  destino e parecem "conhecidos".

Uma regra única ("valor 5× acima da média") bloquearia muitos clientes legítimos e deixaria passar
golpes fracionados. Por isso a Fase 2 combina vários sinais num modelo e escolhe o limiar pelo
custo.

## 5. Um anel de contas laranja

![Anel de laranjas](img/fase1_anel.png)

No anel `ring_009`, vítimas sem relação entre si transferem para contas abertas há poucos dias
(1ª camada), que repassam de 80% a 95% do valor em minutos ou horas para poucas contas
agregadoras (2ª camada). O padrão "muitos remetentes distintos → conta nova → repasse rápido" é
o que a Fase 4 vai procurar no grafo de transferências. Comerciantes também recebem de muitos
remetentes, mas têm conta antiga e não repassam: são o contraexemplo natural.
