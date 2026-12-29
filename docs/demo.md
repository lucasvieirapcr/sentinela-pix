# Roteiro de demonstração (10 minutos)

## Antes de começar

Uma vez só, com o histórico já gerado e o modelo treinado (`make simulate model`):

```bash
make up
make graph-eval drift-features   # 2º semestre e features depois da mudança de tática
make retrain drift               # desafiante v5 e sinais de deriva
make warm-until                  # Redis com o histórico até 11/10 (cerca de 4 minutos)
```

Em três terminais:

```bash
make score-stream
make api
make stream DIA=283 RATE=50      # o dia 283 é 11/10
```

## Roteiro

| Minuto | O que mostrar | O que dizer |
|---|---|---|
| 0 a 1 | README, tabela de resultados | O PIX cai na hora. Os dois erros custam, e o limiar sai do custo, não de 0,5 |
| 1 a 3 | Grafana, painel 1 (tempo real) | Cada PIX passa por features no Redis, modelo e regra. A meta é p99 abaixo de 100 ms; feche o que puder antes, porque o notebook cheio estoura |
| 3 a 4 | `make analyst-ui`, um caso da fila | O texto é do LLM, os números são do sistema e são conferidos um a um |
| 4 a 5 | Figura do anel em `docs/fase4_grafo.md` | Um PIX sozinho parece normal; a rede de contas é que denuncia |
| 5 a 7 | Painel 4 (modelo), linha de cima | Em 01/08 o golpe muda. O PSI geral não se mexe, o recall despenca |
| 7 a 9 | Painel 4, campeão × desafiante | O modelo novo pega mais e mesmo assim não foi promovido. Mostrar o pico de dezembro |
| 9 a 10 | Derrubar o `make score-stream` | Em cerca de um minuto o alerta "Consumidor parado" dispara |

## Perguntas prováveis

**Por que não promover o desafiante, se ele pega 97%?**
Porque o critério é custo. Ele deixou passar um golpe de R$ 46,5 mil que o campeão pegava. O modo
sombra existe para descobrir isso antes de o cliente pagar.

**O PSI não serve para nada, então?**
Serve para quebra de dados: uma feature zerada ou uma mudança de cadastro apareceria na hora. Para
mudança de tática de fraude, que é 0,1% do volume, ele não enxerga.

**17 dias não é muito?**
Dez são a espera pelos rótulos. Para cair, só com rótulo mais rápido, por exemplo revisando uma
amostra de PIX aprovados todo dia.

**Funcionaria num banco real?**
O método, sim. Os números não valem: os dados são sintéticos e os sinais de fraude são mais claros
do que na vida real.
