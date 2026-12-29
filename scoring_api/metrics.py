"""Métricas Prometheus da API e do consumidor."""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

# Faixas de latência em segundos, finas abaixo de 20 ms, onde o score deve ficar.
LATENCY_BUCKETS = (
    0.0005,
    0.001,
    0.002,
    0.003,
    0.005,
    0.0075,
    0.01,
    0.015,
    0.02,
    0.03,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
)

SCORE_LATENCY = Histogram(
    "sentinela_score_latencia_segundos",
    "Tempo para pontuar um PIX, por etapa (features, modelo, explicacao, estado, total)",
    ["etapa"],
    buckets=LATENCY_BUCKETS,
)
DECISIONS = Counter(
    "sentinela_decisoes_total", "PIX pontuados, por decisão e origem", ["decisao", "origem"]
)
SCORES = Histogram(
    "sentinela_score",
    "Distribuição do score do modelo",
    buckets=(0.001, 0.0081, 0.05, 0.2, 0.5, 0.8, 0.95, 1.0),
)
ERRORS = Counter("sentinela_erros_total", "Erros no caminho do score", ["origem", "tipo"])
CONSUMER_LAG = Gauge(
    "sentinela_consumidor_atraso_mensagens",
    "Mensagens ainda não processadas no tópico de entrada, por partição",
    ["particao"],
)
CONSUMER_BATCH = Histogram(
    "sentinela_consumidor_lote_segundos",
    "Tempo para processar um lote do consumidor (score, publicação e gravação no banco)",
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
)
SHADOW = Counter(
    "sentinela_sombra_total",
    "PIX pontuados também pelo desafiante, por concordância com o campeão",
    ["resultado"],
)
SHADOW_LATENCY = Histogram(
    "sentinela_sombra_latencia_segundos",
    "Tempo do desafiante por PIX (fora do caminho da decisão)",
    buckets=LATENCY_BUCKETS,
)
MODEL_INFO = Gauge("sentinela_modelo_info", "Modelo em uso", ["versao", "origem"])
