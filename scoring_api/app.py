"""API de score (FastAPI).

POST /score            pontua um PIX e devolve score, decisão e as features que mais pesaram
POST /score?atualizar_estado=false   só consulta: não registra o PIX nas janelas (teste de carga)
GET  /health           modelo carregado e Redis respondendo
GET  /metrics          métricas Prometheus

Uso: uvicorn scoring_api.app:app --port 8000
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from prometheus_client import make_asgi_app

from scoring_api.metrics import ERRORS
from scoring_api.runtime import build_scorer
from streaming.schemas import PixTransactionEvent

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.scorer = build_scorer()
    yield


app = FastAPI(title="Sentinela PIX: score de risco", version="0.3.0", lifespan=lifespan)
app.mount("/metrics", make_asgi_app())


@app.get("/health")
def health(request: Request) -> dict[str, Any]:
    scorer = request.app.state.scorer
    try:
        scorer.store.r.ping()
    except Exception as exc:
        raise HTTPException(503, f"Redis indisponível: {exc}") from exc
    return {
        "status": "ok",
        "modelo": scorer.model.versao,
        "origem_modelo": scorer.model.origem,
        "faixas": vars(scorer.bands),
    }


# Função síncrona de propósito: o FastAPI a roda num pool de threads, e o cliente Redis e o
# LightGBM são bloqueantes. Uma função async aqui travaria o loop de eventos a cada PIX.
@app.post("/score")
def score(
    event: PixTransactionEvent, request: Request, atualizar_estado: bool = True
) -> dict[str, Any]:
    try:
        result = request.app.state.scorer.score(
            event, atualizar_estado=atualizar_estado, origem="api"
        )
    except Exception as exc:
        ERRORS.labels("api", type(exc).__name__).inc()
        logger.exception("Falha ao pontuar %s", event.id)
        raise HTTPException(500, "falha ao pontuar") from exc
    return {
        **result.decision_message(),
        "etapas_ms": {k: round(v, 3) for k, v in result.etapas_ms.items()},
        "features": result.features_json(),
    }
