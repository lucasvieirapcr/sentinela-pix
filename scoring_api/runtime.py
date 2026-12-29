"""Monta as peças do score a partir do .env e do config.yaml (usado pela API e pelo consumidor)."""

from __future__ import annotations

import logging

import redis

from common.settings import get_settings
from features.online import OnlineFeatureStore
from scoring_api.bands import Bands
from scoring_api.metrics import MODEL_INFO
from scoring_api.model import load_model
from scoring_api.service import Scorer, load_config
from scoring_api.shadow import ShadowScorer

logger = logging.getLogger(__name__)


def build_scorer() -> Scorer:
    settings = get_settings()
    cfg = load_config()
    model = load_model(cfg["modelo"], settings.mlflow_tracking_uri)
    MODEL_INFO.labels(model.versao, model.origem).set(1)
    store = OnlineFeatureStore(redis.Redis.from_url(settings.redis_url))
    if not store.is_warm():
        raise RuntimeError(
            "O Redis não está aquecido (cadastro e histórico vazios): rode `make online-warm`."
        )
    bands = Bands.from_config(cfg["faixas"], model.limiar)
    return Scorer(store, model, bands, cfg.get("shap_top", 3))


def build_shadow(champion_version: str) -> ShadowScorer | None:
    """Desafiante para o modo sombra, ou None se não houver um modelo diferente do campeão."""
    cfg = load_config().get("sombra", {})
    if not cfg.get("ativo"):
        return None
    try:
        model = load_model(cfg, get_settings().mlflow_tracking_uri)
    except Exception as exc:  # sem desafiante, o score segue normalmente
        logger.warning("Sem desafiante para o modo sombra (%s).", exc)
        return None
    if model.versao == champion_version:
        logger.info("O desafiante é o próprio campeão (v%s): modo sombra desligado.", model.versao)
        return None
    logger.info("Modo sombra ligado com o desafiante v%s (%s).", model.versao, model.origem)
    return ShadowScorer(model)
