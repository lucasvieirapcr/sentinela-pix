"""Monta as peças do score a partir do .env e do config.yaml (usado pela API e pelo consumidor)."""

from __future__ import annotations

import redis

from common.settings import get_settings
from features.online import OnlineFeatureStore
from scoring_api.bands import Bands
from scoring_api.metrics import MODEL_INFO
from scoring_api.model import load_model
from scoring_api.service import Scorer, load_config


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
