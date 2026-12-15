"""Núcleo do score: features em tempo real, modelo, explicação e decisão.

A API (HTTP) e o consumidor (Kafka) usam exatamente o mesmo `Scorer`, então o que é medido
no teste de carga é o mesmo caminho que roda no streaming.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from features.online import OnlineFeatureStore, Tx
from scoring_api.bands import Bands, Decisao
from scoring_api.metrics import DECISIONS, SCORE_LATENCY, SCORES
from scoring_api.model import LoadedModel

CONFIG_PATH = Path(__file__).with_name("config.yaml")


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    with open(path, encoding="utf-8") as file:
        return yaml.safe_load(file)


@dataclass
class ScoreResult:
    transaction_id: str
    score: float
    decisao: Decisao
    regra: str
    versao_modelo: str
    latencia_ms: float
    features: dict[str, Any]
    shap_top: list[dict]
    etapas_ms: dict[str, float] = field(default_factory=dict)
    decidido_em: datetime = field(default_factory=lambda: datetime.now(UTC))

    def features_json(self) -> dict[str, Any]:
        """NaN não existe em JSON: vira null."""
        return {
            k: (None if isinstance(v, float) and math.isnan(v) else v)
            for k, v in self.features.items()
        }

    def decision_message(self) -> dict[str, Any]:
        """Mensagem publicada em pix.decisions."""
        return {
            "transaction_id": self.transaction_id,
            "score": round(self.score, 6),
            "decisao": self.decisao,
            "regra": self.regra,
            "versao_modelo": self.versao_modelo,
            "latencia_ms": round(self.latencia_ms, 3),
            "shap_top": self.shap_top,
            "decidido_em": self.decidido_em.isoformat(),
        }


class Scorer:
    def __init__(
        self, store: OnlineFeatureStore, model: LoadedModel, bands: Bands, shap_top: int = 3
    ) -> None:
        self.store = store
        self.model = model
        self.bands = bands
        self.shap_top = shap_top

    def score(self, event, *, atualizar_estado: bool = True, origem: str = "api") -> ScoreResult:
        """Pontua um PIX. Com `atualizar_estado`, o PIX passa a contar nas janelas seguintes."""
        tx = Tx.from_event(event)
        t0 = time.perf_counter()
        if atualizar_estado:
            feats, is_new = self.store.compute_and_claim(tx)
        else:
            feats, is_new = self.store.compute(tx), False
        t1 = time.perf_counter()
        row = self.model.to_row(feats)
        score = self.model.predict(row)
        t2 = time.perf_counter()
        decisao, regra = self.bands.decide(score)
        # A explicação (SHAP) custa mais que o próprio score e só é lida quando alguém precisa
        # olhar o caso. PIX aprovado (a enorme maioria) segue sem ela.
        shap_top = (
            self.model.top_contributions(row, feats, self.shap_top) if decisao != "aprovar" else []
        )
        t3 = time.perf_counter()
        if is_new:
            self.store.update(tx)
        t4 = time.perf_counter()

        etapas = {
            "features": t1 - t0,
            "modelo": t2 - t1,
            "explicacao": t3 - t2,
            "estado": t4 - t3,
            "total": t4 - t0,
        }
        for etapa, seconds in etapas.items():
            SCORE_LATENCY.labels(etapa).observe(seconds)
        DECISIONS.labels(decisao, origem).inc()
        SCORES.observe(score)
        return ScoreResult(
            transaction_id=tx.id,
            score=score,
            decisao=decisao,
            regra=regra,
            versao_modelo=self.model.versao,
            latencia_ms=etapas["total"] * 1000,
            features=feats,
            shap_top=shap_top,
            etapas_ms={k: v * 1000 for k, v in etapas.items()},
        )
