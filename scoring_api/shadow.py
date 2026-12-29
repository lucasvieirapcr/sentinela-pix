"""Desafiante em modo sombra: pontua os mesmos PIX do campeão, sem afetar nenhuma decisão.

Roda depois que as decisões do lote já foram publicadas, com as features que o campeão já
calculou. Assim o cliente não espera por ele, e um erro aqui só perde a comparação.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from scoring_api.metrics import ERRORS, SHADOW, SHADOW_LATENCY
from scoring_api.model import LoadedModel
from scoring_api.service import ScoreResult

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ShadowResult:
    transaction_id: str
    score: float
    alertaria: bool
    versao_modelo: str
    latencia_ms: float


class ShadowScorer:
    def __init__(self, model: LoadedModel) -> None:
        self.model = model

    def score_batch(self, results: Sequence[ScoreResult]) -> list[ShadowResult]:
        """Pontua o lote de uma vez. Em caso de erro, registra e devolve vazio."""
        if not results:
            return []
        try:
            started = time.perf_counter()
            rows = np.vstack([self.model.to_row(r.features) for r in results])
            scores = self.model.booster.predict(rows, num_threads=1)
            per_pix = (time.perf_counter() - started) / len(results)
        except Exception as exc:
            ERRORS.labels("sombra", type(exc).__name__).inc()
            logger.exception("O desafiante falhou; as decisões do campeão não mudam.")
            return []
        out = []
        for r, score in zip(results, scores, strict=True):
            alert = bool(score >= self.model.limiar)
            SHADOW.labels(_agreement(r.decisao != "aprovar", alert)).inc()
            SHADOW_LATENCY.observe(per_pix)
            out.append(
                ShadowResult(
                    r.transaction_id, float(score), alert, self.model.versao, per_pix * 1000
                )
            )
        return out


def _agreement(champion_alert: bool, challenger_alert: bool) -> str:
    if champion_alert == challenger_alert:
        return "ambos_alertam" if champion_alert else "ambos_aprovam"
    return "so_campeao" if champion_alert else "so_desafiante"
