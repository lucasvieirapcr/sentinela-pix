"""Regras de decisão por faixa de risco."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Decisao = Literal["aprovar", "confirmar", "segurar", "bloquear"]
ORDEM: tuple[Decisao, ...] = ("aprovar", "confirmar", "segurar", "bloquear")


@dataclass(frozen=True)
class Bands:
    """Cortes de score: a partir de `confirmar`, pede confirmação; e assim por diante."""

    confirmar: float
    segurar: float
    bloquear: float

    def __post_init__(self) -> None:
        if not 0.0 < self.confirmar < self.segurar < self.bloquear <= 1.0:
            raise ValueError(
                "As faixas precisam ser crescentes: 0 < confirmar < segurar < bloquear <= 1"
            )

    @classmethod
    def from_config(cls, cfg: dict, limiar_modelo: float) -> Bands:
        raw = dict(cfg)
        if raw.get("confirmar") == "limiar":
            raw["confirmar"] = limiar_modelo
        return cls(float(raw["confirmar"]), float(raw["segurar"]), float(raw["bloquear"]))

    def decide(self, score: float) -> tuple[Decisao, str]:
        """Decisão e a regra que a justificou (texto curto, gravado em risk.decisions)."""
        if score >= self.bloquear:
            return "bloquear", f"score >= {self.bloquear:g}"
        if score >= self.segurar:
            return "segurar", f"score >= {self.segurar:g}"
        if score >= self.confirmar:
            return "confirmar", f"score >= {self.confirmar:.4g} (limiar de custo)"
        return "aprovar", f"score < {self.confirmar:.4g}"
