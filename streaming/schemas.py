"""Contratos das mensagens nos tópicos.

`extra="forbid"` garante que nenhum campo a mais (como um rótulo de fraude) entre por engano
no evento de transação: a validação falha antes de publicar.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field


class PixTransactionEvent(BaseModel):
    """Transação PIX como o banco a enxerga no momento em que ela acontece."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    ocorrida_em: AwareDatetime
    conta_origem: str
    conta_destino: str
    chave_destino: str
    valor: float = Field(gt=0)
    device_id: str
    canal: Literal["app", "internet_banking"]


class GroundTruthEvent(BaseModel):
    """Rótulo verdadeiro da transação. Publicado em tópico separado, só para avaliação."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    transaction_id: str
    is_fraud: bool
    fraud_type: str | None
    ring_id: str | None
    scenario: str


def to_datetime(value: object) -> datetime:
    """Converte pandas.Timestamp (ou datetime) para datetime do Python."""
    to_pydatetime = getattr(value, "to_pydatetime", None)
    return to_pydatetime() if to_pydatetime else value  # type: ignore[return-value]
