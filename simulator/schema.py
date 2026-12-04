"""Colunas das transações geradas e separação entre dado operacional e gabarito."""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

# O que o banco enxerga em tempo real: é isso que vai para bank.transactions e para o tópico.
TRANSACTION_COLUMNS = [
    "id",
    "ocorrida_em",
    "conta_origem",
    "conta_destino",
    "chave_destino",
    "valor",
    "device_id",
    "canal",
]

# Gabarito: só existe no simulador e em sim.ground_truth. Nunca chega ao modelo em tempo real.
LABEL_COLUMNS = ["is_fraud", "fraud_type", "ring_id", "scenario"]

# Formato intermediário de um dia, antes de virar ids e timestamps.
RAW_COLUMNS = [
    "seconds",
    "origin",
    "dest",
    "amount",
    "device",
    "canal",
    "scenario",
    "is_fraud",
    "fraud_type",
    "ring_id",
]


def build_rows(
    seconds: ArrayLike,
    origin: ArrayLike,
    dest: ArrayLike,
    amount: ArrayLike,
    device: ArrayLike | str,
    canal: ArrayLike | str,
    scenario: str,
    *,
    fraud_type: str | None = None,
    ring_id: str | None = None,
) -> pd.DataFrame:
    """Monta linhas no formato intermediário.

    `seconds` é o instante em segundos desde a meia-noite do dia gerado; pode passar de 86.400
    quando um repasse cai no dia seguinte.
    """
    origin_arr = np.asarray(origin, dtype=np.int64)
    n = origin_arr.size
    return pd.DataFrame(
        {
            "seconds": np.asarray(seconds, dtype=np.float64),
            "origin": origin_arr,
            "dest": np.asarray(dest, dtype=np.int64),
            "amount": np.round(np.maximum(np.asarray(amount, dtype=np.float64), 1.0), 2),
            "device": np.broadcast_to(np.asarray(device, dtype=object), n),
            "canal": np.broadcast_to(np.asarray(canal, dtype=object), n),
            "scenario": scenario,
            "is_fraud": fraud_type is not None,
            "fraud_type": fraud_type,
            "ring_id": ring_id,
        },
        columns=RAW_COLUMNS,
    )


def split_labels(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separa as transações (visíveis ao banco) do gabarito (só para avaliação)."""
    transactions = df[TRANSACTION_COLUMNS].copy()
    ground_truth = df[["id", *LABEL_COLUMNS]].rename(columns={"id": "transaction_id"})
    return transactions, ground_truth
