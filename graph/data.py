"""Dados para o grafo: o histórico (jan a jun) e o segundo semestre do mesmo mundo simulado.

Só 9 dos 20 anéis operam no histórico; os outros caem no período de streaming (jul a dez).
Para avaliar a detecção nos 20, o segundo semestre é gerado em lote com o mesmo simulador
(determinístico: são os mesmos PIX que `make stream` publicaria) e guardado em cache.
"""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd

from simulator.config import DEFAULT_CONFIG_PATH, load_config
from simulator.generator import iter_transactions
from simulator.schema import split_labels
from simulator.world import build_world

CACHE = Path("data/graph/segundo_semestre.parquet")


def second_half(data: Path = Path("data")) -> pd.DataFrame:
    """Transações de jul a dez com o gabarito junto (colunas is_fraud, fraud_type, ring_id)."""
    cache = data / CACHE.relative_to("data")
    if cache.exists():
        return pd.read_parquet(cache)
    started = time.perf_counter()
    config = load_config(DEFAULT_CONFIG_PATH)
    world = build_world(config)
    blocks = list(iter_transactions(world, config.history_days, config.horizon_days))
    tx, truth = split_labels(pd.concat(blocks, ignore_index=True))
    df = tx.merge(truth, left_on="id", right_on="transaction_id").drop(columns="transaction_id")
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache, index=False)
    print(f"Segundo semestre gerado: {len(df):,} PIX em {time.perf_counter() - started:.0f} s")
    return df


def full_year(data: Path = Path("data")) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(transações do ano inteiro, gabarito do ano inteiro). O gabarito é só para avaliar."""
    hist = pd.read_parquet(data / "bank" / "transactions.parquet")
    truth = pd.read_parquet(data / "sim" / "ground_truth.parquet")
    rest = second_half(data)
    label_cols = ["is_fraud", "fraud_type", "ring_id", "scenario"]
    tx = pd.concat([hist, rest.drop(columns=label_cols)], ignore_index=True)
    truth_all = pd.concat(
        [truth, rest[["id", *label_cols]].rename(columns={"id": "transaction_id"})],
        ignore_index=True,
    )
    return tx, truth_all


if __name__ == "__main__":
    second_half()
