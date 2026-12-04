"""Geração das transações de um dia e iteração em ordem cronológica.

Cada dia usa um gerador aleatório próprio, derivado de (seed, dia). Assim qualquer dia pode ser
gerado isoladamente com o mesmo resultado: o streaming continua exatamente de onde o histórico
parou, sem precisar regerar meses de dados.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd

from simulator.behavior import (
    legit_event_transactions,
    normal_transactions,
    recurring_transactions,
)
from simulator.fraud import fraud_transactions
from simulator.schema import LABEL_COLUMNS, TRANSACTION_COLUMNS
from simulator.world import World


def generate_day(world: World, day: int) -> pd.DataFrame:
    """Todas as transações iniciadas no dia `day`, com rótulos, ordenadas por horário.

    Repasses de anel podem cair na madrugada seguinte: o horário respeita isso, e o id mantém
    a data do dia em que foram gerados.
    """
    rng = np.random.default_rng([world.config.seed, day])
    devices = world.devices_on(day)
    parts = [
        normal_transactions(world, day, devices, rng),
        recurring_transactions(world, day, devices, rng),
        legit_event_transactions(world, day, devices, rng),
        fraud_transactions(world, day, devices, rng),
    ]
    raw = pd.concat([p for p in parts if not p.empty], ignore_index=True)
    raw = raw.sort_values("seconds", kind="stable").reset_index(drop=True)

    timestamps = world.day_start(day) + pd.to_timedelta(raw["seconds"].round(3), unit="s")
    date_tag = world.config.day_to_date(day).strftime("%Y%m%d")
    df = pd.DataFrame(
        {
            "id": [f"tx_{date_tag}_{k:06d}" for k in range(len(raw))],
            "ocorrida_em": timestamps,
            "conta_origem": world.account_ids[raw["origin"].to_numpy()],
            "conta_destino": world.account_ids[raw["dest"].to_numpy()],
            "chave_destino": world.pix_key[raw["dest"].to_numpy()],
            "valor": raw["amount"],
            "device_id": raw["device"],
            "canal": raw["canal"],
            "is_fraud": raw["is_fraud"].astype(bool),
            "fraud_type": raw["fraud_type"],
            "ring_id": raw["ring_id"],
            "scenario": raw["scenario"],
        }
    )
    return df[TRANSACTION_COLUMNS + LABEL_COLUMNS]


def iter_transactions(world: World, start_day: int, end_day: int) -> Iterator[pd.DataFrame]:
    """Gera os dias [start_day, end_day) e entrega blocos em ordem cronológica estrita.

    Transações que caem depois da meia-noite (repasses) ficam guardadas até o bloco do dia
    em que de fato acontecem. Usado tanto no lote quanto no streaming.
    """
    pending = pd.DataFrame()
    for day in range(start_day, end_day):
        frames = [f for f in (pending, generate_day(world, day)) if not f.empty]
        current = pd.concat(frames, ignore_index=True)
        current = current.sort_values(["ocorrida_em", "id"], kind="stable")
        cutoff = world.day_start(day + 1)
        ready = current["ocorrida_em"] < cutoff
        yield current[ready].reset_index(drop=True)
        pending = current[~ready]
    if not pending.empty:
        yield pending.reset_index(drop=True)
