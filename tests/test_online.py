"""Paridade: as features em tempo real (Redis) precisam bater com as do treino.

O estado é aquecido com o histórico até um corte; depois os PIX seguintes passam um a um
pelo cálculo em tempo real e são comparados com `build_features` feita de uma vez só.
"""

from __future__ import annotations

import fakeredis
import numpy as np
import pandas as pd
import pytest

from features.historical import build_features
from features.online import OnlineFeatureStore, Tx
from features.spec import FEATURE_COLUMNS
from simulator.schema import split_labels
from simulator.world import World

CUT_DAY = 38
N_ONLINE = 1_500


@pytest.fixture(scope="module")
def parity(world: World, history: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    hist = history[history["day"] < 45]
    tx, _ = split_labels(hist)
    tx = tx.sort_values(["ocorrida_em", "id"], kind="stable").reset_index(drop=True)
    offline = build_features(
        tx,
        world.accounts_table(),
        world.customers_table(),
        world.devices_table(),
        world.pix_keys_table(),
    ).set_index("transaction_id")

    store = OnlineFeatureStore(fakeredis.FakeRedis())
    store.load_static(
        world.accounts_table(),
        world.customers_table(),
        world.devices_table(),
        world.pix_keys_table(),
    )
    cut = pd.Timestamp("2026-01-01", tz="America/Sao_Paulo") + pd.Timedelta(days=CUT_DAY)
    store.warm(tx[tx["ocorrida_em"] < cut])
    rows = []
    for event in tx[tx["ocorrida_em"] >= cut].head(N_ONLINE).itertuples(index=False):
        item = Tx.from_event(event)
        rows.append({"transaction_id": item.id, **store.compute(item)})
        store.update(item)
    online = pd.DataFrame(rows).set_index("transaction_id")
    return online, offline.loc[online.index]


def test_every_feature_matches_training(parity) -> None:
    online, offline = parity
    assert len(online) == N_ONLINE
    for col in FEATURE_COLUMNS:
        if col == "perfil":
            assert (online[col] == offline[col].astype(str)).all()
            continue
        a = online[col].to_numpy(dtype=float)
        b = offline[col].to_numpy(dtype=float)
        np.testing.assert_allclose(a, b, rtol=1e-7, atol=1e-7, equal_nan=True, err_msg=col)


def test_window_features_are_exercised(parity) -> None:
    """Sem PIX nas janelas o teste acima passaria sem provar nada."""
    online, _ = parity
    assert (online["n_pix_24h"] > 0).mean() > 0.3
    assert (online["remetentes_distintos_destino_24h"] > 1).any()
    assert online["destinatario_novo"].between(0, 1).all()
    assert online["destinatario_novo"].sum() > 0


def test_compute_does_not_change_state() -> None:
    store = OnlineFeatureStore(fakeredis.FakeRedis())
    tx = Tx("t1", 1_780_000_000_000, "A", "B", "chave-b", 10.0, "dev-1")
    first = store.compute(tx)
    second = store.compute(tx)
    assert first.keys() == second.keys()
    assert store.r.dbsize() == 0


def test_update_then_compute_counts_previous_pix() -> None:
    store = OnlineFeatureStore(fakeredis.FakeRedis())
    base = 1_780_000_000_000
    store.update(Tx("t1", base, "A", "B", "k", 10.0, "d"))
    feats = store.compute(Tx("t2", base + 60_000, "A", "B", "k", 5.0, "d"))
    assert feats["n_pix_5min"] == 1
    assert feats["valor_pix_5min"] == pytest.approx(10.0)
    assert feats["destinatario_novo"] == 0
    assert feats["dispositivo_primeira_vez"] == 0
    assert feats["n_recebidos_destino_24h"] == 2
    assert feats["remetentes_distintos_destino_24h"] == 1
    later = store.compute(Tx("t3", base + 25 * 3_600_000, "A", "B", "k", 5.0, "d"))
    assert later["n_pix_24h"] == 0
    assert later["n_pix_30d"] == 1
    assert later["remetentes_distintos_destino_24h"] == 1
