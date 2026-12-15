"""Testes das features históricas: janelas, remetentes distintos e ausência de vazamento."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from features.historical import build_features, distinct_senders, window_stats
from features.spec import FEATURE_COLUMNS
from simulator.schema import split_labels
from simulator.world import World

MIN = 60_000


def _random_events(n: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    group = rng.integers(0, 6, n)
    other = rng.integers(0, 5, n)
    t = np.sort(rng.integers(0, 3 * 24 * 60, n)) * MIN  # 3 dias, resolução de minutos
    value = rng.uniform(1, 100, n).round(2)
    return group, other, t, value


def test_window_stats_matches_brute_force() -> None:
    group, _, t, value = _random_events(400, seed=1)
    order = np.lexsort((t, group))
    g, tt, v = group[order], t[order], value[order]
    count, total = window_stats(g, tt, v, 60 * MIN)
    for i in range(len(g)):
        prev = (g == g[i]) & (tt > tt[i] - 60 * MIN) & (np.arange(len(g)) < i)
        assert count[i] == prev.sum()
        assert total[i] == pytest.approx(v[prev].sum())


def test_distinct_senders_matches_brute_force() -> None:
    dest, origin, t, _ = _random_events(500, seed=2)
    width = 24 * 60 * MIN
    got = distinct_senders(dest, origin, t, width)
    for i in range(len(dest)):
        in_window = (dest == dest[i]) & (t > t[i] - width) & (t <= t[i])
        assert got[i] == len(set(origin[in_window])), i


def _features_from(world: World, history: pd.DataFrame) -> pd.DataFrame:
    tx, _ = split_labels(history)
    return build_features(
        tx,
        world.accounts_table(),
        world.customers_table(),
        world.devices_table(),
        world.pix_keys_table(),
    )


@pytest.fixture(scope="module")
def features(world: World, history: pd.DataFrame) -> pd.DataFrame:
    return _features_from(world, history)


def test_one_row_per_transaction_with_all_features(features: pd.DataFrame, history) -> None:
    assert len(features) == len(history)
    assert features["transaction_id"].is_unique
    assert list(features.columns) == ["transaction_id", "ocorrida_em", *FEATURE_COLUMNS]


def test_no_leakage_from_the_future(world: World, history: pd.DataFrame, features) -> None:
    """Cortar o histórico num dia não pode mudar nenhuma feature dos PIX anteriores ao corte."""
    cut = history[history["day"] < 20]
    partial = _features_from(world, cut).set_index("transaction_id")
    full = features.set_index("transaction_id").loc[partial.index]
    pd.testing.assert_frame_equal(partial, full, check_like=True)


def test_labels_are_not_features() -> None:
    assert not {"is_fraud", "fraud_type", "ring_id", "scenario"} & set(FEATURE_COLUMNS)


def test_first_payment_to_a_recipient_is_new(features: pd.DataFrame, history) -> None:
    df = history.merge(
        features.drop(columns="ocorrida_em"), left_on="id", right_on="transaction_id"
    )
    first = df.groupby(["conta_origem", "conta_destino"])["ocorrida_em"].transform("min")
    expected = (df["ocorrida_em"] == first).astype(int)
    # Empates no mesmo instante são raros; o primeiro na ordem é o "novo".
    assert (df["destinatario_novo"] == expected).mean() > 0.999


def test_windows_never_count_the_current_payment(features: pd.DataFrame) -> None:
    assert (features["n_pix_5min"] <= features["n_pix_1h"]).all()
    assert (features["n_pix_1h"] <= features["n_pix_24h"]).all()
    assert (features["n_pix_24h"] <= features["n_pix_30d"]).all()
    assert (features["remetentes_distintos_destino_24h"] >= 1).all()
    assert (
        features["remetentes_distintos_destino_24h"] <= features["n_recebidos_destino_24h"]
    ).all()
