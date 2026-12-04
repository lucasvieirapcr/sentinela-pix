"""Testes da injeção de fraudes: quantidades, padrões de cada tipo e mudança de tática."""

from __future__ import annotations

import numpy as np
import pandas as pd

from simulator.fraud import (
    ANEL_LARANJA,
    ANEL_REPASSE,
    SEQUENCIA_RAPIDA,
    TROCA_DISPOSITIVO,
    VALOR_ALTO,
    tactic_changed,
)
from simulator.world import World


def _change_day(world: World) -> int:
    return world.config.date_to_day(world.config.fraud.tactic_change.date)


def test_fraud_labels_are_consistent(history: pd.DataFrame) -> None:
    fraud = history[history["is_fraud"]]
    assert fraud["fraud_type"].notna().all()
    assert (fraud["scenario"] == fraud["fraud_type"]).all()
    assert history.loc[~history["is_fraud"], "fraud_type"].isna().all()
    ring_rows = fraud["fraud_type"].isin([ANEL_LARANJA, ANEL_REPASSE])
    assert fraud.loc[ring_rows, "ring_id"].notna().all()
    assert fraud.loc[~ring_rows, "ring_id"].isna().all()


def test_fraud_is_rare_but_present(history: pd.DataFrame) -> None:
    rate = history["is_fraud"].mean()
    assert 0.0005 < rate < 0.02
    assert set(history.loc[history["is_fraud"], "fraud_type"]) == {
        VALOR_ALTO,
        SEQUENCIA_RAPIDA,
        TROCA_DISPOSITIVO,
        ANEL_LARANJA,
        ANEL_REPASSE,
    }


def test_one_transaction_per_high_value_event_before_tactic_change(
    world: World, history: pd.DataFrame
) -> None:
    change = _change_day(world)
    events = world.fraud_events
    planned = ((events["fraud_type"] == VALOR_ALTO) & (events["day"] < change)).sum()
    generated = (
        (history["fraud_type"] == VALOR_ALTO) & (history["id"].str[3:11] < "20260131")
    ).sum()
    assert planned == generated


def test_high_value_fraud_is_far_above_victim_typical_amount(
    world: World, history: pd.DataFrame
) -> None:
    change = _change_day(world)
    index = {account: i for i, account in enumerate(world.account_ids)}
    fraud = history[(history["fraud_type"] == VALOR_ALTO) & (history["day"] < change)]
    victims = fraud["conta_origem"].map(index).to_numpy()
    ratio = fraud["valor"].to_numpy() / world.typical_amount[victims]
    assert np.median(ratio) > 5


def test_fraud_destinations_are_recent_mule_accounts(world: World, history: pd.DataFrame) -> None:
    index = {account: i for i, account in enumerate(world.account_ids)}
    victim_side = history[history["fraud_type"].isin([VALOR_ALTO, SEQUENCIA_RAPIDA, ANEL_LARANJA])]
    dest = victim_side["conta_destino"].map(index).to_numpy()
    assert world.is_mule[dest].all()
    account_age = victim_side["day"].to_numpy() - world.open_day[dest]
    assert np.median(account_age) < 60


def test_rapid_sequence_happens_within_minutes(world: World, history: pd.DataFrame) -> None:
    window = pd.Timedelta(minutes=world.config.fraud.sequencia_rapida.window_minutes)
    seq = history[history["fraud_type"] == SEQUENCIA_RAPIDA]
    for _, group in seq.groupby(["conta_origem", seq["ocorrida_em"].dt.date]):
        if len(group) >= world.config.fraud.sequencia_rapida.n_tx[0]:
            assert group["ocorrida_em"].max() - group["ocorrida_em"].min() <= window


def test_device_takeover_uses_a_new_device(world: World, history: pd.DataFrame) -> None:
    takeover = history[history["fraud_type"] == TROCA_DISPOSITIVO]
    planned_devices = set(world.fraud_events["device_id"].dropna())
    assert set(takeover["device_id"]) <= planned_devices
    normal_devices = set(history.loc[~history["is_fraud"], "device_id"])
    assert not set(takeover["device_id"]) & normal_devices


def test_ring_receives_from_unrelated_victims_and_forwards_quickly(
    world: World, history: pd.DataFrame
) -> None:
    cfg = world.config.fraud.anel_laranja
    index = {account: i for i, account in enumerate(world.account_ids)}
    for ring_id, ring in world.rings.items():
        received = history[
            (history["ring_id"] == ring_id) & (history["fraud_type"] == ANEL_LARANJA)
        ]
        forwarded = history[
            (history["ring_id"] == ring_id) & (history["fraud_type"] == ANEL_REPASSE)
        ]
        if received.empty:
            continue
        # Muitas vítimas distintas chegando na primeira camada (cada evento é uma vítima sorteada)
        assert received["conta_destino"].map(index).isin(ring.first_layer).all()
        n_events = (world.fraud_events["ring_id"] == ring_id).sum()
        assert received["conta_origem"].nunique() >= 0.8 * n_events
        # Repasse da primeira para a segunda camada, de 80% a 95% do valor, em poucas horas
        assert forwarded["conta_origem"].map(index).isin(ring.first_layer).all()
        assert forwarded["conta_destino"].map(index).isin(ring.second_layer).all()
        share = forwarded["valor"].sum() / received["valor"].sum()
        assert cfg.forward_share[0] - 0.02 <= share <= cfg.forward_share[1] + 0.02


def test_tactic_change_makes_frauds_smaller_and_more_numerous(
    world: World, history: pd.DataFrame
) -> None:
    change = _change_day(world)
    assert not tactic_changed(world.config, change - 1)
    assert tactic_changed(world.config, change)

    events = world.fraud_events
    fraud = history[history["fraud_type"] == VALOR_ALTO]
    day_tag = fraud["id"].str[3:11]
    change_tag = world.config.day_to_date(change).strftime("%Y%m%d")
    before, after = fraud[day_tag < change_tag], fraud[day_tag >= change_tag]

    assert after["valor"].median() < 0.6 * before["valor"].median()
    events_after = ((events["fraud_type"] == VALOR_ALTO) & (events["day"] >= change)).sum()
    assert len(after) / events_after >= world.config.fraud.tactic_change.split_into[0]
