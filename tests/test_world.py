"""Testes do mundo simulado: reprodutibilidade, consistência e dados claramente fictícios."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from simulator.config import SimulatorConfig
from simulator.world import World, build_world


def test_same_seed_builds_identical_world(small_config: SimulatorConfig, world: World) -> None:
    other = build_world(small_config)
    np.testing.assert_array_equal(world.contacts, other.contacts)
    np.testing.assert_array_equal(world.open_day, other.open_day)
    pd.testing.assert_frame_equal(world.customers_table(), other.customers_table())
    pd.testing.assert_frame_equal(world.fraud_events, other.fraud_events)


def test_different_seed_builds_different_world(small_config: SimulatorConfig, world: World) -> None:
    other = build_world(small_config.model_copy(update={"seed": small_config.seed + 1}))
    assert not np.array_equal(world.income, other.income)


def test_contacts_are_regular_customers_and_never_self(world: World) -> None:
    for i in range(world.n_accounts):
        row = world.contacts[i]
        row = row[row >= 0]
        assert row.size >= 3
        assert i not in row
        assert (row < world.n_regular).all()
        assert np.unique(row).size == row.size


def test_identifiers_are_clearly_synthetic(world: World) -> None:
    assert all(re.fullmatch(r"cli_\d{6}", c) for c in world.customer_ids)
    assert all(re.fullmatch(r"acc_\d{6}", a) for a in world.account_ids)
    for key in world.pix_key:
        assert "sint" in key or key.endswith(".invalid") or key.startswith("evp_")
    assert len(set(world.pix_key)) == world.n_accounts


def test_ring_accounts_are_recent_when_ring_starts(world: World) -> None:
    rc = world.config.fraud.anel_laranja
    assert len(world.rings) == rc.n_rings
    for ring in world.rings.values():
        age = ring.start_day - world.open_day[ring.accounts]
        assert ((age >= rc.account_age_days[0]) & (age <= rc.account_age_days[1])).all()
        assert (world.key_day[ring.accounts] >= world.open_day[ring.accounts]).all()
        assert world.is_mule[ring.accounts].all()
        assert ring.first_layer.size >= 1 and ring.second_layer.size >= 1


def test_victims_are_regular_customers_with_open_accounts(world: World) -> None:
    events = world.fraud_events
    assert not world.is_mule[events["victim"]].any()
    assert (world.open_day[events["victim"]] < events["day"]).all()


def test_takeover_devices_are_registered_for_the_victim(world: World) -> None:
    takeovers = world.fraud_events[world.fraud_events["fraud_type"] == "troca_dispositivo"]
    registry = {device: customer for device, customer, _ in world.device_registry}
    assert len(takeovers) > 0
    for event in takeovers.itertuples():
        assert registry[event.device_id] == event.victim


def test_bank_tables_have_expected_columns(world: World) -> None:
    assert list(world.customers_table().columns) == ["id", "perfil", "renda_mensal", "criado_em"]
    assert list(world.accounts_table().columns) == ["id", "customer_id", "aberta_em", "status"]
    assert list(world.pix_keys_table().columns) == ["chave", "account_id", "tipo", "criada_em"]
    assert list(world.devices_table().columns) == ["id", "customer_id", "primeiro_uso"]
    # O perfil de laranja não aparece no cadastro: laranjas parecem clientes comuns
    assert "laranja" not in set(world.customers_table()["perfil"])
