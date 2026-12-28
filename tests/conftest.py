"""Fixtures compartilhadas: um mundo pequeno, rápido de gerar, com a mesma lógica do padrão."""

from __future__ import annotations

import os
from datetime import date

import pandas as pd
import pytest
import yaml

from simulator.config import DEFAULT_CONFIG_PATH, SimulatorConfig
from simulator.generator import iter_transactions
from simulator.world import World, build_world

# Os testes não acessam o banco, mas as configurações exigem a senha (no CI não há .env).
os.environ.setdefault("POSTGRES_PASSWORD", "apenas-teste")


def small_config_dict() -> dict:
    with open(DEFAULT_CONFIG_PATH, encoding="utf-8") as file:
        raw = yaml.safe_load(file)
    raw["n_customers"] = 800
    raw["history_days"] = 45
    raw["horizon_days"] = 60
    raw["fraud"]["mule_pool_size"] = 40
    raw["fraud"]["anel_laranja"]["n_rings"] = 4
    raw["fraud"]["valor_alto_destino_novo"]["events_per_day"] = 3.0
    raw["fraud"]["tactic_change"]["date"] = date(2026, 1, 31)  # dia 30
    return raw


@pytest.fixture(scope="session")
def small_config() -> SimulatorConfig:
    return SimulatorConfig.model_validate(small_config_dict())


@pytest.fixture(scope="session")
def world(small_config: SimulatorConfig) -> World:
    return build_world(small_config)


@pytest.fixture(scope="session")
def history(world: World) -> pd.DataFrame:
    """Todas as transações do horizonte do mundo pequeno, com rótulos."""
    blocks = list(iter_transactions(world, 0, world.config.horizon_days))
    df = pd.concat(blocks, ignore_index=True)
    df["day"] = (df["ocorrida_em"].dt.tz_localize(None) - pd.Timestamp("2026-01-01")).dt.days
    return df
