from __future__ import annotations

import pytest
from pydantic import ValidationError

from simulator.config import SimulatorConfig, load_config
from tests.conftest import small_config_dict


def test_default_config_is_valid() -> None:
    config = load_config()
    assert config.n_customers == 10_000
    assert abs(sum(p.share for p in config.profiles.values()) - 1) < 1e-9
    assert config.horizon_days >= config.history_days


def test_profile_shares_must_sum_to_one() -> None:
    raw = small_config_dict()
    raw["profiles"]["assalariado"]["share"] = 0.9
    with pytest.raises(ValidationError, match="somar 1"):
        SimulatorConfig.model_validate(raw)


def test_horizon_cannot_be_shorter_than_history() -> None:
    raw = small_config_dict()
    raw["horizon_days"] = raw["history_days"] - 1
    with pytest.raises(ValidationError):
        SimulatorConfig.model_validate(raw)
