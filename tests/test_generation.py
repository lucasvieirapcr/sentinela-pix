"""Testes das transações geradas: comportamento normal, sazonalidade e consistência."""

from __future__ import annotations

import pandas as pd

from simulator.behavior import seasonal_multiplier
from simulator.config import SimulatorConfig
from simulator.generator import generate_day
from simulator.schema import LABEL_COLUMNS, TRANSACTION_COLUMNS, split_labels
from simulator.world import World, build_world


def test_same_seed_generates_identical_day(small_config: SimulatorConfig, world: World) -> None:
    other = build_world(small_config)
    pd.testing.assert_frame_equal(generate_day(world, 7), generate_day(other, 7))


def test_days_are_independent_of_generation_order(world: World) -> None:
    """Gerar o dia 10 sozinho dá o mesmo resultado que depois de gerar outros dias."""
    first = generate_day(world, 10)
    generate_day(world, 3)
    pd.testing.assert_frame_equal(first, generate_day(world, 10))


def test_history_is_chronological_with_unique_ids(history: pd.DataFrame) -> None:
    assert history["ocorrida_em"].is_monotonic_increasing
    assert history["id"].is_unique
    assert (history["valor"] > 0).all()


def test_transactions_only_involve_open_accounts(world: World, history: pd.DataFrame) -> None:
    index = {account: i for i, account in enumerate(world.account_ids)}
    origin = history["conta_origem"].map(index).to_numpy()
    dest = history["conta_destino"].map(index).to_numpy()
    day = history["day"].to_numpy()
    assert (world.open_day[origin] <= day).all()
    assert (world.open_day[dest] <= day).all()
    assert (origin != dest).all()


def test_labels_are_separated_from_transactions(history: pd.DataFrame) -> None:
    transactions, ground_truth = split_labels(history)
    assert list(transactions.columns) == TRANSACTION_COLUMNS
    assert not set(LABEL_COLUMNS) & set(transactions.columns)
    assert list(ground_truth.columns) == ["transaction_id", *LABEL_COLUMNS]
    assert len(ground_truth) == len(transactions)


def test_seasonal_multiplier(small_config: SimulatorConfig) -> None:
    # 05/01/2026 é segunda-feira e dia de pagamento; 12/01/2026 é segunda comum
    payday = small_config.date_to_day(pd.Timestamp("2026-01-05").date())
    ordinary_monday = small_config.date_to_day(pd.Timestamp("2026-01-12").date())
    assert seasonal_multiplier(small_config, payday) == 1.5 * seasonal_multiplier(
        small_config, ordinary_monday
    )
    sunday = small_config.date_to_day(pd.Timestamp("2026-01-11").date())
    assert seasonal_multiplier(small_config, sunday) < seasonal_multiplier(
        small_config, ordinary_monday
    )


def test_payday_has_more_volume_than_ordinary_weekdays(history: pd.DataFrame) -> None:
    normal = history[history["scenario"] == "normal"]
    daily = normal.groupby(normal["ocorrida_em"].dt.date).size()
    dates = pd.to_datetime(pd.Series(daily.index))
    is_payday = dates.dt.day.isin([5, 20]).to_numpy()
    is_weekday = (dates.dt.day_of_week < 4).to_numpy()  # segunda a quinta, multiplicadores ~1
    assert daily[is_payday & is_weekday].mean() > 1.3 * daily[~is_payday & is_weekday].mean()


def _with_profile(world: World, history: pd.DataFrame) -> pd.DataFrame:
    customers = world.customers_table().set_index("id")["perfil"]
    accounts = world.accounts_table().set_index("id")["customer_id"]
    normal = history[history["scenario"] == "normal"].copy()
    normal["perfil"] = normal["conta_origem"].map(accounts).map(customers)
    return normal


def test_amounts_follow_profile_income(world: World, history: pd.DataFrame) -> None:
    median = _with_profile(world, history).groupby("perfil")["valor"].median()
    assert median["pequeno_comerciante"] > median["assalariado"] > median["estudante"]


def test_hours_follow_profile_routine(world: World, history: pd.DataFrame) -> None:
    normal = _with_profile(world, history)
    hours = normal["ocorrida_em"].dt.hour
    retiree_daytime = hours[normal["perfil"] == "aposentado"].between(6, 17).mean()
    student_night = (hours[normal["perfil"] == "estudante"] >= 22).mean()
    retiree_night = (hours[normal["perfil"] == "aposentado"] >= 22).mean()
    assert retiree_daytime > 0.85
    assert student_night > 3 * retiree_night


def test_most_payments_go_to_known_recipients(world: World, history: pd.DataFrame) -> None:
    normal = history[history["scenario"] == "normal"].sample(5_000, random_state=0)
    index = {account: i for i, account in enumerate(world.account_ids)}
    known = [
        index[d] in world.contacts[index[o]]
        for o, d in zip(normal["conta_origem"], normal["conta_destino"], strict=True)
    ]
    expected = world.config.behavior.known_recipient_prob
    assert abs(sum(known) / len(known) - expected) < 0.05
