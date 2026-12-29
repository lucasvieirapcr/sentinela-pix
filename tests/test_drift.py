"""Testes dos sinais de deriva."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from drift.monitor import daily_results, summarize
from drift.signals import (
    bin_edges,
    daily_counts,
    first_alarm,
    psi,
    recall_signal,
    rolling_sum,
    volume_signal,
)


def _days(n: int) -> pd.DatetimeIndex:
    return pd.date_range("2026-07-01", periods=n, freq="D")


def _psi_between(reference: np.ndarray, current: np.ndarray) -> float:
    edges = bin_edges(reference, 10)
    zeros = np.zeros
    base = daily_counts(reference, zeros(len(reference), dtype=int), 1, edges)[0]
    return float(psi(base, daily_counts(current, zeros(len(current), dtype=int), 1, edges))[0])


def test_psi_is_low_for_same_distribution_and_high_after_shift() -> None:
    rng = np.random.default_rng(0)
    reference = rng.normal(0, 1, 20_000)
    assert _psi_between(reference, rng.normal(0, 1, 20_000)) < 0.01
    assert _psi_between(reference, rng.normal(1, 1, 20_000)) > 0.2


def test_psi_matches_the_formula() -> None:
    # Contagens grandes: a suavização de meio evento quase não pesa.
    value = psi(np.array([500_000, 500_000]), np.array([[250_000, 750_000]]))[0]
    expected = (0.25 - 0.5) * np.log(0.25 / 0.5) + (0.75 - 0.5) * np.log(0.75 / 0.5)
    assert value == pytest.approx(expected, rel=1e-4)


def test_rare_shift_is_invisible_in_the_whole_population() -> None:
    """0,1% dos PIX mudam por completo e o PSI geral nem se mexe. Por isso ele não basta."""
    rng = np.random.default_rng(1)
    reference = rng.normal(0, 1, 100_000)
    current = rng.normal(0, 1, 100_000)
    current[:100] = 50.0
    assert _psi_between(reference, current) < 0.01


def test_binary_feature_and_missing_values_get_their_own_bins() -> None:
    edges = bin_edges(np.array([0.0] * 95 + [1.0] * 5), 10)
    counts = daily_counts(np.array([0.0, 1.0, 1.0, np.nan]), np.array([0, 0, 1, 1]), 2, edges)
    assert counts.tolist() == [[1, 1, 0], [0, 1, 1]]


def test_rolling_sum_covers_only_the_window() -> None:
    counts = np.arange(1, 6).reshape(-1, 1)
    assert rolling_sum(counts, 2).ravel().tolist() == [1, 3, 5, 7, 9]


def test_volume_signal_uses_only_previous_days() -> None:
    alerts = pd.Series([10.0, 12.0, 8.0, 11.0, 9.0, 40.0], index=_days(6))
    out = volume_signal(alerts, history_days=5, n_std=3)
    assert out["valor"].iloc[:5].isna().all()
    assert not out["disparou"].iloc[:5].any()
    assert out["disparou"].iloc[5]


def test_recall_signal_waits_for_the_labels() -> None:
    days = _days(40)
    frauds = pd.Series(50.0, index=days)
    caught = pd.Series(np.where(np.arange(40) < 20, 49.0, 35.0), index=days)  # cai no dia 20
    out = recall_signal(frauds, caught, 0.98, delay_days=10, window_days=5, n_std=3)
    change = days[20]
    assert not out["disparou"][out.index < change].any()
    detected = first_alarm(out["disparou"], change)
    assert detected is not None and detected >= 10  # antes disso não há rótulo


def test_recall_floor_is_looser_with_fewer_frauds() -> None:
    few = recall_signal(pd.Series([5.0]), pd.Series([5.0]), 0.95, 0, 1, 3)["limite"][0]
    many = recall_signal(pd.Series([500.0]), pd.Series([500.0]), 0.95, 0, 1, 3)["limite"][0]
    assert few < many < 0.95


def _signals(name: str, fired: list[bool]) -> pd.DataFrame:
    days = _days(len(fired))
    return pd.DataFrame({"dia": days, "sinal": name, "valor": 1.0, "disparou": fired})


def test_signal_already_firing_does_not_count_as_detection() -> None:
    change = pd.Timestamp("2026-07-04")
    fired = {
        "psi_todos": [False] * 6,
        "psi_alertados": [False, False, True, True, True, True],
        "volume_alertas": [False, False, False, False, True, False],
        "recall_atrasado": [True, False, False, False, False, True],
    }
    out = summarize(pd.concat([_signals(k, v) for k, v in fired.items()]), change)
    assert out.loc["psi_alertados", "ja_disparado"]
    assert pd.isna(out.loc["psi_alertados", "dias_ate_detectar"])
    assert pd.isna(out.loc["psi_todos", "dias_ate_detectar"])
    assert out.loc["volume_alertas", "dias_ate_detectar"] == 1
    assert out.loc["recall_atrasado", "alarmes_falsos"] == 1


def test_daily_results_split_loss_between_caught_and_missed() -> None:
    df = pd.DataFrame(
        {"dia": _days(1).repeat(4), "y": [1, 1, 0, 0], "prejuizo": [100.0, 30.0, 0.0, 0.0]}
    )
    row = daily_results(df, pd.Series([True, False, True, False])).iloc[0]
    assert row["fraudes_pegas"] == 1
    assert row["falsos_positivos"] == 1
    assert (row["prejuizo_evitado"], row["prejuizo_perdido"]) == (100.0, 30.0)
