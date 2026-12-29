"""Testes do atraso informado pelo consumidor, que alimenta o painel e um alerta."""

from __future__ import annotations

import pytest
from confluent_kafka import OFFSET_INVALID, TopicPartition

from scoring_api.consumer import update_lag


class FakeConsumer:
    def __init__(self, position: int, committed: int) -> None:
        self._position, self._committed = position, committed

    def assignment(self):
        return [TopicPartition("t", 0)]

    def get_watermark_offsets(self, tp, timeout, cached):
        return 200, 1_000

    def position(self, parts):
        return [TopicPartition("t", 0, self._position)]

    def committed(self, parts, timeout):
        return [TopicPartition("t", 0, self._committed)]


@pytest.mark.parametrize(
    ("position", "committed", "expected"),
    [
        (990, 950, 10),
        (OFFSET_INVALID, 950, 50),  # acabou de ligar: conta a partir do último confirmado
        (OFFSET_INVALID, OFFSET_INVALID, 0),  # grupo novo começa no fim do tópico
    ],
)
def test_lag_before_and_after_the_first_read(position, committed, expected) -> None:
    assert update_lag(FakeConsumer(position, committed)) == expected
