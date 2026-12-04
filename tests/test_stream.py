"""Testes do streaming: contrato dos eventos, ordem e separação do gabarito.

Não precisam do Redpanda rodando: o produtor é substituído por um falso que guarda as mensagens.
"""

from __future__ import annotations

import json
import time
from itertools import islice

import pytest
from pydantic import ValidationError

from simulator.config import SimulatorConfig
from simulator.schema import LABEL_COLUMNS
from simulator.stream import RatePacer, iter_events, run_stream
from simulator.world import World
from streaming.schemas import PixTransactionEvent


class FakeProducer:
    def __init__(self) -> None:
        self.messages: list[tuple[str, str, str]] = []

    def produce(self, topic: str, key: str, value: str, on_delivery: object) -> None:
        self.messages.append((topic, key, value))
        on_delivery(None, None)  # type: ignore[operator]

    def poll(self, timeout: float) -> int:
        return 0

    def flush(self, timeout: float) -> int:
        return 0


def test_events_follow_contract_and_carry_no_labels(world: World) -> None:
    pairs = list(islice(iter_events(world, 30, 32), 2_000))
    assert len(pairs) == 2_000
    for event, label in pairs:
        payload = json.loads(event.model_dump_json())
        assert not set(LABEL_COLUMNS) & set(payload)
        assert label.transaction_id == event.id
    times = [event.ocorrida_em for event, _ in pairs]
    assert times == sorted(times)


def test_transaction_event_rejects_label_fields() -> None:
    valid = {
        "id": "tx_20260101_000001",
        "ocorrida_em": "2026-01-01T10:00:00-03:00",
        "conta_origem": "acc_000001",
        "conta_destino": "acc_000002",
        "chave_destino": "cpf-sint-000002",
        "valor": 10.5,
        "device_id": "dev_0000000001",
        "canal": "app",
    }
    PixTransactionEvent.model_validate(valid)
    with pytest.raises(ValidationError):
        PixTransactionEvent.model_validate({**valid, "is_fraud": True})
    with pytest.raises(ValidationError):
        PixTransactionEvent.model_validate({**valid, "ocorrida_em": "2026-01-01T10:00:00"})


def test_stream_keys_by_origin_account_and_splits_topics(small_config: SimulatorConfig) -> None:
    producer = FakeProducer()
    tracker = run_stream(small_config, producer, rate=100_000, start_day=45, max_events=300)  # type: ignore[arg-type]
    assert tracker.failed == 0
    tx_messages = [m for m in producer.messages if m[0] == small_config.stream.topic]
    gt_messages = [m for m in producer.messages if m[0] == small_config.stream.ground_truth_topic]
    assert len(tx_messages) == len(gt_messages) == 300
    for _, key, value in tx_messages:
        assert json.loads(value)["conta_origem"] == key
    first_event_time = json.loads(tx_messages[0][2])["ocorrida_em"]
    assert first_event_time.startswith("2026-02-15")  # dia 45 = primeiro dia após o histórico


def test_unconfirmed_messages_count_as_failures(small_config: SimulatorConfig) -> None:
    class StuckProducer(FakeProducer):
        def flush(self, timeout: float) -> int:
            return 7  # mensagens que o broker não confirmou

    tracker = run_stream(small_config, StuckProducer(), rate=100_000, start_day=45, max_events=5)  # type: ignore[arg-type]
    assert tracker.failed == 7


def test_rate_pacer_limits_throughput() -> None:
    pacer = RatePacer(rate_per_second=500)
    started = time.perf_counter()
    for _ in range(51):
        pacer.wait()
    assert time.perf_counter() - started >= 0.09
