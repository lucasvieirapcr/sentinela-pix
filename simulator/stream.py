"""Geração contínua: publica transações no tópico `pix.transactions` a uma taxa configurável.

O streaming continua o mesmo mundo do histórico, a partir do dia seguinte ao último dia do lote.
Decisões importantes:
- Chave da mensagem = conta de origem. Todas as transações de uma conta caem na mesma partição
  e chegam em ordem, o que as features por janela da Fase 3 precisam.
- `ocorrida_em` é o tempo do evento no calendário simulado; a taxa controla só a vazão.
  As janelas de features usarão o tempo do evento (event time), não o relógio da máquina.
- O gabarito vai para outro tópico (`sim.ground_truth`), nunca dentro do evento.

Uso: python -m simulator.stream [--rate 50] [--max-events 1000] [--start-day 180]
"""

from __future__ import annotations

import argparse
import logging
import time
from collections.abc import Iterator
from pathlib import Path

from confluent_kafka import Producer

from common.settings import get_settings
from simulator.config import DEFAULT_CONFIG_PATH, SimulatorConfig, load_config
from simulator.generator import iter_transactions
from simulator.schema import split_labels
from simulator.world import World, build_world
from streaming.producer import DeliveryTracker, build_producer, produce
from streaming.schemas import GroundTruthEvent, PixTransactionEvent, to_datetime

logger = logging.getLogger(__name__)
LOG_EVERY = 1_000
FLUSH_TIMEOUT_SECONDS = 30


class RatePacer:
    """Mantém uma taxa média de eventos por segundo. Se atrasar, recupera sem dormir."""

    def __init__(self, rate_per_second: float) -> None:
        self.interval = 1.0 / rate_per_second
        self.next_at = time.perf_counter()

    def wait(self) -> None:
        delay = self.next_at - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        self.next_at += self.interval


def iter_events(
    world: World, start_day: int, end_day: int
) -> Iterator[tuple[PixTransactionEvent, GroundTruthEvent]]:
    """Pares (evento de transação, rótulo) em ordem cronológica, já validados pelos contratos."""
    for block in iter_transactions(world, start_day, end_day):
        transactions, labels = split_labels(block)
        for tx, label in zip(
            transactions.to_dict("records"), labels.to_dict("records"), strict=True
        ):
            tx["ocorrida_em"] = to_datetime(tx["ocorrida_em"])
            yield PixTransactionEvent(**tx), GroundTruthEvent(**label)


def run_stream(
    config: SimulatorConfig,
    producer: Producer,
    rate: float,
    start_day: int,
    max_events: int | None = None,
) -> DeliveryTracker:
    world = build_world(config)
    tracker = DeliveryTracker()
    pacer = RatePacer(rate)
    sent = 0
    logger.info(
        "Publicando a partir de %s, %.0f transações/s (Ctrl+C para parar).",
        config.day_to_date(start_day),
        rate,
    )
    try:
        for event, label in iter_events(world, start_day, config.horizon_days):
            pacer.wait()
            produce(
                producer, config.stream.topic, event.conta_origem, event.model_dump_json(), tracker
            )
            produce(
                producer,
                config.stream.ground_truth_topic,
                event.id,
                label.model_dump_json(),
                tracker,
            )
            producer.poll(0)
            sent += 1
            if sent % LOG_EVERY == 0:
                logger.info(
                    "%s transações publicadas (tempo simulado: %s)", f"{sent:,}", event.ocorrida_em
                )
            if max_events is not None and sent >= max_events:
                break
    except KeyboardInterrupt:
        logger.info("Interrompido pelo usuário.")
    finally:
        # Mensagens que o broker não confirmou dentro do prazo também contam como falha
        tracker.failed += producer.flush(FLUSH_TIMEOUT_SECONDS)
    logger.info(
        "Fim: %s transações publicadas; %s mensagens confirmadas, %s falhas.",
        f"{sent:,}",
        f"{tracker.delivered:,}",
        tracker.failed,
    )
    return tracker


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Publica transações sintéticas no Redpanda.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--rate", type=float, default=settings.stream_rate_tps)
    parser.add_argument("--max-events", type=int, default=None)
    parser.add_argument(
        "--start-day",
        type=int,
        default=None,
        help="Dia simulado inicial (padrão: após o histórico).",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    config = load_config(args.config)
    start_day = config.history_days if args.start_day is None else args.start_day
    producer = build_producer(settings.kafka_bootstrap_servers)
    tracker = run_stream(config, producer, args.rate, start_day, args.max_events)
    if tracker.failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
