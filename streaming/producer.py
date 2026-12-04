"""Produtor Kafka (Redpanda) com entrega confirmada e contagem de erros."""

from __future__ import annotations

import logging

from confluent_kafka import KafkaError, Message, Producer

logger = logging.getLogger(__name__)


class DeliveryTracker:
    """Conta mensagens confirmadas pelo broker e falhas de entrega."""

    def __init__(self) -> None:
        self.delivered = 0
        self.failed = 0

    def __call__(self, error: KafkaError | None, message: Message) -> None:
        if error is not None:
            self.failed += 1
            logger.error("Falha ao entregar mensagem em %s: %s", message.topic(), error)
        else:
            self.delivered += 1


def build_producer(bootstrap_servers: str) -> Producer:
    return Producer(
        {
            "bootstrap.servers": bootstrap_servers,
            # Idempotência + acks=all: sem duplicatas nem perdas em caso de nova tentativa.
            "enable.idempotence": True,
            "acks": "all",
            # Agrupa mensagens por até 5 ms: mais vazão com latência ainda baixa.
            "linger.ms": 5,
            "compression.type": "lz4",
        }
    )


def produce(
    producer: Producer, topic: str, key: str, value: str, on_delivery: DeliveryTracker
) -> None:
    """Publica; se a fila local estiver cheia, espera o broker confirmar e tenta de novo."""
    while True:
        try:
            producer.produce(topic, key=key, value=value, on_delivery=on_delivery)
            return
        except BufferError:
            producer.poll(0.5)
