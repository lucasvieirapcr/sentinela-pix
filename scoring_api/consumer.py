"""Consumidor do score: lê pix.transactions, pontua, publica em pix.decisions e grava no banco.

Garantia "pelo menos uma vez": o offset só é confirmado depois que o lote foi publicado e
gravado. Se o processo cair no meio, o lote volta; o banco ignora o que já existe e o Redis
reconhece os PIX já vistos, então nada é contado duas vezes.

Métricas Prometheus em http://127.0.0.1:9101/metrics

Uso: python -m scoring_api.consumer [--max-mensagens N] [--desde-o-inicio]
"""

from __future__ import annotations

import argparse
import json
import logging
import time

import psycopg
from confluent_kafka import Consumer, KafkaError, TopicPartition
from prometheus_client import start_http_server
from pydantic import ValidationError

from common.settings import get_settings
from scoring_api.metrics import CONSUMER_BATCH, CONSUMER_LAG, ERRORS
from scoring_api.runtime import build_scorer, build_shadow
from scoring_api.service import Scorer, ScoreResult, load_config
from scoring_api.shadow import ShadowScorer
from scoring_api.storage import ensure_schema, save_results, save_shadow
from streaming.producer import DeliveryTracker, build_producer, produce
from streaming.schemas import PixTransactionEvent

logger = logging.getLogger(__name__)
METRICS_PORT = 9101
LAG_EVERY_S = 5.0


def update_lag(consumer: Consumer) -> int:
    total = 0
    for tp in consumer.assignment():
        _, high = consumer.get_watermark_offsets(tp, timeout=2, cached=True)
        here = [TopicPartition(tp.topic, tp.partition)]
        pos = consumer.position(here)[0].offset
        if pos < 0:  # ainda não leu nada nesta execução: vale o último offset confirmado
            pos = consumer.committed(here, timeout=2)[0].offset
        # Grupo novo não tem offset confirmado e começa no fim do tópico: não há fila.
        lag = max(high - pos, 0) if pos >= 0 else 0
        CONSUMER_LAG.labels(str(tp.partition)).set(lag)
        total += lag
    return total


def process_batch(scorer: Scorer, messages) -> tuple[list[ScoreResult], int]:
    results, invalid = [], 0
    for msg in messages:
        if msg.error():
            if msg.error().code() != KafkaError._PARTITION_EOF:
                ERRORS.labels("consumidor", "kafka").inc()
                logger.error("Erro do Kafka: %s", msg.error())
            continue
        try:
            event = PixTransactionEvent.model_validate_json(msg.value())
        except ValidationError:
            # Mensagem fora do contrato: conta e segue (não trava a partição inteira)
            invalid += 1
            ERRORS.labels("consumidor", "evento_invalido").inc()
            continue
        results.append(scorer.score(event, origem="consumidor"))
    return results, invalid


def run_shadow(conn: psycopg.Connection, shadow: ShadowScorer, results) -> None:
    try:
        save_shadow(conn, shadow.score_batch(results))
    except psycopg.OperationalError:
        raise  # banco fora do ar: o próximo lote também não gravaria as decisões
    except psycopg.Error as exc:
        conn.rollback()
        ERRORS.labels("sombra", type(exc).__name__).inc()
        logger.exception("Não consegui gravar o resultado do desafiante.")


def run(max_messages: int | None, from_beginning: bool) -> None:
    settings = get_settings()
    cfg = load_config()["kafka"]
    scorer = build_scorer()
    shadow = build_shadow(scorer.model.versao)
    consumer = Consumer(
        {
            "bootstrap.servers": settings.kafka_bootstrap_servers,
            "group.id": cfg["grupo"],
            "enable.auto.commit": False,
            "auto.offset.reset": "earliest" if from_beginning else "latest",
        }
    )
    producer = build_producer(settings.kafka_bootstrap_servers)
    tracker = DeliveryTracker()
    consumer.subscribe([cfg["topico_entrada"]])
    start_http_server(METRICS_PORT)
    logger.info(
        "Consumindo %s com o modelo %s (%s). Métricas em :%s",
        cfg["topico_entrada"],
        scorer.model.versao,
        scorer.model.origem,
        METRICS_PORT,
    )

    processed, started, last_lag = 0, time.perf_counter(), 0.0
    with psycopg.connect(settings.postgres_conninfo) as conn:
        ensure_schema(conn)
        try:
            while max_messages is None or processed < max_messages:
                messages = consumer.consume(num_messages=cfg["lote_maximo"], timeout=1.0)
                if not messages:
                    if time.perf_counter() - last_lag > LAG_EVERY_S:
                        update_lag(consumer)
                        last_lag = time.perf_counter()
                    continue
                batch_start = time.perf_counter()
                results, _ = process_batch(scorer, messages)
                for r in results:
                    produce(
                        producer,
                        cfg["topico_saida"],
                        r.transaction_id,
                        json.dumps(r.decision_message()),
                        tracker,
                    )
                producer.poll(0)
                if producer.flush(30):
                    raise RuntimeError("Decisões não confirmadas pelo broker; lote não confirmado")
                save_results(conn, results)
                consumer.commit(asynchronous=False)
                if shadow is not None:
                    # Depois do commit: a sombra não atrasa nem refaz nenhuma decisão.
                    run_shadow(conn, shadow, results)
                CONSUMER_BATCH.observe(time.perf_counter() - batch_start)
                processed += len(results)
                if time.perf_counter() - last_lag > LAG_EVERY_S:
                    lag = update_lag(consumer)
                    last_lag = time.perf_counter()
                    rate = processed / (last_lag - started)
                    logger.info("%s PIX pontuados (%.0f/s), atraso %s", f"{processed:,}", rate, lag)
        except KeyboardInterrupt:
            logger.info("Interrompido pelo usuário.")
        finally:
            consumer.close()
    elapsed = time.perf_counter() - started
    logger.info("Fim: %s PIX em %.1f s.", f"{processed:,}", elapsed)


def main() -> None:
    parser = argparse.ArgumentParser(description="Score em streaming.")
    parser.add_argument("--max-mensagens", type=int, default=None)
    parser.add_argument(
        "--desde-o-inicio",
        action="store_true",
        help="Sem offset salvo, começa do início do tópico (padrão: só mensagens novas).",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(args.max_mensagens, args.desde_o_inicio)


if __name__ == "__main__":
    main()
