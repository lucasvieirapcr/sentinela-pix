"""Grava as chamadas ao LLM em ops.llm_calls."""

from __future__ import annotations

from dataclasses import asdict

import psycopg

from ai.llm import CallLog

COLUMNS = (
    "etapa",
    "prompt_versao",
    "provedor",
    "modelo",
    "tokens_entrada",
    "tokens_saida",
    "custo_estimado",
    "latencia_ms",
    "sucesso",
    "erro_formato",
    "erro",
    "transaction_id",
)


def save_calls(conn: psycopg.Connection, logs: list[CallLog]) -> int:
    if not logs:
        return 0
    placeholders = ", ".join(["%s"] * len(COLUMNS))
    with conn.cursor() as cur:
        cur.executemany(
            f"INSERT INTO ops.llm_calls ({', '.join(COLUMNS)}) VALUES ({placeholders})",
            [tuple(asdict(log)[c] for c in COLUMNS) for log in logs],
        )
    conn.commit()
    return len(logs)
