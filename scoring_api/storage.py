"""Gravação dos scores e decisões no Postgres, em lote.

Gravar linha a linha custaria uma ida ao banco por PIX. O consumidor junta o lote inteiro e
grava com COPY numa tabela temporária, depois insere ignorando o que já existe: se um lote
for reprocessado (queda antes de confirmar o offset no Kafka), nada é duplicado.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import psycopg

from scoring_api.service import ScoreResult
from scoring_api.shadow import ShadowResult

SQL_FILES = [Path(f"infra/postgres/init/{f}") for f in ("003_risk.sql", "006_monitoring.sql")]


def ensure_schema(conn: psycopg.Connection) -> None:
    for path in SQL_FILES:
        conn.execute(path.read_text(encoding="utf-8"))
    conn.commit()


def save_results(conn: psycopg.Connection, results: Sequence[ScoreResult]) -> int:
    if not results:
        return 0
    with conn.cursor() as cur:
        cur.execute(
            "CREATE TEMP TABLE IF NOT EXISTS _scores (LIKE risk.scores) ON COMMIT DELETE ROWS"
        )
        cur.execute(
            "CREATE TEMP TABLE IF NOT EXISTS _decisions (LIKE risk.decisions) ON COMMIT DELETE ROWS"
        )
        with cur.copy(
            "COPY _scores (transaction_id, score, versao_modelo, latencia_ms, features, "
            "shap_top, pontuado_em) FROM STDIN"
        ) as copy:
            for r in results:
                copy.write_row(
                    (
                        r.transaction_id,
                        r.score,
                        r.versao_modelo,
                        r.latencia_ms,
                        json.dumps(r.features_json()),
                        json.dumps(r.shap_top),
                        r.decidido_em,
                    )
                )
        with cur.copy(
            "COPY _decisions (transaction_id, decisao, regra, decidido_em) FROM STDIN"
        ) as copy:
            for r in results:
                copy.write_row((r.transaction_id, r.decisao, r.regra, r.decidido_em))
        cur.execute("INSERT INTO risk.scores SELECT * FROM _scores ON CONFLICT DO NOTHING")
        inserted = cur.rowcount
        cur.execute("INSERT INTO risk.decisions SELECT * FROM _decisions ON CONFLICT DO NOTHING")
    conn.commit()
    return inserted


def save_shadow(conn: psycopg.Connection, results: Sequence[ShadowResult]) -> None:
    if not results:
        return
    with conn.cursor() as cur:
        cur.execute(
            "CREATE TEMP TABLE IF NOT EXISTS _shadow (LIKE risk.shadow_scores INCLUDING DEFAULTS) "
            "ON COMMIT DELETE ROWS"
        )
        with cur.copy(
            "COPY _shadow (transaction_id, score, alertaria, versao_modelo, latencia_ms) FROM STDIN"
        ) as copy:
            for r in results:
                copy.write_row(
                    (r.transaction_id, r.score, r.alertaria, r.versao_modelo, r.latencia_ms)
                )
        cur.execute("INSERT INTO risk.shadow_scores SELECT * FROM _shadow ON CONFLICT DO NOTHING")
    conn.commit()
