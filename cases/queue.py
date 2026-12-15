"""Fila de casos do analista (risk.cases).

1. `open_cases`: todo PIX que o score não aprovou vira um caso, com prioridade.
2. `enrich_cases`: explicação (LLM com checagem de números), relato do cliente e tipo de
   golpe sugerido.
3. `decide`: o analista decide; se for fraude, sai o rascunho do MED.

Prioridade = perda esperada = score × valor, dobrada se a conta destino está num anel
detectado. Um PIX de R$ 5 mil com 60% de risco vem antes de um de R$ 200 com 90%.
"""

from __future__ import annotations

from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd
import psycopg
from psycopg.rows import dict_row

from ai.facts import case_facts
from ai.llm import LLM
from ai.store import save_calls
from ai.tasks import classify, draft_med, explain
from cases.simulate import customer_report

SQL_PATH = Path("infra/postgres/init/005_cases.sql")
PESO_ANEL = 2.0


def priority(score: float, valor: float, destino_em_anel: bool) -> float:
    return round(score * valor * (PESO_ANEL if destino_em_anel else 1.0), 2)


def ensure_schema(conn: psycopg.Connection) -> None:
    conn.execute(SQL_PATH.read_text(encoding="utf-8"))
    conn.commit()


def open_cases(conn: psycopg.Connection) -> int:
    rows = conn.execute(
        """
        SELECT d.transaction_id, s.score, s.features
        FROM risk.decisions d
        JOIN risk.scores s USING (transaction_id)
        LEFT JOIN risk.cases c USING (transaction_id)
        WHERE d.decisao <> 'aprovar' AND c.id IS NULL
        """
    ).fetchall()
    if not rows:
        return 0
    with conn.cursor() as cur:
        cur.executemany(
            "INSERT INTO risk.cases (transaction_id, prioridade) VALUES (%s, %s) "
            "ON CONFLICT (transaction_id) DO NOTHING",
            [
                (tid, priority(score, f["valor"], bool(f.get("destino_em_anel"))))
                for tid, score, f in rows
            ],
        )
    conn.commit()
    return len(rows)


@lru_cache
def _transactions(data: Path = Path("data")) -> pd.DataFrame:
    """Detalhes dos PIX (data, contas) e o gabarito, do histórico e do 2º semestre simulado.

    O gabarito só alimenta o relato simulado e o analista simulado, nunca o caso em si.
    """
    from graph.data import full_year

    tx, truth = full_year(data)
    cols = ["id", "ocorrida_em", "conta_origem", "conta_destino", "valor"]
    df = tx[cols].merge(
        truth[["transaction_id", "is_fraud", "fraud_type"]],
        left_on="id",
        right_on="transaction_id",
        how="left",
    )
    return df.drop(columns="transaction_id").set_index("id")


def case_row(conn: psycopg.Connection, case_id: int) -> dict[str, Any]:
    with conn.cursor(row_factory=dict_row) as cur:
        row = cur.execute(
            """
            SELECT c.*, s.score, s.features, s.shap_top, s.versao_modelo, d.decisao, d.regra
            FROM risk.cases c
            JOIN risk.scores s USING (transaction_id)
            JOIN risk.decisions d USING (transaction_id)
            WHERE c.id = %s
            """,
            (case_id,),
        ).fetchone()
    if row is None:
        raise KeyError(case_id)
    tx = _transactions().loc[row["transaction_id"]]
    row.update(
        ocorrida_em=tx["ocorrida_em"],
        conta_origem=tx["conta_origem"],
        conta_destino=tx["conta_destino"],
        valor=float(tx["valor"]),
    )
    return row


def enrich_cases(conn: psycopg.Connection, llm: LLM, limit: int | None = None) -> int:
    """Explicação, relato e tipo sugerido para os casos abertos que ainda não têm explicação."""
    ids = [
        r[0]
        for r in conn.execute(
            "SELECT id FROM risk.cases WHERE explicacao_llm IS NULL "
            "ORDER BY prioridade DESC LIMIT %s",
            (limit,),
        ).fetchall()
    ]
    tx = _transactions()
    for case_id in ids:
        case = case_row(conn, case_id)
        tid = case["transaction_id"]
        facts = case_facts(case["features"], case["shap_top"], case["score"], case["decisao"])
        result = explain(
            llm, facts, transaction_id=tid, tentativas=llm.cfg["tentativas_explicacao"]
        )
        truth = tx.loc[tid]
        relato, _ = customer_report(tid, bool(truth["is_fraud"]), truth["fraud_type"])
        tipo = classify(llm, relato, transaction_id=tid).tipo if relato else None
        conn.execute(
            "UPDATE risk.cases SET explicacao_llm = %s, explicacao_origem = %s, "
            "relato_cliente = %s, tipo_golpe_sugerido = %s WHERE id = %s",
            (result.texto, result.origem, relato, tipo, case_id),
        )
        conn.commit()
        save_calls(conn, llm.logs)
        llm.logs.clear()
    return len(ids)


def decide(
    conn: psycopg.Connection, llm: LLM, case_id: int, decisao: str, analista: str
) -> str | None:
    """Registra a decisão. Se for fraude, gera e grava o rascunho do MED (e o devolve)."""
    if decisao not in ("fraude", "legitimo"):
        raise ValueError(decisao)
    rascunho = None
    if decisao == "fraude":
        case = case_row(conn, case_id)
        case["explicacao"] = case["explicacao_llm"]
        rascunho = draft_med(
            llm, case, case["tipo_golpe_sugerido"], transaction_id=case["transaction_id"]
        )
    conn.execute(
        "UPDATE risk.cases SET status = 'decidido', analista_decisao = %s, analista = %s, "
        "decidido_em = %s, rascunho_med = %s WHERE id = %s",
        (decisao, analista, datetime.now(UTC), rascunho, case_id),
    )
    conn.commit()
    save_calls(conn, llm.logs)
    llm.logs.clear()
    return rascunho
