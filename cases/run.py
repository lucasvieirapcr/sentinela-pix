"""Abre os casos novos, prepara a fila e (opcional) decide com o analista simulado.

Uso:
  python -m cases.run                       abre casos e gera explicação, relato e tipo
  python -m cases.run --limite 20           só os 20 de maior prioridade
  python -m cases.run --analista-simulado   também decide os casos abertos (demonstração)
"""

from __future__ import annotations

import argparse
import time

import psycopg

from ai.llm import LLM
from cases.queue import _transactions, decide, enrich_cases, ensure_schema, open_cases
from cases.simulate import ANALISTA_SIMULADO, simulated_decision
from common.settings import get_settings


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepara a fila do analista.")
    parser.add_argument("--limite", type=int, default=None)
    parser.add_argument("--analista-simulado", action="store_true")
    args = parser.parse_args()

    started = time.perf_counter()
    llm = LLM.from_config()
    with psycopg.connect(get_settings().postgres_conninfo) as conn:
        ensure_schema(conn)
        print(f"{open_cases(conn)} casos novos.")
        n = enrich_cases(conn, llm, args.limite)
        print(f"{n} casos preparados (provedor: {llm.provedor}, modelo: {llm.modelo}).")
        if args.analista_simulado:
            tx = _transactions()
            open_ids = conn.execute(
                "SELECT id, transaction_id FROM risk.cases "
                "WHERE status = 'aberto' AND explicacao_llm IS NOT NULL"
            ).fetchall()
            for case_id, tid in open_ids:
                decisao = simulated_decision(tid, bool(tx.loc[tid, "is_fraud"]))
                decide(conn, llm, case_id, decisao, ANALISTA_SIMULADO)
            print(f"{len(open_ids)} casos decididos pelo analista simulado.")
    print(f"Pronto em {time.perf_counter() - started:.0f} s.")


if __name__ == "__main__":
    main()
