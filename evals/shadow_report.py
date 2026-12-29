"""Relatório do modo sombra: docs/fase6_sombra.md

1. Quanto a sombra custa: os mesmos PIX, em lotes alternados com e sem o desafiante. A
   alternância faz as duas medidas pegarem a mesma carga do computador.
2. O que o desafiante faria no streaming, conferido com o gabarito.

Uso (Redis aquecido e streaming já consumido): python -m evals.shadow_report [--n 6000]
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
import psycopg

from common.settings import get_settings
from drift.scores import SEMESTER, labeled_transactions
from evals.model_report import brl, inteiro, num
from scoring_api.runtime import build_scorer, build_shadow

DOC = Path("docs/fase6_sombra.md")
BATCH = 250


def benchmark(n: int) -> tuple[pd.DataFrame, str, str]:
    scorer = build_scorer()
    shadow = build_shadow(scorer.model.versao)
    if shadow is None:
        raise SystemExit("Não há desafiante diferente do campeão: rode `make retrain`.")
    since = pd.Timestamp("2026-10-20", tz="America/Sao_Paulo")
    events = pd.read_parquet(SEMESTER, filters=[("ocorrida_em", ">=", since)]).head(n)
    rows = []
    for start in range(0, len(events), BATCH):
        batch = list(events.iloc[start : start + BATCH].itertuples(index=False))
        # Só consulta (não altera as janelas). O primeiro lote aquece as conexões e não conta.
        for with_shadow in (False, True) if (start // BATCH) % 2 else (True, False):
            begin = time.perf_counter()
            results = [scorer.score(e, atualizar_estado=False, origem="benchmark") for e in batch]
            if with_shadow:
                shadow.score_batch(results)
            per_pix = (time.perf_counter() - begin) * 1000 / len(batch)
            if start:
                rows += [
                    {"sombra": with_shadow, "decisao_ms": r.latencia_ms, "lote_ms": per_pix}
                    for r in results
                ]
    return pd.DataFrame(rows), scorer.model.versao, shadow.model.versao


def live_comparison(conn: psycopg.Connection) -> pd.DataFrame:
    df = pd.DataFrame(
        conn.execute(
            """
            SELECT h.transaction_id, d.decisao <> 'aprovar', h.alertaria
            FROM risk.shadow_scores h JOIN risk.decisions d USING (transaction_id)
            """
        ).fetchall(),
        columns=["transaction_id", "campeao", "desafiante"],
    )
    return df.merge(labeled_transactions(), on="transaction_id", validate="one_to_one")


def main() -> None:
    parser = argparse.ArgumentParser(description="Relatório do modo sombra.")
    parser.add_argument("--n", type=int, default=6_000)
    args = parser.parse_args()

    bench, champion, challenger = benchmark(args.n)
    with psycopg.connect(get_settings().postgres_conninfo) as conn:
        live = live_comparison(conn)

    lines = [
        "# Fase 6: desafiante em modo sombra",
        "",
        f"Gerado por `make shadow-report`. Campeão v{champion}, desafiante v{challenger}.",
        "",
        "## Quanto custa",
        "",
        f"{inteiro(len(bench) / 2)} PIX, cada um pontuado com e sem a sombra, em lotes alternados. "
        "A decisão sai antes de o desafiante rodar.",
        "",
        "| | Decisão p50 | Decisão p95 | Decisão p99 | Tempo total por PIX |",
        "|---|---:|---:|---:|---:|",
    ]
    for on, label in ((False, "Sem sombra"), (True, "Com sombra")):
        part = bench[bench["sombra"] == on]
        q = part["decisao_ms"].quantile([0.5, 0.95, 0.99])
        cells = [*(q[p] for p in (0.5, 0.95, 0.99)), part["lote_ms"].mean()]
        lines.append(f"| {label} | " + " | ".join(f"{num(c, 1)} ms" for c in cells) + " |")

    first, last = live["ocorrida_em"].min(), live["ocorrida_em"].max()
    lines += [
        "",
        "## O que ele faria no streaming",
        "",
        f"{inteiro(len(live))} PIX consumidos do tópico, de {first:%d/%m/%Y} a {last:%d/%m/%Y} no "
        f"calendário simulado, com {inteiro(live['y'].sum())} fraudes.",
        "",
        "| | PIX | Eram fraude | Prejuízo envolvido |",
        "|---|---:|---:|---:|",
    ]
    for label, a, b in (
        ("Os dois alertam", True, True),
        ("Só o campeão alerta", True, False),
        ("Só o desafiante alerta", False, True),
        ("Os dois aprovam", False, False),
    ):
        part = live[(live["campeao"] == a) & (live["desafiante"] == b)]
        lines.append(
            f"| {label} | {inteiro(len(part))} | {inteiro(part['y'].sum())} | "
            f"{brl(part['prejuizo'].sum())} |"
        )
    lines += [
        "",
        "São poucos dias de streaming. A comparação que vale para decidir a troca é a do período "
        "inteiro, em [fase6_desafiante.md](fase6_desafiante.md).",
        "",
    ]
    DOC.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
