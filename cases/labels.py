"""Decisões dos analistas viram rótulos para o treino.

Grava data/labels/analista.parquet (transaction_id, rotulo, analista, decidido_em). O treino
(model/dataset.py) usa esses rótulos no lugar do gabarito quando o PIX está na janela de
treino. Também mede a concordância analista × modelo, que vai para evals.results.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import psycopg

from common.settings import get_settings

LABELS_PATH = Path("data/labels/analista.parquet")


def export_labels(conn: psycopg.Connection, path: Path = LABELS_PATH) -> pd.DataFrame:
    rows = conn.execute(
        """
        SELECT c.transaction_id, c.analista_decisao = 'fraude' AS rotulo, c.analista,
               c.decidido_em, d.decisao
        FROM risk.cases c JOIN risk.decisions d USING (transaction_id)
        WHERE c.status = 'decidido'
        """
    ).fetchall()
    df = pd.DataFrame(
        rows, columns=["transaction_id", "rotulo", "analista", "decidido_em", "decisao_modelo"]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return df


def agreement(labels: pd.DataFrame) -> dict[str, float]:
    """Dos casos que o modelo parou, quantos o analista confirmou como fraude, por decisão."""
    out = {"casos_decididos": float(len(labels))}
    if labels.empty:
        return out
    out["confirmados_fraude"] = float(labels["rotulo"].mean())
    for decisao, group in labels.groupby("decisao_modelo"):
        out[f"confirmados_fraude_{decisao}"] = float(group["rotulo"].mean())
    return out


def main() -> None:
    with psycopg.connect(get_settings().postgres_conninfo) as conn:
        labels = export_labels(conn)
    print(f"{len(labels)} rótulos em {LABELS_PATH}")
    for k, v in agreement(labels).items():
        print(f"  {k}: {v:.0f}" if k == "casos_decididos" else f"  {k}: {v:.1%}")


if __name__ == "__main__":
    main()
