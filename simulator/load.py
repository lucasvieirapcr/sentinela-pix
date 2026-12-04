"""Carga do histórico (Parquet) no PostgreSQL com COPY.

COPY é o caminho de carga em massa do Postgres: ordens de grandeza mais rápido que INSERT
linha a linha. A carga é idempotente: as tabelas são esvaziadas antes.

Nas tabelas grandes, chave primária e índices são removidos antes do COPY e recriados depois:
construir um índice de uma vez é muito mais barato do que atualizá-lo a cada linha inserida.
As definições são lidas do catálogo do Postgres, então o SQL de criação fica só em infra/.

Uso: python -m simulator.load [--data data]
"""

from __future__ import annotations

import argparse
import io
import logging
import time
from pathlib import Path

import pandas as pd
import psycopg

from common.settings import get_settings

logger = logging.getLogger(__name__)

# Ordem respeita as chaves estrangeiras (clientes antes de contas, contas antes de chaves...).
LOAD_ORDER = [
    ("bank", "customers"),
    ("bank", "accounts"),
    ("bank", "devices"),
    ("bank", "pix_keys"),
    ("bank", "transactions"),
    ("sim", "ground_truth"),
    ("sim", "ring_accounts"),
]
# Tabelas grandes, sem chaves estrangeiras apontando para elas: índices recriados após a carga.
BULK_TABLES = {"bank.transactions", "sim.ground_truth"}
CHUNK_ROWS = 200_000


def _index_ddl(conn: psycopg.Connection, table: str) -> list[tuple[str, str]]:
    """(comando para remover, comando para recriar) de cada índice e da chave primária."""
    schema, name = table.split(".")
    constraints = conn.execute(
        """
        SELECT conname, pg_get_constraintdef(oid) FROM pg_constraint
        WHERE conrelid = %s::regclass AND contype = 'p'
        """,
        (table,),
    ).fetchall()
    indexes = conn.execute(
        """
        SELECT i.indexname, i.indexdef FROM pg_indexes i
        WHERE i.schemaname = %s AND i.tablename = %s
          AND NOT EXISTS (
              SELECT 1 FROM pg_constraint c
              WHERE c.conindid = format('%%I.%%I', i.schemaname, i.indexname)::regclass
          )
        """,
        (schema, name),
    ).fetchall()
    ddl = [
        (
            f"ALTER TABLE {table} DROP CONSTRAINT {con}",
            f"ALTER TABLE {table} ADD CONSTRAINT {con} {d}",
        )
        for con, d in constraints
    ]
    ddl += [(f"DROP INDEX {schema}.{index}", definition) for index, definition in indexes]
    return ddl


def _to_utc(df: pd.DataFrame) -> pd.DataFrame:
    """Datas com fuso viram UTC sem fuso: o CSV sai bem mais rápido e a sessão usa UTC."""
    df = df.copy()
    for column in df.columns:
        if isinstance(df[column].dtype, pd.DatetimeTZDtype):
            df[column] = df[column].dt.tz_convert("UTC").dt.tz_localize(None)
    return df


def copy_dataframe(conn: psycopg.Connection, table: str, df: pd.DataFrame) -> None:
    """Envia o DataFrame via COPY em CSV, em blocos, sem carregar um CSV gigante na memória."""
    df = _to_utc(df)
    columns = ", ".join(df.columns)
    with (
        conn.cursor() as cur,
        cur.copy(f"COPY {table} ({columns}) FROM STDIN WITH (FORMAT csv)") as copy,
    ):
        for start in range(0, len(df), CHUNK_ROWS):
            buffer = io.StringIO()
            # Campo vazio sem aspas = NULL no formato CSV do Postgres
            df.iloc[start : start + CHUNK_ROWS].to_csv(buffer, index=False, header=False)
            copy.write(buffer.getvalue())


def load_history(data_dir: Path, conninfo: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    tables = [f"{schema}.{name}" for schema, name in LOAD_ORDER]
    with psycopg.connect(conninfo) as conn:
        conn.execute("SET TIME ZONE 'UTC'")
        conn.execute(f"TRUNCATE {', '.join(tables)} CASCADE")
        for schema, name in LOAD_ORDER:
            table = f"{schema}.{name}"
            started = time.perf_counter()
            ddl = _index_ddl(conn, table) if table in BULK_TABLES else []
            for drop, _ in ddl:
                conn.execute(drop)
            df = pd.read_parquet(data_dir / schema / f"{name}.parquet")
            copy_dataframe(conn, table, df)
            for _, create in ddl:
                conn.execute(create)
            counts[table] = len(df)
            logger.info(
                "%s: %s linhas (%.0fs)", table, f"{len(df):,}", time.perf_counter() - started
            )
        conn.execute("ANALYZE")
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Carrega o histórico Parquet no PostgreSQL.")
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    started = time.perf_counter()
    load_history(args.data, get_settings().postgres_conninfo)
    logger.info("Carga concluída em %.0fs.", time.perf_counter() - started)


if __name__ == "__main__":
    main()
