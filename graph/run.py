"""Roda a detecção de anéis no histórico e publica o resultado.

Saídas:
- data/graph/marcacoes.parquet   conta, anel, camada e instante da marcação (usado no treino)
- risk.rings e risk.ring_accounts no Postgres
- hash `sp:anel` no Redis (feature destino_em_anel em tempo real)

Uso: python -m graph.run [--sem-banco] [--sem-redis]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd
import psycopg
import redis

from common.settings import get_settings
from features.online import OnlineFeatureStore
from graph.detect import load_config, run_period

OUT = Path("data/graph")
SQL_PATH = Path("infra/postgres/init/004_rings.sql")


def rings_table(marks: pd.DataFrame) -> pd.DataFrame:
    info = marks.attrs.get("aneis", {})
    rows = []
    for ring_id, group in marks.groupby("ring_id"):
        meta = info.get(ring_id, {})
        metricas = {
            k: meta[k]
            for k in (
                "pagadores_novos",
                "valor_recebido",
                "frac_repasse",
                "idade_mediana_dias",
                "conta_central",
            )
            if k in meta
        }
        metricas["contas_primeira_camada"] = int((group["camada"] == 1).sum())
        metricas["contas_agregadoras"] = int((group["camada"] == 2).sum())
        if "ultimo_dia" in meta:
            metricas["ultimo_dia_detectado"] = meta["ultimo_dia"].date().isoformat()
        rows.append(
            {
                "ring_id": ring_id,
                "contas": sorted(group["conta"]),
                "detectado_em": group["marcada_em"].min(),
                "metricas": metricas,
            }
        )
    return pd.DataFrame(rows)


def save_to_postgres(rings: pd.DataFrame, marks: pd.DataFrame) -> None:
    with psycopg.connect(get_settings().postgres_conninfo) as conn:
        conn.execute(SQL_PATH.read_text(encoding="utf-8"))
        # A detecção é refeita do zero a cada execução: o resultado substitui o anterior.
        conn.execute("TRUNCATE risk.ring_accounts, risk.rings")
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO risk.rings (ring_id, contas, detectado_em, metricas) "
                "VALUES (%s, %s, %s, %s)",
                [
                    (r.ring_id, r.contas, r.detectado_em, json.dumps(r.metricas))
                    for r in rings.itertuples()
                ],
            )
            cur.executemany(
                "INSERT INTO risk.ring_accounts (conta, ring_id, camada, marcada_em) "
                "VALUES (%s, %s, %s, %s)",
                list(marks[["conta", "ring_id", "camada", "marcada_em"]].itertuples(index=False)),
            )
        conn.commit()


def run(data: Path = Path("data"), banco: bool = True, redis_: bool = True) -> pd.DataFrame:
    """Detecção no histórico inteiro, gravada no Parquet, no banco e no Redis."""
    started = time.perf_counter()
    tx = pd.read_parquet(data / "bank" / "transactions.parquet")
    accounts = pd.read_parquet(data / "bank" / "accounts.parquet")
    first = (tx["ocorrida_em"].min() + pd.Timedelta(days=load_config()["janela_dias"])).date()
    last = (tx["ocorrida_em"].max() + pd.Timedelta(days=1)).date()
    marks = run_period(tx, accounts, str(first), str(last))
    rings = rings_table(marks)

    OUT.mkdir(parents=True, exist_ok=True)
    # O pandas grava `attrs` no Parquet como JSON; os detalhes dos anéis vão para o banco.
    to_save = marks.copy()
    to_save.attrs = {}
    to_save.to_parquet(OUT / "marcacoes.parquet", index=False)
    print(
        f"{len(rings)} anéis e {len(marks)} contas marcadas entre {first} e {last} "
        f"-> {OUT / 'marcacoes.parquet'}"
    )
    if banco:
        save_to_postgres(rings, marks)
        print("Gravado em risk.rings e risk.ring_accounts.")
    if redis_:
        store = OnlineFeatureStore(redis.Redis.from_url(get_settings().redis_url))
        n = store.load_ring_marks(marks.set_index("conta")["marcada_em"])
        print(f"{n} contas publicadas no Redis (sp:anel).")
    print(f"Pronto em {time.perf_counter() - started:.0f} s.")
    return marks


def main() -> None:
    parser = argparse.ArgumentParser(description="Detecção de anéis no histórico.")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--sem-banco", action="store_true")
    parser.add_argument("--sem-redis", action="store_true")
    args = parser.parse_args()
    run(args.data, banco=not args.sem_banco, redis_=not args.sem_redis)


if __name__ == "__main__":
    main()
