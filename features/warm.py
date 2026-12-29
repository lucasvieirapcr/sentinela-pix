"""Prepara o Redis para o tempo real e confere a paridade com o treino.

    python -m features.warm             cadastro + histórico inteiro (antes do streaming)
    python -m features.warm --ate 2026-10-11   histórico até essa data (usa o 2º semestre), para
                                        o streaming continuar dali com --start-day
    python -m features.warm --paridade  confere, num banco separado do Redis, que as features
                                        em tempo real batem com data/features/features.parquet

Lê os Parquet de data/bank (o mesmo conteúdo das tabelas bank.* do Postgres).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import redis

from common.settings import get_settings
from features.online import OnlineFeatureStore, Tx
from features.spec import FEATURE_COLUMNS

PARITY_DB = 1  # banco separado do Redis: a conferência não mexe no estado de produção


def _load_until(data: Path, until: pd.Timestamp) -> dict[str, pd.DataFrame]:
    """Como `_load_bank`, com o histórico estendido pelo segundo semestre até `until`."""
    tables = _load_bank(data)
    rest = pd.read_parquet(
        data / "graph" / "segundo_semestre.parquet",
        columns=list(tables["transactions"].columns),
        filters=[("ocorrida_em", "<", until)],
    )
    tables["transactions"] = pd.concat([tables["transactions"], rest], ignore_index=True)
    marks = pd.read_parquet(data / "graph" / "marcacoes_ano.parquet")
    tables["marcacoes"] = marks.sort_values("marcada_em").drop_duplicates("conta")
    return tables


def _load_bank(data: Path) -> dict[str, pd.DataFrame]:
    bank = data / "bank"
    names = ("transactions", "accounts", "customers", "devices", "pix_keys")
    tables = {n: pd.read_parquet(bank / f"{n}.parquet") for n in names}
    marks = data / "graph" / "marcacoes.parquet"
    if marks.exists():  # Fase 4: contas marcadas pela detecção de anéis
        tables["marcacoes"] = pd.read_parquet(marks)
    return tables


def warm(client: redis.Redis, tables: dict[str, pd.DataFrame], until=None) -> OnlineFeatureStore:
    store = OnlineFeatureStore(client)
    store.clear()
    static = store.load_static(
        tables["accounts"], tables["customers"], tables["devices"], tables["pix_keys"]
    )
    tx = tables["transactions"]
    if until is not None:
        tx = tx[tx["ocorrida_em"] < until]
    n = store.warm(tx)
    marks = tables.get("marcacoes")
    if marks is not None:
        store.load_ring_marks(marks.set_index("conta")["marcada_em"])
    store.mark_warm(n)
    print(f"Cadastro: {static:,} chaves. Histórico: {n:,} PIX até {tx['ocorrida_em'].max()}.")
    return store


def parity(tables: dict[str, pd.DataFrame], data: Path, cut: str, n: int) -> int:
    url = get_settings().redis_url
    client = redis.Redis.from_url(url, db=PARITY_DB)
    until = pd.Timestamp(cut, tz="America/Sao_Paulo")
    store = warm(client, tables, until)
    tx = tables["transactions"]
    nxt = tx[tx["ocorrida_em"] >= until].sort_values(["ocorrida_em", "id"], kind="stable").head(n)
    started = time.perf_counter()
    rows = []
    for event in nxt.itertuples(index=False):
        item = Tx.from_event(event)
        rows.append({"transaction_id": item.id, **store.compute(item)})
        store.update(item)
    elapsed = time.perf_counter() - started
    online = pd.DataFrame(rows).set_index("transaction_id")
    offline = (
        pd.read_parquet(data / "features" / "features.parquet")
        .set_index("transaction_id")
        .loc[online.index]
    )
    store.clear()

    print(f"\n{n:,} PIX a partir de {cut}, um por vez: {elapsed:.1f} s ({n / elapsed:.0f}/s)")
    print(f"{'feature':<34}{'linhas diferentes':>18}{'maior diferença':>18}")
    bad_total = 0
    for col in FEATURE_COLUMNS:
        if col == "perfil":
            diff = (online[col] != offline[col].astype(str)).to_numpy()
            worst = float(diff.any())
        else:
            a = online[col].to_numpy(dtype=float)
            b = offline[col].to_numpy(dtype=float)
            both_nan = np.isnan(a) & np.isnan(b)
            gap = np.where(both_nan, 0.0, np.abs(a - b))
            diff = ~np.isclose(a, b, rtol=1e-7, atol=1e-7, equal_nan=True)
            worst = float(np.nanmax(np.where(np.isnan(gap), np.inf, gap)))
        bad_total += int(diff.sum())
        print(f"{col:<34}{int(diff.sum()):>18}{worst:>18.2e}")
    print("\nParidade OK" if bad_total == 0 else f"\n{bad_total} valores divergentes")
    return bad_total


def main() -> None:
    parser = argparse.ArgumentParser(description="Aquecimento do Redis e conferência.")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--paridade", action="store_true")
    parser.add_argument("--corte", default="2026-06-01")
    parser.add_argument("--n", type=int, default=20_000)
    parser.add_argument("--ate", help="data final do histórico (AAAA-MM-DD), após 30/06")
    args = parser.parse_args()
    started = time.perf_counter()
    if args.ate:
        until = pd.Timestamp(args.ate, tz="America/Sao_Paulo")
        warm(redis.Redis.from_url(get_settings().redis_url), _load_until(args.data, until), until)
        print(f"Pronto em {time.perf_counter() - started:.0f} s.")
        return
    tables = _load_bank(args.data)
    if args.paridade:
        bad = parity(tables, args.data, args.corte, args.n)
        raise SystemExit(1 if bad else 0)
    warm(redis.Redis.from_url(get_settings().redis_url), tables)
    print(f"Pronto em {time.perf_counter() - started:.0f} s.")


if __name__ == "__main__":
    main()
