"""Geração do histórico em lote: mundo + `history_days` dias de transações, salvos em Parquet.

Uso: python -m simulator.batch [--config simulator/config.yaml] [--out data]
"""

from __future__ import annotations

import argparse
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from simulator.config import DEFAULT_CONFIG_PATH, SimulatorConfig, load_config
from simulator.generator import iter_transactions
from simulator.schema import split_labels
from simulator.world import World, build_world

logger = logging.getLogger(__name__)
DEFAULT_OUTPUT_DIR = Path("data")


@dataclass
class HistoryTables:
    """Tabelas do banco (bank.*) e do gabarito (sim.*), na ordem de carga."""

    bank: dict[str, pd.DataFrame]
    sim: dict[str, pd.DataFrame]


def generate_history(config: SimulatorConfig, world: World | None = None) -> HistoryTables:
    world = world or build_world(config)
    blocks = list(iter_transactions(world, 0, config.history_days))
    all_rows = pd.concat(blocks, ignore_index=True)
    transactions, ground_truth = split_labels(all_rows)

    devices = world.devices_table()
    last_use = transactions.groupby("device_id")["ocorrida_em"].max()
    devices["ultimo_uso"] = devices["id"].map(last_use)

    return HistoryTables(
        bank={
            "customers": world.customers_table(),
            "accounts": world.accounts_table(),
            "devices": devices,
            "pix_keys": world.pix_keys_table(),
            "transactions": transactions,
        },
        sim={
            "ground_truth": ground_truth,
            "ring_accounts": world.ring_accounts_table(),
        },
    )


def save_history(tables: HistoryTables, output_dir: Path) -> None:
    for schema, group in (("bank", tables.bank), ("sim", tables.sim)):
        folder = output_dir / schema
        folder.mkdir(parents=True, exist_ok=True)
        for name, df in group.items():
            df.to_parquet(folder / f"{name}.parquet", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Gera o histórico sintético em Parquet.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    started = time.perf_counter()
    config = load_config(args.config)
    tables = generate_history(config)
    save_history(tables, args.out)

    tx = tables.bank["transactions"]
    gt = tables.sim["ground_truth"]
    logger.info(
        "Histórico gerado em %.0fs: %s clientes, %s transações (%s a %s), %.3f%% fraudes. Em: %s",
        time.perf_counter() - started,
        f"{len(tables.bank['customers']):,}",
        f"{len(tx):,}",
        tx["ocorrida_em"].min().date(),
        tx["ocorrida_em"].max().date(),
        100 * gt["is_fraud"].mean(),
        args.out.resolve(),
    )


if __name__ == "__main__":
    main()
