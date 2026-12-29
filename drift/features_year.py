"""Features do segundo semestre, com a mesma função usada no treino (features/historical.py).

O ano inteiro são 6,6 milhões de PIX, e calcular tudo de uma vez não cabe na memória de um
notebook. O cálculo é feito em partes:
- as features do pagador dependem só dos PIX da mesma conta de origem;
- as da conta destino dependem só dos PIX recebidos por ela.
Então cada parte leva todas as linhas de um grupo de contas, e o resultado é igual ao do
cálculo inteiro. A segunda quinzena de junho é recalculada e comparada com o arquivo do treino.

Uso: python -m drift.features_year
Saída: data/drift/features_h2.parquet
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from features.historical import build_features
from features.spec import CATEGORICAL_COLUMNS, FEATURE_COLUMNS

DATA = Path("data")
OUT = DATA / "drift" / "features_h2.parquet"
N_PARTS = 6
# Junho já tem features do treino: recalcular aqui serve de conferência.
PARITY_START = pd.Timestamp("2026-06-15", tz="America/Sao_Paulo")
DEST_FEATURES = [
    "n_recebidos_destino_24h",
    "valor_recebido_destino_24h",
    "remetentes_distintos_destino_24h",
]
ORIGIN_FEATURES = [c for c in FEATURE_COLUMNS if c not in DEST_FEATURES]


def _column(name: str, data: Path) -> pd.Series:
    """Uma coluna do ano inteiro (histórico + segundo semestre)."""
    files = (data / "bank" / "transactions.parquet", data / "graph" / "segundo_semestre.parquet")
    return pd.concat([pd.read_parquet(f, columns=[name])[name] for f in files], ignore_index=True)


def _codes(values: pd.Series, index: pd.Index) -> np.ndarray:
    codes = index.get_indexer(values)
    if (codes < 0).any():
        raise ValueError("PIX com conta, chave ou dispositivo fora do cadastro")
    return codes.astype(np.int32)


def load_year(data: Path = DATA) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], np.ndarray]:
    """PIX do ano com códigos inteiros no lugar dos textos, o cadastro no mesmo código e os ids."""
    bank = data / "bank"
    accounts = pd.read_parquet(bank / "accounts.parquet")
    customers = pd.read_parquet(bank / "customers.parquet")
    devices = pd.read_parquet(bank / "devices.parquet")
    keys = pd.read_parquet(bank / "pix_keys.parquet")
    marks = pd.read_parquet(data / "graph" / "marcacoes_ano.parquet")

    acc_index, dev_index, key_index = (
        pd.Index(accounts["id"]),
        pd.Index(devices["id"]),
        pd.Index(keys["chave"]),
    )
    tx = pd.DataFrame({"ocorrida_em": _column("ocorrida_em", data)})
    tx["valor"] = _column("valor", data)
    tx["conta_origem"] = _codes(_column("conta_origem", data), acc_index)
    tx["conta_destino"] = _codes(_column("conta_destino", data), acc_index)
    tx["chave_destino"] = _codes(_column("chave_destino", data), key_index)
    tx["device_id"] = _codes(_column("device_id", data), dev_index)
    ids = _column("id", data)
    # A ordem (instante, id) é a do treino; o número da linha passa a ser o id do PIX.
    order = pd.DataFrame({"t": tx["ocorrida_em"], "id": ids}).sort_values(["t", "id"]).index
    tx = tx.loc[order].reset_index(drop=True)
    tx["id"] = np.arange(len(tx), dtype=np.int64)
    ids = ids.loc[order].to_numpy()

    marks["conta"] = _codes(marks["conta"], acc_index)
    tables = {
        "accounts": accounts.assign(id=np.arange(len(accounts))),
        "customers": customers,
        "devices": devices.assign(id=np.arange(len(devices))),
        "pix_keys": keys.assign(chave=np.arange(len(keys))),
        "marks": marks,
    }
    return tx, tables, ids


def compute(tx: pd.DataFrame, tables: dict[str, pd.DataFrame], keep: np.ndarray) -> pd.DataFrame:
    """Features das linhas `keep`; o histórico anterior entra no cálculo das janelas."""
    position = np.full(len(tx), -1, dtype=np.int64)
    position[keep] = np.arange(int(keep.sum()))
    ring_marks = tables["marks"].groupby("conta")["marcada_em"].min()
    out: dict[str, np.ndarray] = {}
    profiles = sorted(tables["customers"]["perfil"].unique())
    for side, columns in (("conta_origem", ORIGIN_FEATURES), ("conta_destino", DEST_FEATURES)):
        part_of = tx[side].to_numpy() % N_PARTS
        for part in range(N_PARTS):
            feats = build_features(
                tx[part_of == part],
                tables["accounts"],
                tables["customers"],
                tables["devices"],
                tables["pix_keys"],
                ring_marks,
            )
            target = position[feats["transaction_id"].to_numpy()]
            hit = target >= 0
            for col in columns:
                values = feats[col]
                if col in CATEGORICAL_COLUMNS:
                    values = pd.Series(pd.Categorical(values, categories=profiles).codes)
                array = values.to_numpy()
                if col not in out:
                    out[col] = np.empty(int(keep.sum()), dtype=array.dtype)
                out[col][target[hit]] = array[hit]
            del feats
    out["perfil"] = pd.Categorical.from_codes(out["perfil"], categories=profiles)
    return pd.DataFrame({c: out[c] for c in FEATURE_COLUMNS})


def parity(ours: pd.DataFrame) -> int:
    """Compara os PIX de junho calculados aqui com o arquivo usado no treino."""
    ref = pd.read_parquet(
        DATA / "features" / "features.parquet", filters=[("ocorrida_em", ">=", PARITY_START)]
    ).set_index("transaction_id")
    ours = ours.set_index("transaction_id").loc[ref.index]
    bad = 0
    for col in FEATURE_COLUMNS:
        if col in CATEGORICAL_COLUMNS:
            diff = ours[col].astype(str).to_numpy() != ref[col].astype(str).to_numpy()
        else:
            a, b = ours[col].to_numpy(dtype=float), ref[col].to_numpy(dtype=float)
            diff = ~np.isclose(a, b, rtol=1e-7, atol=1e-7, equal_nan=True)
        if diff.any():
            print(f"  {col}: {int(diff.sum())} linhas diferentes")
        bad += int(diff.sum())
    print(f"Paridade em {len(ours):,} PIX de junho, {len(FEATURE_COLUMNS)} features: {bad} erros")
    return bad


def main() -> None:
    started = time.perf_counter()
    if not (DATA / "graph" / "segundo_semestre.parquet").exists():
        raise SystemExit("Falta o segundo semestre: rode `make graph-eval` antes.")
    tx, tables, ids = load_year()
    print(f"{len(tx):,} PIX no ano ({time.perf_counter() - started:.0f} s)", flush=True)
    keep = (tx["ocorrida_em"] >= PARITY_START).to_numpy()
    feats = compute(tx, tables, keep)
    feats.insert(0, "transaction_id", ids[keep])
    feats.insert(1, "ocorrida_em", tx.loc[keep, "ocorrida_em"].reset_index(drop=True))
    del tx
    history_end = pd.read_parquet(DATA / "features" / "features.parquet", columns=["ocorrida_em"])[
        "ocorrida_em"
    ].max()
    if parity(feats[feats["ocorrida_em"] <= history_end]):
        raise SystemExit("As features não batem com as do treino: nada foi gravado.")
    feats = feats[feats["ocorrida_em"] > history_end]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    feats.to_parquet(OUT, index=False)
    print(f"{len(feats):,} linhas em {time.perf_counter() - started:.0f} s -> {OUT}")


if __name__ == "__main__":
    main()
