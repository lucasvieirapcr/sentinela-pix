"""Junta features e gabarito e separa os períodos de treino, validação e teste."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

CONFIG_PATH = Path("model/config.yaml")
TZ = "America/Sao_Paulo"
# O repasse entre laranjas é fraude, mas o dinheiro já saiu da vítima no PIX anterior.
# Para não contar o mesmo prejuízo duas vezes, só os PIX das vítimas têm prejuízo.
SEM_PREJUIZO = {"anel_laranja_repasse"}


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    with path.open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_dataset(data_dir: Path = Path("data")) -> pd.DataFrame:
    feats = pd.read_parquet(data_dir / "features" / "features.parquet")
    truth = pd.read_parquet(data_dir / "sim" / "ground_truth.parquet")
    df = feats.merge(truth, on="transaction_id", how="left", validate="one_to_one")
    return apply_analyst_labels(add_labels(df), data_dir / "labels" / "analista.parquet")


def apply_analyst_labels(df: pd.DataFrame, path: Path) -> pd.DataFrame:
    """Fase 5: onde um analista decidiu o caso, vale a decisão dele, não o gabarito.

    Na vida real o rótulo vem assim (analista, contestação do cliente), não de um gabarito.
    O gabarito continua valendo para o resto, como os rótulos que chegam depois.
    """
    if not path.exists():
        return df
    labels = pd.read_parquet(path).set_index("transaction_id")["rotulo"]
    hit = df["transaction_id"].isin(labels.index)
    if hit.any():
        df = df.copy()
        df.loc[hit, "y"] = df.loc[hit, "transaction_id"].map(labels).astype("int8")
    df.attrs["rotulos_analista"] = int(hit.sum())
    return df


def add_labels(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["is_fraud"] = df["is_fraud"].fillna(False).astype(bool)
    df["y"] = df["is_fraud"].astype("int8")
    victim = df["is_fraud"] & ~df["fraud_type"].isin(SEM_PREJUIZO)
    df["prejuizo"] = df["valor"].where(victim, 0.0)
    return df


@dataclass(frozen=True)
class Split:
    treino: pd.DataFrame
    validacao: pd.DataFrame
    teste: pd.DataFrame


def temporal_split(df: pd.DataFrame, cfg: dict[str, Any]) -> Split:
    """Corta por data, sem embaralhar. Janeiro fica de fora (aquecimento do histórico)."""
    s = cfg["split"]
    start, train_end, val_end = (pd.Timestamp(s[k], tz=TZ) for k in s)
    t = df["ocorrida_em"]
    return Split(
        treino=df[(t >= start) & (t < train_end)],
        validacao=df[(t >= train_end) & (t < val_end)],
        teste=df[t >= val_end],
    )
