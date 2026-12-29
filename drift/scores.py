"""Pontua o segundo semestre com um modelo e junta o gabarito (que só serve para avaliar)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from drift.features_year import OUT as FEATURES_H2
from model.dataset import add_labels
from scoring_api.model import LoadedModel

SEMESTER = Path("data/graph/segundo_semestre.parquet")
BATCH = 400_000


def score_frame(model: LoadedModel, feats: pd.DataFrame) -> np.ndarray:
    """Score em lote com as features e os códigos de categoria do próprio modelo."""
    x = feats[model.features].copy()
    x["perfil"] = pd.Categorical(
        x["perfil"].astype(str), categories=model.booster.pandas_categorical[0]
    )
    return model.booster.predict(x)


def score_file(model: LoadedModel, path: Path = FEATURES_H2) -> pd.Series:
    """Score de todo o arquivo de features, em pedaços para não estourar a memória."""
    parts = []
    columns = ["transaction_id", *model.features]
    for batch in pq.ParquetFile(path).iter_batches(batch_size=BATCH, columns=columns):
        frame = batch.to_pandas()
        parts.append(pd.Series(score_frame(model, frame), index=frame["transaction_id"]))
    return pd.concat(parts)


def labeled_transactions(path: Path = SEMESTER, extra: Sequence[str] = ()) -> pd.DataFrame:
    """PIX do semestre com `y` e `prejuizo`, no mesmo critério do treino."""
    cols = ["id", "ocorrida_em", "valor", "is_fraud", "fraud_type", *extra]
    df = pd.read_parquet(path, columns=cols).rename(columns={"id": "transaction_id"})
    return add_labels(df)
