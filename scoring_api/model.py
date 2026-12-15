"""Carrega o modelo campeão e pontua um PIX por vez, com as features que mais pesaram."""

from __future__ import annotations

import json
import logging
import math
import tempfile
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np

from features.spec import FEATURE_COLUMNS

logger = logging.getLogger(__name__)


@dataclass
class LoadedModel:
    booster: lgb.Booster
    limiar: float
    versao: str
    origem: str  # "mlflow" ou "local"

    def __post_init__(self) -> None:
        # As features vêm do próprio modelo: a versão 2 usa 24, a 3 (Fase 4) usa 25. O cálculo
        # em tempo real produz todas; cada modelo pega as suas, na ordem do treino.
        self.features: list[str] = self.booster.feature_name()
        unknown = set(self.features) - set(FEATURE_COLUMNS)
        if unknown:
            raise ValueError(f"O modelo espera features que não existem: {sorted(unknown)}")
        # Códigos das categorias na ordem em que o treino viu (salvos dentro do modelo)
        self._perfil_codes = {p: float(i) for i, p in enumerate(self.booster.pandas_categorical[0])}
        self._perfil_idx = self.features.index("perfil")

    def to_row(self, feats: dict) -> np.ndarray:
        row = np.empty((1, len(self.features)), dtype=np.float64)
        for i, name in enumerate(self.features):
            value = feats[name]
            if i == self._perfil_idx:
                row[0, i] = self._perfil_codes.get(value, math.nan)
            else:
                row[0, i] = math.nan if value is None else float(value)
        return row

    def predict(self, row: np.ndarray) -> float:
        # Uma thread: para uma linha só, abrir o pool do OpenMP custa mais do que a predição.
        return float(self.booster.predict(row, num_threads=1)[0])

    def top_contributions(self, row: np.ndarray, feats: dict, n: int) -> list[dict]:
        """As n features que mais empurraram o score (valores SHAP do próprio LightGBM)."""
        contrib = self.booster.predict(row, pred_contrib=True, num_threads=1)[0][:-1]
        order = np.argsort(-np.abs(contrib))[:n]
        out = []
        for i in order:
            value = feats[self.features[i]]
            if isinstance(value, float) and math.isnan(value):
                value = None
            out.append(
                {
                    "feature": self.features[i],
                    "valor": value,
                    "contribuicao": round(float(contrib[i]), 4),
                }
            )
        return out


def _from_dir(folder: Path, versao: str | None, origem: str) -> LoadedModel:
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    booster = lgb.Booster(model_file=str(folder / "modelo.txt"))
    return LoadedModel(
        booster=booster,
        limiar=float(meta["limiar"]),
        versao=versao or str(meta.get("versao_mlflow") or meta["treinado_em"]),
        origem=origem,
    )


def load_model(cfg: dict, tracking_uri: str) -> LoadedModel:
    """Tenta o alias do MLflow; se não der, usa a pasta local (com aviso)."""
    local = Path(cfg["pasta_local"])
    if tracking_uri:
        try:
            import mlflow
            from mlflow import MlflowClient

            # Os artefatos são servidos pelo próprio servidor (mlflow-artifacts:/...), e o
            # download usa o endereço global, não só o do cliente.
            mlflow.set_tracking_uri(tracking_uri)
            client = MlflowClient(tracking_uri=tracking_uri)
            mv = client.get_model_version_by_alias(cfg["registrado"], cfg["alias"])
            target = Path(tempfile.mkdtemp(prefix="sentinela-modelo-"))
            for name in ("modelo.txt", "meta.json"):
                client.download_artifacts(mv.run_id, name, str(target))
            model = _from_dir(target, str(mv.version), "mlflow")
            logger.info(
                "Modelo %s@%s (versão %s) carregado do MLflow",
                cfg["registrado"],
                cfg["alias"],
                mv.version,
            )
            return model
        except Exception as exc:  # MLflow fora do ar não pode derrubar o score
            logger.warning("MLflow indisponível (%s); usando %s", exc, local)
    return _from_dir(local, None, "local")
