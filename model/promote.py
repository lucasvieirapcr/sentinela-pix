"""Promove o desafiante a campeão: troca o alias no MLflow e a cópia local.

O campeão anterior fica em data/model/anterior, para voltar atrás com --reverter.
Uso: python -m model.promote [--reverter]
"""

from __future__ import annotations

import argparse
import json
import shutil

from model.dataset import load_config
from model.train import MODEL_DIR

FILES = ("modelo.txt", "meta.json", "predicoes.parquet")


def _copy(src, dst) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        shutil.copy2(src / name, dst / name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Troca o modelo campeão.")
    parser.add_argument("--reverter", action="store_true", help="volta o campeão anterior")
    args = parser.parse_args()

    source = MODEL_DIR / ("anterior" if args.reverter else "desafiante")
    meta = json.loads((source / "meta.json").read_text("utf-8"))
    version = meta.get("versao_mlflow")
    if not args.reverter:
        _copy(MODEL_DIR, MODEL_DIR / "anterior")
    _copy(source, MODEL_DIR)

    cfg = load_config()["mlflow"]
    if version:
        import mlflow
        from mlflow import MlflowClient

        from common.settings import get_settings

        mlflow.set_tracking_uri(get_settings().mlflow_tracking_uri)
        MlflowClient().set_registered_model_alias(cfg["modelo_registrado"], cfg["alias"], version)
    print(
        f"Campeão agora: versão {version or meta['treinado_em']} "
        f"({len(meta['features'])} features). Reinicie a API e o consumidor para carregar."
    )


if __name__ == "__main__":
    main()
