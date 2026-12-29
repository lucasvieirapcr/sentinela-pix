"""Treina o LightGBM, escolhe o limiar pelo custo e registra tudo no MLflow.

Uso: python -m model.train [--sem-mlflow]
Saídas: data/model/modelo.txt, data/model/meta.json e data/model/predicoes.parquet.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import warnings
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from features.spec import CATEGORICAL_COLUMNS, FEATURE_COLUMNS
from model.dataset import Split, load_config, load_dataset, temporal_split
from model.metrics import alert_metrics, best_threshold, cost_curve, pr_auc

MODEL_DIR = Path("data/model")


def to_matrix(df: pd.DataFrame) -> pd.DataFrame:
    x = df[FEATURE_COLUMNS].copy()
    for col in CATEGORICAL_COLUMNS:
        x[col] = x[col].astype("category")
    return x


def train_model(train: pd.DataFrame, valid: pd.DataFrame, cfg: dict[str, Any]) -> lgb.Booster:
    params = dict(cfg["lightgbm"])
    rounds = params.pop("num_boost_round")
    patience = params.pop("early_stopping_rounds")
    # deterministic só vale com force_col_wise (ou row_wise): sem isso, o resultado muda
    # entre execuções.
    params.update(
        seed=cfg["seed"], deterministic=True, force_col_wise=True, metric="average_precision"
    )
    dtrain = lgb.Dataset(
        to_matrix(train), label=train["y"], categorical_feature=CATEGORICAL_COLUMNS
    )
    dvalid = lgb.Dataset(to_matrix(valid), label=valid["y"], reference=dtrain)
    return lgb.train(
        params,
        dtrain,
        num_boost_round=rounds,
        valid_sets=[dvalid],
        valid_names=["validacao"],
        callbacks=[lgb.early_stopping(patience, verbose=False), lgb.log_evaluation(0)],
    )


def log_to_mlflow(
    model_path: Path, meta: dict[str, Any], cfg: dict[str, Any], alias: str
) -> str | None:
    """Registra parâmetros, métricas e o modelo. Devolve a versão registrada ou None."""
    from common.settings import get_settings

    uri = get_settings().mlflow_tracking_uri
    if not uri:
        print("MLFLOW_TRACKING_URI vazio: treino não registrado no MLflow.")
        return None
    # O MLflow imprime um emoji ao fechar o run, e o terminal do Windows (cp1252) dá erro.
    os.environ.setdefault("MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT", "true")
    import mlflow
    from mlflow import MlflowClient

    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(cfg["mlflow"]["experimento"])
    with mlflow.start_run(run_name=f"lightgbm-{meta['treinado_em']}") as run:
        mlflow.log_params({f"lgb_{k}": v for k, v in cfg["lightgbm"].items()})
        mlflow.log_params(
            {"seed": cfg["seed"], **{f"split_{k}": v for k, v in cfg["split"].items()}}
        )
        mlflow.log_param("custo_falso_positivo", cfg["custo"]["atrito_por_falso_positivo"])
        mlflow.log_metrics({f"validacao_{k}": v for k, v in meta["validacao"].items()})
        mlflow.log_metrics({"limiar": meta["limiar"], "melhor_iteracao": meta["melhor_iteracao"]})
        mlflow.log_artifact(str(model_path))
        mlflow.log_artifact(str(model_path.parent / "meta.json"))
        booster = lgb.Booster(model_file=str(model_path))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            info = mlflow.lightgbm.log_model(
                booster,
                artifact_path="modelo",
                registered_model_name=cfg["mlflow"]["modelo_registrado"],
                # Declarar a dependência evita a inferência automática, que é lenta.
                pip_requirements=[f"lightgbm=={lgb.__version__}"],
            )
        version = str(info.registered_model_version)
        MlflowClient().set_registered_model_alias(
            cfg["mlflow"]["modelo_registrado"], alias, version
        )
        print(f"MLflow: run {run.info.run_id}, modelo versão {version} com alias '{alias}'")
        return version


def cfg_alias() -> str:
    return load_config()["mlflow"]["alias"]


def print_split(split: Split) -> None:
    print(
        "Treino {:,} ({} fraudes) | validação {:,} ({}) | teste {:,} ({})".format(
            len(split.treino),
            split.treino["y"].sum(),
            len(split.validacao),
            split.validacao["y"].sum(),
            len(split.teste),
            split.teste["y"].sum(),
        )
    )


def fit_and_save(
    split: Split, cfg: dict[str, Any], model_dir: Path, alias: str, registrar: bool = True
) -> dict[str, Any]:
    """Treina, escolhe o limiar na validação, grava em `model_dir` e registra no MLflow."""
    started = time.perf_counter()
    model = train_model(split.treino, split.validacao, cfg)
    val_score = model.predict(to_matrix(split.validacao), num_iteration=model.best_iteration)
    test_score = model.predict(to_matrix(split.teste), num_iteration=model.best_iteration)

    # O limiar sai da validação. O teste só é usado para medir, nunca para escolher.
    cost_fp = cfg["custo"]["atrito_por_falso_positivo"]
    curve = cost_curve(split.validacao["y"], val_score, split.validacao["prejuizo"], cost_fp)
    threshold = best_threshold(curve)
    val_metrics = alert_metrics(
        split.validacao["y"], val_score >= threshold, split.validacao["prejuizo"]
    )
    val_metrics["pr_auc"] = pr_auc(split.validacao["y"], val_score)

    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "modelo.txt"
    model.save_model(str(model_path), num_iteration=model.best_iteration)
    meta = {
        "treinado_em": time.strftime("%Y%m%d-%H%M%S"),
        "melhor_iteracao": model.best_iteration,
        "limiar": threshold,
        "custo_falso_positivo": cost_fp,
        "features": FEATURE_COLUMNS,
        "validacao": {k: round(float(v), 6) for k, v in val_metrics.items()},
    }
    (model_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), "utf-8")
    pd.concat(
        [
            pd.DataFrame(
                {
                    "transaction_id": split.validacao["transaction_id"],
                    "conjunto": "validacao",
                    "score": val_score,
                }
            ),
            pd.DataFrame(
                {
                    "transaction_id": split.teste["transaction_id"],
                    "conjunto": "teste",
                    "score": test_score,
                }
            ),
        ]
    ).to_parquet(model_dir / "predicoes.parquet", index=False)

    print(
        f"Melhor iteração {model.best_iteration}, PR-AUC validação {val_metrics['pr_auc']:.3f}, "
        f"limiar {threshold:.4f} (custo de R$ {cost_fp:.0f} por falso positivo)"
    )
    if registrar:
        try:
            meta["versao_mlflow"] = log_to_mlflow(model_path, meta, cfg, alias)
        except Exception as exc:  # o treino vale mesmo se o MLflow estiver fora do ar
            print(f"Aviso: não consegui registrar no MLflow ({exc.__class__.__name__}: {exc}).")
        (model_dir / "meta.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), "utf-8"
        )
    print(f"Pronto em {time.perf_counter() - started:.0f} s.")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Treina o modelo de risco.")
    parser.add_argument("--sem-mlflow", action="store_true", help="não registra no MLflow")
    parser.add_argument(
        "--desafiante",
        action="store_true",
        help="grava em data/model/desafiante e registra com o alias 'desafiante', sem mexer "
        "no campeão (a troca é uma decisão separada)",
    )
    args = parser.parse_args()
    model_dir = MODEL_DIR / "desafiante" if args.desafiante else MODEL_DIR
    alias = "desafiante" if args.desafiante else cfg_alias()
    cfg = load_config()
    split = temporal_split(load_dataset(), cfg)
    print_split(split)
    fit_and_save(split, cfg, model_dir, alias, registrar=not args.sem_mlflow)


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
