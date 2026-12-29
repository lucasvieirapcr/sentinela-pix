"""Retreina o desafiante com a janela que já inclui a tática nova e compara com o campeão.

Não promove nada: o desafiante vai para o modo sombra, e a troca continua sendo `make promote`.

Uso: python -m drift.retrain [--sem-treino] [--sem-mlflow] [--sem-banco]
Saídas: data/model/desafiante, docs/fase6_desafiante.md e evals.results.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from drift.features_year import OUT as FEATURES_H2
from drift.scores import labeled_transactions, score_frame
from evals.model_report import brl, inteiro, num, pct, save_results
from features.spec import FEATURE_COLUMNS
from model.dataset import TZ, Split, load_config, load_dataset, temporal_split
from model.metrics import alert_metrics, pr_auc
from model.train import MODEL_DIR, fit_and_save, print_split
from scoring_api.model import LoadedModel, _from_dir

DOC = Path("docs/fase6_desafiante.md")
COLUMNS = ["transaction_id", "ocorrida_em", *FEATURE_COLUMNS, "y", "prejuizo", "fraud_type"]


def load_window(since: pd.Timestamp) -> pd.DataFrame:
    """Fim do primeiro semestre + segundo semestre, com rótulos."""
    first = load_dataset()
    first = first.loc[first["ocorrida_em"] >= since, COLUMNS]
    second = pd.read_parquet(FEATURES_H2).merge(
        labeled_transactions()[["transaction_id", "y", "prejuizo", "fraud_type"]],
        on="transaction_id",
        validate="one_to_one",
    )
    profiles = sorted(set(first["perfil"].cat.categories) | set(second["perfil"].cat.categories))
    for part in (first, second):
        part["perfil"] = part["perfil"].cat.set_categories(profiles)
    return pd.concat([first, second[COLUMNS]], ignore_index=True)


def measure(model: LoadedModel, test: pd.DataFrame, cost_fp: float) -> dict[str, float]:
    score = score_frame(model, test)
    out = alert_metrics(test["y"], score >= model.limiar, test["prejuizo"])
    out["pr_auc"] = pr_auc(test["y"], score)
    out["custo_total"] = out["prejuizo_perdido"] + out["falsos_positivos"] * cost_fp
    return out


def worst_customer(champ: LoadedModel, chall: LoadedModel, test: pd.DataFrame) -> dict[str, float]:
    """Cliente que concentra a maior perda do desafiante. Um golpe só pode decidir a comparação."""
    fraud = test[test["prejuizo"] > 0].copy()
    fraud["campeao"], fraud["desafiante"] = (score_frame(m, fraud) for m in (champ, chall))
    ids = labeled_transactions(extra=["conta_origem"]).set_index("transaction_id")["conta_origem"]
    fraud["conta"] = fraud["transaction_id"].map(ids)
    missed = fraud[fraud["desafiante"] < chall.limiar]
    account = missed.groupby("conta")["prejuizo"].sum().idxmax()
    group = missed[missed["conta"] == account]
    all_group = fraud[fraud["conta"] == account]
    return {
        "pix": len(group),
        "perda_desafiante": group["prejuizo"].sum(),
        "perda_campeao": all_group.loc[all_group["campeao"] < champ.limiar, "prejuizo"].sum(),
        "score_campeao": group["campeao"].min(),
        "score_desafiante": group["desafiante"].max(),
        "primeiro": group["ocorrida_em"].min(),
        "ultimo": group["ocorrida_em"].max(),
    }


def report(
    champ: LoadedModel, chall: LoadedModel, a: dict, b: dict, w: dict, test: pd.DataFrame
) -> str:
    rows = [
        ("PR-AUC", "pr_auc", num),
        ("Alertas", "alertas", inteiro),
        ("Precisão", "precisao", pct),
        ("Recall (qtd)", "recall_qtd", pct),
        ("Recall (R$)", "recall_valor", pct),
        ("Falsos positivos", "falsos_positivos", inteiro),
        ("Prejuízo que passou", "prejuizo_perdido", brl),
        ("Custo total", "custo_total", brl),
    ]
    first, last = test["ocorrida_em"].min(), test["ocorrida_em"].max()
    lines = [
        "# Fase 6: desafiante retreinado depois da deriva",
        "",
        "Gerado por `make retrain`. O desafiante aprende com abril a agosto, escolhe o limiar em "
        "setembro e é medido em um período que nenhum dos dois modelos viu.",
        "",
        f"Teste: {first:%d/%m/%Y} a {last:%d/%m/%Y}, {inteiro(len(test))} PIX, "
        f"{inteiro(test['y'].sum())} fraudes.",
        "",
        f"| | Campeão (v{champ.versao}) | Desafiante (v{chall.versao}) |",
        "|---|---:|---:|",
        f"| Limiar | {num(champ.limiar, 4)} | {num(chall.limiar, 4)} |",
        *(f"| {label} | {fmt(a[key])} | {fmt(b[key])} |" for label, key, fmt in rows),
        "",
        "Custo total = prejuízo que passou + falsos positivos × R$ 15. A troca do campeão continua "
        "sendo uma decisão de uma pessoa (`make promote`).",
        "",
        "## Onde o desafiante mais perde",
        "",
        f"Um único cliente concentra {brl(w['perda_desafiante'])} do prejuízo que o desafiante "
        f"deixou passar: {w['pix']} PIX entre {w['primeiro']:%d/%m/%Y %H:%M} e "
        f"{w['ultimo']:%d/%m/%Y %H:%M}. O campeão deu score de pelo menos "
        f"{num(w['score_campeao'], 2)} a todos; o desafiante, praticamente "
        "zero.",
        "",
        "| Custo total | Campeão | Desafiante |",
        "|---|---:|---:|",
        f"| Com esse cliente | {brl(a['custo_total'])} | {brl(b['custo_total'])} |",
        f"| Sem esse cliente | {brl(a['custo_total'] - w['perda_campeao'])} | "
        f"{brl(b['custo_total'] - w['perda_desafiante'])} |",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Retreino depois da deriva.")
    parser.add_argument("--sem-mlflow", action="store_true")
    parser.add_argument("--sem-banco", action="store_true")
    parser.add_argument("--sem-treino", action="store_true", help="só refaz a comparação")
    args = parser.parse_args()
    cfg = load_config()
    cfg["split"] = cfg["split_pos_deriva"]
    split = temporal_split(load_window(pd.Timestamp(cfg["split"]["aquecimento_ate"], tz=TZ)), cfg)
    test_start = pd.Timestamp(cfg["teste_pos_deriva_desde"], tz=TZ)
    test = split.teste[split.teste["ocorrida_em"] >= test_start]
    split = Split(split.treino, split.validacao, test)
    print_split(split)

    champ = _from_dir(MODEL_DIR, None, "local")
    if not args.sem_treino:
        folder = MODEL_DIR / "desafiante"
        fit_and_save(split, cfg, folder, "desafiante", registrar=not args.sem_mlflow)
    chall = _from_dir(MODEL_DIR / "desafiante", None, "local")

    cost_fp = cfg["custo"]["atrito_por_falso_positivo"]
    a, b = (measure(m, split.teste, cost_fp) for m in (champ, chall))
    text = report(champ, chall, a, b, worst_customer(champ, chall, split.teste), split.teste)
    DOC.write_text(text, encoding="utf-8")
    print(text)
    if not args.sem_banco:
        for model, result in ((champ, a), (chall, b)):
            save_results([("pos_deriva", k, v) for k, v in result.items()], model.versao)


if __name__ == "__main__":
    main()
