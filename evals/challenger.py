"""Compara o modelo campeão com o desafiante no mesmo conjunto de teste.

Cada modelo usa o próprio limiar (escolhido na validação). O resultado vai para
docs/fase4_desafiante.md; a troca do alias `campeao` é uma decisão separada (make promote).

Uso: python -m evals.challenger
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from model.dataset import load_config, load_dataset, temporal_split
from model.metrics import alert_metrics, pr_auc
from model.train import MODEL_DIR

DOC = Path("docs/fase4_desafiante.md")
RING_TYPES = ("anel_laranja", "anel_laranja_repasse")


def load(model_dir: Path) -> tuple[dict, pd.Series]:
    meta = json.loads((model_dir / "meta.json").read_text("utf-8"))
    preds = pd.read_parquet(model_dir / "predicoes.parquet")
    test = preds[preds["conjunto"] == "teste"].set_index("transaction_id")["score"]
    return meta, test


def summarize(test: pd.DataFrame, score: pd.Series, threshold: float) -> dict[str, float]:
    s = score.reindex(test["transaction_id"]).to_numpy()
    alert = s >= threshold
    out = alert_metrics(test["y"], alert, test["prejuizo"])
    out["pr_auc"] = pr_auc(test["y"], s)
    ring = test["fraud_type"].isin(RING_TYPES).to_numpy()
    out["fraudes_de_anel"] = int(ring.sum())
    out["fraudes_de_anel_pegas"] = int((alert & ring).sum())
    return out


def main() -> None:
    cfg = load_config()
    split = temporal_split(load_dataset(), cfg)
    test = split.teste
    champ_meta, champ = load(MODEL_DIR)
    chall_meta, chall = load(MODEL_DIR / "desafiante")
    result = {
        "campeao": summarize(test, champ, champ_meta["limiar"]),
        "desafiante": summarize(test, chall, chall_meta["limiar"]),
    }
    result["campeao"]["versao"] = champ_meta.get("versao_mlflow")
    result["desafiante"]["versao"] = chall_meta.get("versao_mlflow")

    rows = [
        ("Versão no MLflow", "versao", "{}"),
        ("Features", None, None),
        ("PR-AUC", "pr_auc", "{:.3f}"),
        ("Alertas", "alertas", "{:,}"),
        ("Fraudes pegas", "verdadeiros_positivos", "{:,}"),
        ("Falsos positivos", "falsos_positivos", "{:,}"),
        ("Fraudes de anel pegas", "fraudes_de_anel_pegas", "{:,}"),
        ("Recall (valor)", "recall_valor", "{:.1%}"),
        ("Prejuízo evitado (R$)", "prejuizo_evitado", "{:,.0f}"),
    ]
    lines = ["| | Campeão | Desafiante |", "|---|---|---|"]
    for label, key, fmt in rows:
        if key is None:
            cells = [str(len(champ_meta["features"])), str(len(chall_meta["features"]))]
        else:
            cells = [fmt.format(result[m][key]) for m in ("campeao", "desafiante")]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    n_ring = result["campeao"]["fraudes_de_anel"]
    DOC.parent.mkdir(parents=True, exist_ok=True)
    DOC.write_text(
        "# Fase 4: campeão x desafiante\n\n"
        "Gerado por `make challenger`. Mesmo conjunto de teste da Fase 2 "
        f"({len(test):,} PIX, {int(test['y'].sum())} fraudes, {n_ring} de anel). "
        "Cada modelo usa o próprio limiar, escolhido na validação.\n\n"
        "O desafiante tem uma feature a mais: `destino_em_anel`, que vem da detecção diária "
        "de anéis no grafo.\n\n" + "\n".join(lines) + "\n",
        encoding="utf-8",
    )
    for name, r in result.items():
        print(name, {k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})
    print(f"Relatório em {DOC}")


if __name__ == "__main__":
    main()
