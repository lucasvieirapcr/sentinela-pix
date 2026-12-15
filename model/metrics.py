"""Métricas de negócio e curva de custo.

O limiar não é 0,5: é o ponto que minimiza o custo total
    custo = prejuízo das fraudes que passam + falsos positivos × custo de atrito.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score


def pr_auc(y: np.ndarray, score: np.ndarray) -> float:
    return float(average_precision_score(y, score))


def alert_metrics(y: np.ndarray, alert: np.ndarray, prejuizo: np.ndarray) -> dict[str, float]:
    """Métricas de um conjunto de alertas (score acima do limiar ou regra disparada)."""
    y = np.asarray(y, dtype=bool)
    alert = np.asarray(alert, dtype=bool)
    prejuizo = np.asarray(prejuizo, dtype=float)
    tp = int((alert & y).sum())
    fp = int((alert & ~y).sum())
    fn = int((~alert & y).sum())
    negatives = int((~y).sum())
    total_loss = prejuizo.sum()
    return {
        "alertas": tp + fp,
        "verdadeiros_positivos": tp,
        "falsos_positivos": fp,
        "fraudes_perdidas": fn,
        "precisao": tp / (tp + fp) if tp + fp else 0.0,
        "recall_qtd": tp / (tp + fn) if tp + fn else 0.0,
        "recall_valor": float(prejuizo[alert].sum() / total_loss) if total_loss else 0.0,
        "taxa_falso_positivo": fp / negatives if negatives else 0.0,
        "alertas_por_mil": 1000 * (tp + fp) / len(y) if len(y) else 0.0,
        "prejuizo_evitado": float(prejuizo[alert].sum()),
        "prejuizo_perdido": float(prejuizo[~alert].sum()),
    }


def cost_curve(
    y: np.ndarray,
    score: np.ndarray,
    prejuizo: np.ndarray,
    cost_fp: float,
    thresholds: np.ndarray | None = None,
) -> pd.DataFrame:
    """Custo total para cada limiar (alerta quando score >= limiar)."""
    y = np.asarray(y, dtype=bool)
    score = np.asarray(score, dtype=float)
    prejuizo = np.asarray(prejuizo, dtype=float)
    if thresholds is None:
        thresholds = np.unique(np.concatenate([np.linspace(0, 1, 201), np.geomspace(1e-4, 1, 200)]))

    # Ordena uma vez e usa somas acumuladas: custo de todos os limiares em O(n log n).
    order = np.argsort(score)
    s_sorted = score[order]
    loss_cum = np.concatenate([[0.0], np.cumsum(prejuizo[order])])
    neg_cum = np.concatenate([[0], np.cumsum(~y[order])])
    below = np.searchsorted(s_sorted, thresholds, side="left")  # quantos ficam abaixo do limiar
    lost = loss_cum[below]
    fp = neg_cum[-1] - neg_cum[below]
    total_loss = loss_cum[-1]
    return pd.DataFrame(
        {
            "limiar": thresholds,
            "prejuizo_perdido": lost,
            "falsos_positivos": fp,
            "custo_atrito": fp * cost_fp,
            "custo_total": lost + fp * cost_fp,
            "recall_valor": 1 - lost / total_loss if total_loss else 0.0,
        }
    )


def best_threshold(curve: pd.DataFrame) -> float:
    """Limiar de menor custo. Em empate, o mais alto (menos atrito para o cliente)."""
    best = curve["custo_total"].min()
    return float(curve.loc[curve["custo_total"] == best, "limiar"].max())


def precision_by_band(y: np.ndarray, score: np.ndarray, edges: list[float]) -> pd.DataFrame:
    """Precisão por faixa de score: base para as faixas de decisão da Fase 3."""
    bands = pd.cut(score, bins=[*edges, 1.0 + 1e-9], right=False, include_lowest=True)
    df = pd.DataFrame({"faixa": bands, "y": np.asarray(y, dtype=int)})
    out = df.groupby("faixa", observed=False)["y"].agg(transacoes="size", fraudes="sum")
    out["precisao"] = (out["fraudes"] / out["transacoes"]).fillna(0.0)
    return out.reset_index()
