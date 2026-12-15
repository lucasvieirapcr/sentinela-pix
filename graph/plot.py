"""Desenha um anel detectado: pagadores -> primeira camada -> agregadoras.

Usa a primeira detecção do maior anel do histórico e só os PIX da janela daquele dia.
Uso: python -m graph.plot   (gera docs/img/fase4_anel.png)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd

from graph.detect import load_config, prepare

IMG = Path("docs/img/fase4_anel.png")
COR = {"pagador": "#b9c0c9", "camada1": "#2f6db5", "agregadora": "#c2410c"}


def main() -> None:
    marks = pd.read_parquet("data/graph/marcacoes.parquet")
    ring_id = marks["ring_id"].value_counts().idxmax()
    ring = marks[marks["ring_id"] == ring_id]
    day = ring["marcada_em"].max()
    first = set(ring.loc[ring["camada"] == 1, "conta"])
    aggs = set(ring.loc[ring["camada"] == 2, "conta"])

    tx = prepare(pd.read_parquet("data/bank/transactions.parquet"))
    start = day - pd.Timedelta(days=load_config()["janela_dias"])
    w = tx[(tx["ocorrida_em"] >= start) & (tx["ocorrida_em"] < day)]
    incoming = w[w["conta_destino"].isin(first) & w["novo_par"]]
    forward = w[w["conta_origem"].isin(first) & w["conta_destino"].isin(aggs)]

    g = nx.DiGraph()
    for r in pd.concat([incoming, forward]).itertuples():
        g.add_edge(r.conta_origem, r.conta_destino)
    payers = [n for n in g if n not in first and n not in aggs]
    layers = {**{n: 0 for n in payers}, **{n: 1 for n in first}, **{n: 2 for n in aggs}}
    nx.set_node_attributes(g, layers, "camada")
    pos = nx.multipartite_layout(g, subset_key="camada", align="vertical", scale=1)

    fig, ax = plt.subplots(figsize=(9, 6), dpi=150)
    nx.draw_networkx_edges(
        g,
        pos,
        ax=ax,
        edge_color="#8a929c",
        width=0.8,
        arrowsize=8,
        alpha=0.7,
        connectionstyle="arc3,rad=0.04",
    )
    for group, color, size in (
        (payers, COR["pagador"], 70),
        (sorted(first), COR["camada1"], 180),
        (sorted(aggs), COR["agregadora"], 180),
    ):
        nx.draw_networkx_nodes(
            g,
            pos,
            nodelist=group,
            node_color=color,
            node_size=size,
            ax=ax,
            edgecolors="white",
            linewidths=1.5,
        )
    labels = [
        (0, f"{len(payers)} pagadores\nsem relação entre si"),
        (1, f"{len(first)} contas novas\nrecebem e repassam\nem poucas horas"),
        (2, f"{len(aggs)} agregadoras\nrecebem os repasses"),
    ]
    xs = {k: min(p[0] for n, p in pos.items() if layers[n] == k) for k, _ in labels}
    for k, text in labels:
        ax.text(xs[k], 1.12, text, ha="center", va="bottom", fontsize=10, color="#1f2933")
    ax.set_title(
        f"Anel detectado em {day:%d/%m/%Y} (janela de {load_config()['janela_dias']} dias)",
        fontsize=12,
        color="#1f2933",
        loc="left",
        pad=48,
    )
    ax.set_axis_off()
    fig.text(0.01, 0.01, "Dados sintéticos. Cada seta é um PIX.", fontsize=8, color="#5b6470")
    IMG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMG, bbox_inches="tight", facecolor="white")
    print(f"{ring_id}: {len(payers)} pagadores, {len(first)} + {len(aggs)} contas -> {IMG}")


if __name__ == "__main__":
    main()
