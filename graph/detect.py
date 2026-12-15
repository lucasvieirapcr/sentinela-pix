"""Detecção de anéis de contas laranja no grafo de transferências.

Como funciona, para cada dia D (só com PIX anteriores a D):
1. Contas candidatas: abertas há pouco tempo, que receberam de pagadores novos (que nunca
   tinham pago aquela conta) e repassaram rápido a maior parte do que entrou.
2. Grafo: cada repasse rápido de uma candidata vira uma ligação candidata -> destino.
   Destinos muito populares (lojas, empresas) ficam de fora.
3. Comunidades (Louvain, seed fixa) nesse grafo. Uma comunidade com pelo menos duas
   candidatas que repassam para as mesmas contas é um anel: as candidatas são a primeira
   camada e os destinos que recebem de mais de uma delas são as agregadoras.
4. Anéis detectados em dias diferentes que dividem contas são o mesmo anel.

Nada aqui lê o gabarito: a avaliação fica em graph/evaluate.py.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd
import yaml

CONFIG_PATH = Path(__file__).with_name("config.yaml")
TZ = "America/Sao_Paulo"


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    with open(path, encoding="utf-8") as file:
        return yaml.safe_load(file)


def prepare(tx: pd.DataFrame) -> pd.DataFrame:
    """Ordena no tempo e marca o primeiro PIX de cada par (pagador, recebedor)."""
    df = tx.sort_values(["ocorrida_em", "id"], kind="stable").reset_index(drop=True)
    # O primeiro PIX de um par só depende do que veio antes: sem vazamento do futuro.
    df["novo_par"] = ~df.duplicated(["conta_origem", "conta_destino"])
    return df


@dataclass
class DayResult:
    dia: pd.Timestamp
    candidatas: pd.DataFrame  # métricas por conta candidata
    comunidades: list[dict[str, Any]] = field(default_factory=list)


def candidate_accounts(
    window: pd.DataFrame, opened: pd.Series, day: pd.Timestamp, cfg: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Contas candidatas e os repasses rápidos delas (conta -> destino) na janela."""
    c = cfg["candidata"]
    age_days = (day - opened).dt.days
    young = set(age_days.index[(age_days >= 0) & (age_days <= c["idade_max_dias"])])

    inflow = window[window["novo_par"] & window["conta_destino"].isin(young)]
    if inflow.empty:
        return pd.DataFrame(), pd.DataFrame()
    per_account = inflow.groupby("conta_destino").agg(
        pagadores_novos=("conta_origem", "nunique"), entrada_nova=("valor", "sum")
    )

    entries = inflow[["conta_destino", "ocorrida_em"]].rename(
        columns={"conta_destino": "conta", "ocorrida_em": "t_in"}
    )
    outs = window[window["conta_origem"].isin(per_account.index)][
        ["id", "conta_origem", "conta_destino", "ocorrida_em", "valor"]
    ].rename(columns={"conta_origem": "conta", "ocorrida_em": "t_out"})
    pairs = entries.merge(outs, on="conta")
    horizon = pd.Timedelta(hours=c["repasse_horas"])
    fast = pairs[(pairs["t_out"] > pairs["t_in"]) & (pairs["t_out"] <= pairs["t_in"] + horizon)]
    fast = fast.drop_duplicates("id")  # uma saída conta uma vez, mesmo após várias entradas

    forwarded = fast.groupby("conta")["valor"].sum()
    per_account["repassado"] = forwarded.reindex(per_account.index).fillna(0.0)
    per_account["frac_repasse"] = per_account["repassado"] / per_account["entrada_nova"]
    per_account["idade_dias"] = age_days.reindex(per_account.index)
    chosen = per_account[per_account["frac_repasse"] >= c["frac_repasse_min"]]
    edges = fast[fast["conta"].isin(chosen.index)][["conta", "conta_destino", "valor"]]
    return chosen, edges


def find_rings(
    window: pd.DataFrame,
    candidates: pd.DataFrame,
    edges: pd.DataFrame,
    cfg: dict[str, Any],
    seed: int,
) -> list[dict[str, Any]]:
    """Comunidades do grafo de repasses que se parecem com um anel."""
    if edges.empty:
        return []
    a = cfg["anel"]
    payers = window.groupby("conta_destino")["conta_origem"].nunique()
    popular = set(payers.index[payers > a["agregadora_max_pagadores"]])
    edges = edges[~edges["conta_destino"].isin(popular)]
    weights = edges.groupby(["conta", "conta_destino"])["valor"].sum()

    graph = nx.Graph()
    for (src, dst), value in weights.items():
        graph.add_edge(src, dst, weight=float(value))
    rings = []
    communities = nx.community.louvain_communities(
        graph, weight="weight", resolution=a["resolucao"], seed=seed
    )
    for community in communities:
        members = set(community)
        first = members & set(candidates.index)
        if len(first) < a["min_candidatas"]:
            continue
        sub = weights[
            weights.index.get_level_values(0).isin(first)
            & weights.index.get_level_values(1).isin(members)
        ]
        senders_per_target = sub.groupby(level=1).size()
        aggregators = set(senders_per_target.index[senders_per_target >= 2]) - first
        if not aggregators:
            continue  # candidatas sem destino em comum: coincidência, não anel
        if len(first | aggregators) < a["min_contas"]:
            continue
        # Centralidade de grau ponderada: quem concentra o dinheiro no anel
        inner = graph.subgraph(first | aggregators)
        strength = dict(inner.degree(weight="weight"))
        cand = candidates.loc[sorted(first)]
        rings.append(
            {
                "primeira_camada": sorted(first),
                "agregadoras": sorted(aggregators),
                "conta_central": max(strength, key=strength.get),
                "pagadores_novos": int(cand["pagadores_novos"].sum()),
                "valor_recebido": round(float(cand["entrada_nova"].sum()), 2),
                "frac_repasse": round(
                    float(cand["repassado"].sum() / cand["entrada_nova"].sum()), 3
                ),
                "idade_mediana_dias": float(np.median(cand["idade_dias"])),
            }
        )
    return rings


def detect_day(
    tx: pd.DataFrame, opened: pd.Series, day: pd.Timestamp, cfg: dict[str, Any]
) -> DayResult:
    """Detecção no início do dia `day`, com os PIX da janela anterior. `tx` vem de prepare()."""
    start = day - pd.Timedelta(days=cfg["janela_dias"])
    # `tx` está ordenado no tempo: a janela é uma fatia, sem varrer o ano inteiro
    t = tx["ocorrida_em"]
    window = tx.iloc[t.searchsorted(start, side="left") : t.searchsorted(day, side="left")]
    candidates, edges = candidate_accounts(window, opened, day, cfg)
    rings = find_rings(window, candidates, edges, cfg, cfg["seed"]) if len(candidates) else []
    return DayResult(dia=day, candidatas=candidates, comunidades=rings)


def run_period(
    tx: pd.DataFrame,
    accounts: pd.DataFrame,
    first_day: str,
    last_day: str,
    cfg: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Roda a detecção dia a dia e junta os anéis que se repetem.

    Devolve uma linha por (anel detectado, conta), com o dia em que a conta foi marcada pela
    primeira vez. É a tabela que alimenta risk.rings e a feature `destino_em_anel`.
    """
    cfg = cfg or load_config()
    df = prepare(tx)
    opened = accounts.set_index("id")["aberta_em"]
    rows: list[dict[str, Any]] = []
    account_ring: dict[str, str] = {}
    ring_info: dict[str, dict[str, Any]] = {}
    for day in pd.date_range(first_day, last_day, freq="D", tz=TZ):
        for ring in detect_day(df, opened, day, cfg).comunidades:
            members = set(ring["primeira_camada"]) | set(ring["agregadoras"])
            known = {account_ring[m] for m in members if m in account_ring}
            ring_id = min(known) if known else f"anel_{len(ring_info) + 1:03d}"
            info = ring_info.setdefault(ring_id, {"detectado_em": day, **ring})
            info["ultimo_dia"] = day
            for account in members:
                if account in account_ring:
                    continue
                account_ring[account] = ring_id
                camada = 1 if account in ring["primeira_camada"] else 2
                rows.append(
                    {"ring_id": ring_id, "conta": account, "camada": camada, "marcada_em": day}
                )
    out = pd.DataFrame(rows, columns=["ring_id", "conta", "camada", "marcada_em"])
    out.attrs["aneis"] = ring_info
    return out
