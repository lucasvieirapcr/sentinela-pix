"""Avalia a detecção de anéis contra o gabarito do simulador (sim.ring_accounts).

Os parâmetros (graph/config.yaml) foram escolhidos olhando só o 1º semestre. O 2º semestre,
que tem 12 dos 20 anéis, é o teste: o resultado dele é o que vale.

Métricas, por semestre:
- anéis encontrados: anéis verdadeiros com pelo menos uma conta marcada
- contas de anel marcadas: recall por conta (das contas dos anéis que operaram)
- contas legítimas marcadas: contas que não são de anel nem laranjas avulsas
- atraso: do primeiro PIX do anel até a primeira marcação (a detecção roda à meia-noite)
- fraudes "pegáveis": PIX de vítimas para contas já marcadas (o que a feature pode pegar)

Uso: python -m graph.evaluate   (gera docs/fase4_grafo.md e data/graph/avaliacao.json)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd

from graph.data import full_year
from graph.detect import TZ, load_config, run_period

OUT = Path("data/graph")
DOC = Path("docs/fase4_grafo.md")
SEMESTRES = {
    "1º semestre (escolha dos parâmetros)": ("2026-01-01", "2026-07-01"),
    "2º semestre (teste)": ("2026-07-01", "2027-01-01"),
}


def evaluate(
    marks: pd.DataFrame,
    tx: pd.DataFrame,
    truth: pd.DataFrame,
    ring_accounts: pd.DataFrame,
) -> dict[str, dict[str, float]]:
    labeled = tx.merge(truth, left_on="id", right_on="transaction_id")
    ring_tx = labeled[labeled["ring_id"].notna()]
    solo_mules = set(labeled.loc[labeled["is_fraud"] & labeled["ring_id"].isna(), "conta_destino"])
    true_ring = ring_accounts.set_index("account_id")["ring_id"]
    marked_at = marks.set_index("conta")["marcada_em"]
    victims = ring_tx[ring_tx["fraud_type"] == "anel_laranja"]

    result: dict[str, dict[str, float]] = {}
    for name, (start, end) in SEMESTRES.items():
        lo, hi = pd.Timestamp(start, tz=TZ), pd.Timestamp(end, tz=TZ)
        in_period = ring_tx[(ring_tx["ocorrida_em"] >= lo) & (ring_tx["ocorrida_em"] < hi)]
        rings = in_period.groupby("ring_id")["ocorrida_em"].min()
        accounts = true_ring[true_ring.isin(rings.index)]
        # Um anel pode atravessar a virada do semestre: vale a marcação feita antes do fim.
        period_marks = marked_at[(marked_at >= lo) & (marked_at < hi)]
        hit = accounts.index.intersection(marked_at[marked_at < hi].index)
        found = rings.index.intersection(true_ring.reindex(hit).unique())
        delays = [
            (marked_at[hit[true_ring.reindex(hit) == ring]].min() - rings[ring])
            / pd.Timedelta(hours=1)
            for ring in found
        ]
        legit = [a for a in period_marks.index if a not in true_ring.index and a not in solo_mules]
        v = victims[(victims["ocorrida_em"] >= lo) & (victims["ocorrida_em"] < hi)]
        catchable = v["conta_destino"].map(marked_at)
        result[name] = {
            "aneis_verdadeiros": len(rings),
            "aneis_encontrados": len(found),
            "contas_de_anel": len(accounts),
            "contas_de_anel_marcadas": len(hit),
            "contas_legitimas_marcadas": len(legit),
            "laranjas_avulsos_marcados": int(period_marks.index.isin(list(solo_mules)).sum()),
            "atraso_mediano_horas": round(float(pd.Series(delays).median()), 1) if delays else None,
            "atraso_max_horas": round(float(max(delays)), 1) if delays else None,
            "pix_de_vitimas": len(v),
            "pix_de_vitimas_para_conta_ja_marcada": int(
                (catchable.notna() & (catchable <= v["ocorrida_em"])).sum()
            ),
        }
    return result


def write_doc(result: dict[str, dict[str, float]], elapsed: float, n_days: int) -> None:
    cfg = load_config()
    rows = [
        ("Anéis encontrados", "aneis_encontrados", "aneis_verdadeiros"),
        ("Contas de anel marcadas", "contas_de_anel_marcadas", "contas_de_anel"),
        (
            "PIX de vítimas para conta já marcada",
            "pix_de_vitimas_para_conta_ja_marcada",
            "pix_de_vitimas",
        ),
    ]
    head = "| | " + " | ".join(result) + " |\n|---|" + "---|" * len(result) + "\n"
    body = ""
    for label, num, den in rows:
        cells = [
            f"{r[num]} de {r[den]} ({r[num] / r[den]:.0%})" if r[den] else "-"
            for r in result.values()
        ]
        body += f"| {label} | " + " | ".join(cells) + " |\n"
    for label, key in [
        ("Contas legítimas marcadas", "contas_legitimas_marcadas"),
        ("Laranjas avulsos marcados", "laranjas_avulsos_marcados"),
        ("Atraso mediano até a 1ª marcação (h)", "atraso_mediano_horas"),
        ("Atraso máximo (h)", "atraso_max_horas"),
    ]:
        body += f"| {label} | " + " | ".join(str(r[key]) for r in result.values()) + " |\n"

    c, a = cfg["candidata"], cfg["anel"]
    DOC.parent.mkdir(parents=True, exist_ok=True)
    DOC.write_text(
        f"""# Fase 4: anéis de contas laranja no grafo

Gerado por `make graph-eval` ({n_days} dias de detecção em {elapsed:.0f} s).

## Como a detecção funciona

Uma vez por dia, à meia-noite, só com os PIX dos {cfg["janela_dias"]} dias anteriores:

1. **Contas candidatas**: abertas há até {c["idade_max_dias"]} dias, que receberam de pagadores
   novos (que nunca tinham pago aquela conta) e repassaram pelo menos
   {c["frac_repasse_min"]:.0%} desse valor em até {c["repasse_horas"]} horas.
2. **Grafo** (NetworkX): cada repasse rápido de uma candidata vira uma aresta, com peso igual
   ao valor. Contas que recebem de mais de {a["agregadora_max_pagadores"]} pagadores na janela
   (lojas, empresas) ficam de fora.
3. **Comunidades** com Louvain (seed fixa). Vira anel a comunidade com pelo menos
   {a["min_candidatas"]} candidatas que repassam para as mesmas contas (as agregadoras) e pelo
   menos {a["min_contas"]} contas no total.
4. Anéis de dias diferentes que dividem contas são o mesmo anel.

## Resultado contra o gabarito

Os parâmetros foram escolhidos olhando só o 1º semestre. O 2º semestre é o teste.

{head}{body}
- Atraso: do primeiro PIX do anel até a primeira conta marcada. Como a detecção roda uma vez
  por dia, o atraso mínimo possível é o que falta para a meia-noite.
- "PIX de vítimas para conta já marcada" é o teto do que a feature `destino_em_anel` pode
  ajudar: são os PIX que chegaram a uma conta depois de ela ter sido marcada.

## Limitações

- O gabarito vem do mesmo simulador que gera os anéis. Num banco real os anéis mudam de forma
  e os parâmetros precisariam de revisão constante.
- A detecção é diária: o primeiro dia de um anel passa sem marcação. Quem pega esse começo é o
  modelo da Fase 2, que já reconhece a maior parte dessas fraudes pelo comportamento do PIX.
- Uma conta marcada não é bloqueada automaticamente: a marcação vira uma feature do modelo e
  um alerta para análise humana.
""",
        encoding="utf-8",
    )


def main() -> None:
    started = time.perf_counter()
    tx, truth = full_year()
    accounts = pd.read_parquet("data/bank/accounts.parquet")
    ring_accounts = pd.read_parquet("data/sim/ring_accounts.parquet")
    first = (tx["ocorrida_em"].min() + pd.Timedelta(days=load_config()["janela_dias"])).date()
    last = (tx["ocorrida_em"].max() + pd.Timedelta(days=1)).date()
    marks = run_period(tx, accounts, str(first), str(last))
    result = evaluate(marks, tx, truth, ring_accounts)
    elapsed = time.perf_counter() - started

    OUT.mkdir(parents=True, exist_ok=True)
    year = marks.copy()
    year.attrs = {}
    year.to_parquet(OUT / "marcacoes_ano.parquet", index=False)
    (OUT / "avaliacao.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    n_days = (pd.Timestamp(last) - pd.Timestamp(first)).days + 1
    write_doc(result, elapsed, n_days)
    for name, r in result.items():
        print(name, json.dumps(r, ensure_ascii=False))
    print(f"Relatório em {DOC} ({elapsed:.0f} s)")


if __name__ == "__main__":
    main()
