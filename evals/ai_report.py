"""Avaliação da IA do analista (Fase 5).

1. Classificação de relatos: acurácia por tipo, LLM contra a linha de base de palavras-chave,
   em relatos sintéticos com o tipo certo.
2. Explicações: em casos reais da fila, quantas passam na checagem de números de primeira,
   quantas só na segunda e quantas caem no texto padrão. Uma amostra vai para
   docs/fase5_amostra_explicacoes.md, para revisão manual.
3. Custo, tokens, latência e erros de formato, de ops.llm_calls.

Uso: python -m evals.ai_report [--casos 40] [--relatos 20]
O provedor é o do .env (LLM_PROVIDER). Com `offline`, só a linha de base é medida.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import psycopg

from ai.facts import case_facts
from ai.llm import LLM
from ai.reports import synthetic_reports
from ai.store import save_calls
from ai.tasks import classify, explain, fraud_types, keyword_classify
from cases.labels import LABELS_PATH, agreement
from common.settings import get_settings
from evals.model_report import save_results

DOC = Path("docs/fase5_ia.md")
SAMPLE = Path("docs/fase5_amostra_explicacoes.md")


def eval_classification(llm: LLM, n_por_tipo: int) -> pd.DataFrame:
    reports = synthetic_reports(n_por_tipo=n_por_tipo)
    reports["palavras_chave"] = reports["relato"].map(lambda r: keyword_classify(r).tipo)
    if llm.provedor != "offline":
        reports["llm"] = [classify(llm, r).tipo for r in reports["relato"]]
    return reports


def eval_explanations(conn: psycopg.Connection, llm: LLM, n: int) -> pd.DataFrame:
    rows = conn.execute(
        """
        SELECT s.transaction_id, s.score, s.features, s.shap_top, d.decisao
        FROM risk.scores s JOIN risk.decisions d USING (transaction_id)
        WHERE d.decisao <> 'aprovar'
        ORDER BY md5(s.transaction_id)
        LIMIT %s
        """,
        (n,),
    ).fetchall()
    out = []
    for tid, score, feats, shap, decisao in rows:
        facts = case_facts(feats, shap, score, decisao)
        r = explain(llm, facts, transaction_id=tid, tentativas=llm.cfg["tentativas_explicacao"])
        out.append(
            {
                "transaction_id": tid,
                "origem": r.origem,
                "tentativas": r.tentativas,
                "numeros_reprovados": r.numeros_reprovados,
                "texto": r.texto,
                "fatos": "\n".join(f.linha() for f in facts),
            }
        )
    return pd.DataFrame(out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Avaliação da IA do analista.")
    parser.add_argument("--casos", type=int, default=40)
    parser.add_argument("--relatos", type=int, default=20, help="relatos por tipo")
    parser.add_argument("--sem-banco", action="store_true", help="não grava em evals.results")
    args = parser.parse_args()

    llm = LLM.from_config()
    reports = eval_classification(llm, args.relatos)
    with psycopg.connect(get_settings().postgres_conninfo) as conn:
        expl = eval_explanations(conn, llm, args.casos)
        save_calls(conn, llm.logs)
    logs = pd.DataFrame([vars(log) for log in llm.logs])

    metrics: list[tuple[str, str, float]] = []
    methods = ["palavras_chave"] + (["llm"] if "llm" in reports else [])
    lines = ["| Tipo | " + " | ".join(methods) + " |", "|---|" + "---|" * len(methods)]
    for tipo, group in reports.groupby("tipo"):
        accs = [(group[m] == group["tipo"]).mean() for m in methods]
        nome = fraud_types()[tipo]["nome"]
        lines.append(f"| {nome} | " + " | ".join(f"{a:.0%}" for a in accs) + " |")
    totals = [(reports[m] == reports["tipo"]).mean() for m in methods]
    lines.append("| **Total** | " + " | ".join(f"**{a:.0%}**" for a in totals) + " |")
    for m, acc in zip(methods, totals, strict=True):
        metrics.append(("relatos_sinteticos", f"acuracia_{m}", acc))

    n = len(expl)
    first = int(((expl["origem"] == "llm") & (expl["tentativas"] == 1)).sum()) if n else 0
    second = int(((expl["origem"] == "llm") & (expl["tentativas"] > 1)).sum()) if n else 0
    fallback = n - first - second
    if llm.provedor != "offline" and n:
        metrics += [
            ("explicacoes", "aprovadas_primeira", first / n),
            ("explicacoes", "aprovadas_segunda", second / n),
            ("explicacoes", "texto_padrao", fallback / n),
        ]
    cost_lines = []
    if not logs.empty:
        by_step = logs.groupby("etapa").agg(
            chamadas=("etapa", "size"),
            tokens_entrada=("tokens_entrada", "mean"),
            tokens_saida=("tokens_saida", "mean"),
            custo=("custo_estimado", "sum"),
            latencia_p50=("latencia_ms", "median"),
            erros_formato=("erro_formato", "sum"),
            falhas=("sucesso", lambda s: int((~s).sum())),
        )
        cost_lines = [
            "| Etapa | Chamadas | Tokens entrada (média) | Tokens saída (média) | Custo (US$) "
            "| Latência p50 (ms) | Erros de formato | Falhas |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for etapa, r in by_step.iterrows():
            cost_lines.append(
                f"| {etapa} | {r.chamadas:.0f} | {r.tokens_entrada:.0f} | {r.tokens_saida:.0f} | "
                f"{r.custo:.4f} | {r.latencia_p50:.0f} | {r.erros_formato:.0f} | {r.falhas:.0f} |"
            )
            if llm.provedor != "offline":
                metrics.append(("llm_" + etapa, "custo_total_usd", r.custo))
                metrics.append(("llm_" + etapa, "latencia_p50_ms", r.latencia_p50))

    doc = [
        "# Fase 5: avaliação da IA do analista",
        "",
        f"Gerado por `make ai-eval` com o provedor **{llm.provedor}** (modelo {llm.modelo}).",
        "",
        "## Classificação de relatos",
        "",
        f"{len(reports)} relatos sintéticos ({args.relatos} por tipo), com o tipo certo conhecido.",
        "",
        *lines,
        "",
        "## Explicações com checagem de números",
        "",
    ]
    if llm.provedor == "offline":
        doc.append("Provedor offline: todas as explicações são o texto padrão, sem LLM.")
    else:
        doc += [
            f"{n} casos da fila. Toda explicação passa pela checagem: cada número do texto "
            "tem que estar nos fatos do caso.",
            "",
            f"- aprovadas de primeira: {first} ({first / n:.0%})" if n else "",
            f"- aprovadas na segunda tentativa: {second}",
            f"- reprovadas duas vezes, trocadas pelo texto padrão: {fallback}",
            "",
            f"Amostra para revisão manual em [{SAMPLE.name}]({SAMPLE.name}).",
        ]
    if cost_lines:
        doc += ["", "## Custo e desempenho do LLM", "", *cost_lines]
    if LABELS_PATH.exists():
        agr = agreement(pd.read_parquet(LABELS_PATH))
        doc += [
            "",
            "## Concordância analista × modelo",
            "",
            f"{agr['casos_decididos']:.0f} casos decididos. Parcela confirmada como fraude, "
            "por decisão do modelo:",
            "",
            "| Decisão do modelo | Confirmados como fraude |",
            "|---|---|",
        ]
        for decisao in ("bloquear", "segurar", "confirmar"):
            key = f"confirmados_fraude_{decisao}"
            if key in agr:
                doc.append(f"| {decisao} | {agr[key]:.0%} |")
                metrics.append(("casos_analista", key, agr[key]))
        doc += [
            "",
            "Em `make cases-demo` quem decide é um analista simulado que acerta 95% das vezes, "
            "então a tabela mede sobretudo a precisão de cada faixa do modelo.",
        ]
    DOC.write_text("\n".join(doc) + "\n", encoding="utf-8")

    sample = ["# Amostra de explicações para revisão manual", ""]
    for r in expl.head(10).itertuples():
        sample += [
            f"## {r.transaction_id} ({r.origem}, {r.tentativas} tentativa(s))",
            "",
            r.texto,
            "",
            "<details><summary>Fatos do caso</summary>",
            "",
            r.fatos,
            "",
            "</details>",
            "",
            "- [ ] Correta  - [ ] Clara  - [ ] Útil para decidir",
            "",
        ]
    SAMPLE.write_text("\n".join(sample), encoding="utf-8")

    if not args.sem_banco and metrics:
        save_results(metrics, f"{llm.provedor}:{llm.modelo}")
    for conjunto, metrica, valor in metrics:
        print(f"{conjunto:<22}{metrica:<34}{valor:.4f}")
    print(f"Relatório em {DOC}")


if __name__ == "__main__":
    main()
