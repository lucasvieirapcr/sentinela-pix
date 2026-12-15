"""Avaliação do modelo no período de teste: modelo × regras, curva de custo, SHAP.

Lê o modelo e as predições de `make train`, grava gráficos em docs/img/, o relatório
docs/fase2_avaliacao.md e as métricas em evals.results (se o Postgres estiver no ar).

Uso: python -m evals.model_report [--sem-banco]
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from features.spec import FEATURES
from model.dataset import load_config, load_dataset, temporal_split
from model.metrics import (
    alert_metrics,
    best_threshold,
    cost_curve,
    pr_auc,
    precision_by_band,
)
from model.rules import RULES, apply_rules
from model.train import MODEL_DIR, to_matrix
from simulator.analysis import BLUE, ORANGE, TEXT_2  # mesma paleta da Fase 1

DOCS = Path("docs")
IMG = DOCS / "img"
BANDS = [0.0, 0.001, 0.005, 0.02, 0.1, 0.5]
SHAP_SAMPLE = 100_000


def brl(v: float) -> str:
    return "R$ " + f"{v:,.0f}".replace(",", ".")


def inteiro(v: float) -> str:
    return f"{round(v):,}".replace(",", ".")


def pct(v: float, casas: int = 1) -> str:
    return f"{100 * v:.{casas}f}%".replace(".", ",")


def num(v: float, casas: int = 3) -> str:
    return f"{v:.{casas}f}".replace(".", ",")


def plot_pr(y, score, rules_point, path: Path) -> None:
    prec, rec, _ = precision_recall_curve(y, score)
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.plot(rec, prec, color=BLUE, lw=2, label=f"LightGBM (PR-AUC {num(pr_auc(y, score))})")
    ax.scatter(*rules_point, color=ORANGE, s=60, zorder=3, label="Regras (um ponto só)")
    ax.set(xlabel="Recall (fraudes encontradas)", ylabel="Precisão (alertas que eram fraude)")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_title("Precisão × recall no teste (junho)")
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_cost(curve: pd.DataFrame, threshold: float, cost_fp: float, path: Path) -> None:
    c = curve[curve["limiar"] > 0]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot(c["limiar"], c["custo_total"] / 1000, color=BLUE, lw=2, label="Custo total")
    ax.plot(
        c["limiar"],
        c["prejuizo_perdido"] / 1000,
        color=ORANGE,
        lw=1.5,
        ls="--",
        label="Fraude que passa",
    )
    ax.plot(
        c["limiar"],
        c["custo_atrito"] / 1000,
        color=TEXT_2,
        lw=1.5,
        ls=":",
        label="Atrito com clientes legítimos",
    )
    ax.axvline(threshold, color=TEXT_2, lw=1)
    ax.annotate(
        f"limiar escolhido\n{num(threshold, 4)}",
        (threshold, ax.get_ylim()[1] * 0.85),
        xytext=(6, 0),
        textcoords="offset points",
        fontsize=9,
        color=TEXT_2,
    )
    ax.set_xscale("log")
    ax.set(xlabel="Limiar do score (escala log)", ylabel="R$ mil no mês")
    ax.set_title(f"Curva de custo na validação (R$ {cost_fp:.0f} por falso positivo)")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_shap(importance: pd.Series, path: Path) -> None:
    top = importance.head(12)[::-1]
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.barh(top.index, top.values, color=BLUE, height=0.6)
    ax.set_xlabel("Média do |SHAP| (contribuição para o log-odds)")
    ax.set_title("O que mais pesa no score (teste)")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_results(rows: list[tuple[str, str, float]], version: str) -> int:
    import psycopg

    from common.settings import get_settings

    run = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    with psycopg.connect(get_settings().postgres_conninfo, connect_timeout=5) as conn:
        conn.execute(Path("infra/postgres/init/002_evals.sql").read_text("utf-8"))
        with conn.cursor() as cur:
            cur.executemany(
                "insert into evals.results (execucao, conjunto, metrica, valor, versao_modelo) "
                "values (%s, %s, %s, %s, %s)",
                [
                    (run, conjunto, metrica, float(valor), version)
                    for conjunto, metrica, valor in rows
                ],
            )
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Avalia o modelo no teste.")
    parser.add_argument("--sem-banco", action="store_true", help="não grava em evals.results")
    args = parser.parse_args()

    cfg = load_config()
    meta = json.loads((MODEL_DIR / "meta.json").read_text("utf-8"))
    preds = pd.read_parquet(MODEL_DIR / "predicoes.parquet")
    split = temporal_split(load_dataset(), cfg)
    val = split.validacao.merge(preds[preds.conjunto == "validacao"], on="transaction_id")
    test = split.teste.merge(preds[preds.conjunto == "teste"], on="transaction_id")
    threshold = meta["limiar"]
    cost_fp = cfg["custo"]["atrito_por_falso_positivo"]
    IMG.mkdir(parents=True, exist_ok=True)

    # Modelo × regras no teste
    test_alert = test["score"].to_numpy() >= threshold
    rules_alert, rules_first = apply_rules(test)
    m_model = alert_metrics(test["y"], test_alert, test["prejuizo"])
    m_model["pr_auc"] = pr_auc(test["y"], test["score"])
    m_rules = alert_metrics(test["y"], rules_alert, test["prejuizo"])
    cost_model = m_model["prejuizo_perdido"] + m_model["falsos_positivos"] * cost_fp
    cost_rules = m_rules["prejuizo_perdido"] + m_rules["falsos_positivos"] * cost_fp

    # Por tipo de fraude e efeito sobre o "ruído" legítimo
    test = test.assign(alerta_modelo=test_alert, alerta_regras=rules_alert.to_numpy())
    by_type = (
        test[test["is_fraud"]]
        .groupby("fraud_type")
        .agg(
            transacoes=("y", "size"),
            modelo=("alerta_modelo", "mean"),
            regras=("alerta_regras", "mean"),
        )
    )
    legit = (
        test[~test["is_fraud"]]
        .groupby("scenario")
        .agg(
            transacoes=("y", "size"),
            modelo=("alerta_modelo", "mean"),
            regras=("alerta_regras", "mean"),
        )
    )
    rule_hits = rules_first[rules_alert].value_counts()

    # Curva de custo e sensibilidade ao custo do falso positivo
    curve = cost_curve(val["y"], val["score"], val["prejuizo"], cost_fp)
    plot_cost(curve, threshold, cost_fp, IMG / "fase2_curva_custo.png")
    sens = []
    for c in cfg["custo"]["sensibilidade"]:
        thr = best_threshold(cost_curve(val["y"], val["score"], val["prejuizo"], c))
        m = alert_metrics(test["y"], test["score"] >= thr, test["prejuizo"])
        sens.append((c, thr, m))

    plot_pr(
        test["y"],
        test["score"],
        (m_rules["recall_qtd"], m_rules["precisao"]),
        IMG / "fase2_precisao_recall.png",
    )
    bands = precision_by_band(test["y"].to_numpy(), test["score"].to_numpy(), BANDS)

    # SHAP pelo próprio LightGBM (TreeSHAP exato): amostra do teste + todas as fraudes
    booster = lgb.Booster(model_file=str(MODEL_DIR / "modelo.txt"))
    sample = pd.concat(
        [
            test[~test["is_fraud"]].sample(SHAP_SAMPLE, random_state=cfg["seed"]),
            test[test["is_fraud"]],
        ]
    )
    contrib = booster.predict(to_matrix(sample), pred_contrib=True)[:, :-1]
    names = booster.feature_name()
    importance = pd.Series(np.abs(contrib).mean(axis=0), index=names).sort_values(ascending=False)
    plot_shap(importance, IMG / "fase2_shap.png")
    caught = sample.reset_index(drop=True)
    example_idx = int(
        caught.index[
            (caught["fraud_type"] == "troca_dispositivo") & (caught["score"] >= threshold)
        ][0]
    )
    ex = caught.loc[example_idx]
    ex_contrib = (
        pd.Series(contrib[example_idx], index=names)
        .sort_values(key=np.abs, ascending=False)
        .head(5)
    )

    # Relatório
    def row(nome: str, m: dict, custo: float) -> str:
        return (
            f"| {nome} | {inteiro(m['alertas'])} | {pct(m['precisao'])} | {pct(m['recall_qtd'])} "
            f"| {pct(m['recall_valor'])} | {inteiro(m['falsos_positivos'])} "
            f"| {brl(m['prejuizo_perdido'])} | {brl(custo)} |"
        )

    lines = [
        "# Fase 2: avaliação do modelo de risco",
        "",
        "Gerado por `make eval`. Todos os números são do período de **teste (junho de 2026)**, que não",
        "foi usado nem para treinar nem para escolher o limiar.",
        "",
        "## Dados e períodos",
        "",
        "| Conjunto | Período | Transações | Fraudes |",
        "|---|---|---:|---:|",
        f"| Treino | fev a abr | {inteiro(len(split.treino))} | {inteiro(split.treino['y'].sum())} |",
        f"| Validação | mai | {inteiro(len(split.validacao))} | {inteiro(split.validacao['y'].sum())} |",
        f"| Teste | jun | {inteiro(len(split.teste))} | {inteiro(split.teste['y'].sum())} |",
        "",
        "Janeiro fica de fora: é o aquecimento do histórico (no começo, todo destinatário parece novo).",
        "",
        "## Modelo × regras",
        "",
        f"Limiar do modelo: **{num(threshold, 4)}**, escolhido na validação pelo menor custo com",
        f"R$ {cost_fp:.0f} por falso positivo. Melhor iteração do LightGBM: {meta['melhor_iteracao']}.",
        "",
        "| | Alertas | Precisão | Recall (qtd) | Recall (R$) | Falsos positivos | Fraude que passou | Custo total |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        row("Regras", m_rules, cost_rules),
        row("LightGBM", m_model, cost_model),
        "",
        f"PR-AUC do modelo no teste: **{num(m_model['pr_auc'])}**. Taxa de falso positivo: "
        f"{pct(m_model['taxa_falso_positivo'], 3)} dos PIX legítimos "
        f"({num(m_model['alertas_por_mil'], 2)} alertas a cada mil PIX).",
        f"Custo total do mês: {brl(cost_model)} com o modelo contra {brl(cost_rules)} com as regras "
        f"(**{pct(1 - cost_model / cost_rules, 0)} menor**).",
        "",
        "![Precisão × recall](img/fase2_precisao_recall.png)",
        "",
        "### Por tipo de fraude (recall em quantidade)",
        "",
        "| Tipo | Transações | Regras | LightGBM |",
        "|---|---:|---:|---:|",
        *[
            f"| `{t}` | {inteiro(r.transacoes)} | {pct(r.regras)} | {pct(r.modelo)} |"
            for t, r in by_type.iterrows()
        ],
        "",
        "### PIX legítimos que se parecem com golpe",
        "",
        "Parte do ruído do simulador é proposital: compras altas para destinatários novos e troca de",
        "celular seguida de pagamento alto. A tabela mostra quanto de cada cenário legítimo vira alerta.",
        "",
        "| Cenário legítimo | Transações | Regras | LightGBM |",
        "|---|---:|---:|---:|",
        *[
            f"| `{s}` | {inteiro(r.transacoes)} | {pct(r.regras, 2)} | {pct(r.modelo, 2)} |"
            for s, r in legit.iterrows()
        ],
        "",
        "### Qual regra disparou (teste)",
        "",
        "| Regra | O que ela olha | Alertas |",
        "|---|---|---:|",
        *[f"| `{k}` | {RULES[k]} | {inteiro(rule_hits.get(k, 0))} |" for k in RULES],
        "",
        "## Curva de custo e escolha do limiar",
        "",
        "![Curva de custo](img/fase2_curva_custo.png)",
        "",
        "Limiar baixo segura muito PIX legítimo; limiar alto deixa fraude passar. O ponto ótimo depende",
        "de quanto custa incomodar um cliente legítimo. Sensibilidade (limiar escolhido na validação,",
        "medido no teste):",
        "",
        "| Custo por falso positivo | Limiar | Alertas | Precisão | Recall (R$) | Falsos positivos |",
        "|---:|---:|---:|---:|---:|---:|",
        *[
            f"| R$ {c:.0f} | {num(thr, 4)} | {inteiro(m['alertas'])} | {pct(m['precisao'])} "
            f"| {pct(m['recall_valor'])} | {inteiro(m['falsos_positivos'])} |"
            for c, thr, m in sens
        ],
        "",
        "## Precisão por faixa de score (base para as decisões da Fase 3)",
        "",
        "| Faixa de score | Transações | Fraudes | Precisão |",
        "|---|---:|---:|---:|",
        *[
            f"| {num(b.faixa.left, 3)} a {num(min(b.faixa.right, 1.0), 3)} | {inteiro(b.transacoes)} "
            f"| {inteiro(b.fraudes)} | {pct(b.precisao, 2)} |"
            for b in bands.itertuples()
        ],
        "",
        "## Explicabilidade (SHAP)",
        "",
        "Valores SHAP calculados pelo próprio LightGBM (`pred_contrib=True`, TreeSHAP exato), numa",
        f"amostra de {inteiro(SHAP_SAMPLE)} PIX legítimos do teste mais todas as fraudes.",
        "",
        "![SHAP](img/fase2_shap.png)",
        "",
        f"**Exemplo:** PIX de {brl(ex['valor'])} do tipo `troca_dispositivo`, score {num(ex['score'], 3)}.",
        "As cinco features que mais empurraram o score:",
        "",
        "| Feature | Valor no caso | Contribuição (log-odds) | Significado |",
        "|---|---:|---:|---|",
        *[
            f"| `{f}` | {num(float(ex[f]), 2)} | {'+' if c >= 0 else ''}{num(c, 2)} | {FEATURES[f]} |"
            for f, c in ex_contrib.items()
        ],
        "",
        "É desta tabela que a Fase 5 vai partir para o texto do analista: todo número citado pela IA",
        "precisa estar aqui.",
        "",
        "## Limitações",
        "",
        "- O simulador tem sinais fortes (a conta destino das fraudes é recente). Num banco real os",
        "  números seriam mais baixos; o que vale aqui é o método e a comparação com as regras.",
        "- O prejuízo conta só o PIX da vítima. O repasse entre laranjas é fraude, mas não soma prejuízo",
        "  de novo.",
        "- O custo do falso positivo é uma premissa. Por isso a tabela de sensibilidade.",
        "- A feature de grafo (pertence a anel) entra na Fase 4.",
        "",
    ]
    (DOCS / "fase2_avaliacao.md").write_text("\n".join(lines), "utf-8")
    print(f"Relatório em {DOCS / 'fase2_avaliacao.md'}")
    print(
        f"Teste: PR-AUC {m_model['pr_auc']:.3f} | modelo recall {m_model['recall_qtd']:.1%} precisão {m_model['precisao']:.1%}"
        f" | regras recall {m_rules['recall_qtd']:.1%} precisão {m_rules['precisao']:.1%}"
        f" | custo {brl(cost_model)} × {brl(cost_rules)}"
    )

    if not args.sem_banco:
        rows = [("teste", f"modelo_{k}", v) for k, v in m_model.items()]
        rows += [("teste", f"regras_{k}", v) for k, v in m_rules.items()]
        rows += [("teste", f"recall_{t}", r.modelo) for t, r in by_type.iterrows()]
        try:
            n = save_results(rows, str(meta.get("versao_mlflow") or meta["treinado_em"]))
            print(f"{n} métricas gravadas em evals.results")
        except Exception as exc:
            print(f"Aviso: evals.results não gravado ({exc.__class__.__name__}: {exc}).")


if __name__ == "__main__":
    main()
