"""Análise rápida do histórico simulado: os dados se parecem com comportamento real?

Lê os Parquet de `data/`, gera gráficos em `docs/img/` e o relatório `docs/fase1_analise.md`.
As estatísticas usam só os dados gerados (transações + cadastro), como um analista faria.

Uso: python -m simulator.analysis [--data data] [--docs docs]
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from simulator.fraud import ANEL_LARANJA, ANEL_REPASSE

logger = logging.getLogger(__name__)

# Paleta validada (azul, laranja, água: passam em daltonismo em todos os pares)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
PROFILE_ORDER = ["assalariado", "autonomo", "aposentado", "estudante", "pequeno_comerciante"]
WARMUP_DAYS = 30  # no começo do histórico todo destinatário parece "novo"; ignoramos esse período

plt.rcParams.update(
    {
        "figure.dpi": 110,
        "savefig.dpi": 130,
        "font.size": 10,
        "axes.edgecolor": TEXT_2,
        "axes.labelcolor": TEXT,
        "axes.titlecolor": TEXT,
        "axes.titlesize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": TEXT_2,
        "ytick.color": TEXT_2,
        "legend.frameon": False,
    }
)


def load_data(data_dir: Path) -> pd.DataFrame:
    tx = pd.read_parquet(data_dir / "bank" / "transactions.parquet")
    gt = pd.read_parquet(data_dir / "sim" / "ground_truth.parquet")
    accounts = pd.read_parquet(data_dir / "bank" / "accounts.parquet")
    customers = pd.read_parquet(data_dir / "bank" / "customers.parquet")

    df = tx.merge(gt, left_on="id", right_on="transaction_id").drop(columns="transaction_id")
    profile = accounts.set_index("id")["customer_id"].map(customers.set_index("id")["perfil"])
    opened = accounts.set_index("id")["aberta_em"]
    df["perfil"] = df["conta_origem"].map(profile)
    df["hora"] = df["ocorrida_em"].dt.hour
    df["data"] = df["ocorrida_em"].dt.date
    df["idade_conta_destino_dias"] = (df["ocorrida_em"] - df["conta_destino"].map(opened)).dt.days
    # Destinatário novo: primeira vez que a origem paga esse destino no histórico
    df["destinatario_novo"] = df.groupby(["conta_origem", "conta_destino"]).cumcount() == 0
    # Valor relativo ao padrão do cliente: mediana dos PIX legítimos da mesma conta
    typical = df[~df["is_fraud"]].groupby("conta_origem")["valor"].median()
    df["valor_relativo"] = df["valor"] / df["conta_origem"].map(typical)
    df["dia"] = (df["ocorrida_em"] - df["ocorrida_em"].min()).dt.days
    return df


def _save(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_hours(df: pd.DataFrame, path: Path) -> None:
    normal = df[df["scenario"] == "normal"]
    fig, axes = plt.subplots(1, 5, figsize=(14, 2.8), sharey=True)
    for ax, profile in zip(axes, PROFILE_ORDER, strict=True):
        share = normal.loc[normal["perfil"] == profile, "hora"].value_counts(normalize=True)
        share = share.reindex(range(24), fill_value=0) * 100
        ax.bar(share.index, share.values, width=0.8, color=BLUE)
        ax.set_title(profile.replace("_", " "))
        ax.set_xticks([0, 6, 12, 18, 23])
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("% dos PIX do perfil")
    for ax in axes:
        ax.set_xlabel("hora do dia", color=TEXT_2)
    fig.tight_layout()
    _save(fig, path)


def plot_amounts(df: pd.DataFrame, path: Path) -> None:
    normal = df[df["scenario"] == "normal"]
    data = [normal.loc[normal["perfil"] == p, "valor"] for p in PROFILE_ORDER]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    box = ax.boxplot(
        data,
        orientation="horizontal",
        whis=(5, 95),
        showfliers=False,
        patch_artist=True,
        widths=0.5,
        medianprops={"color": TEXT, "linewidth": 1.5},
        whiskerprops={"color": TEXT_2},
        capprops={"color": TEXT_2},
    )
    for patch in box["boxes"]:
        patch.set(facecolor="#b6d5f8", edgecolor=BLUE)
    for i, values in enumerate(data, start=1):
        ax.annotate(
            f"mediana R$ {values.median():,.0f}".replace(",", "."),
            xy=(values.quantile(0.95), i),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            color=TEXT_2,
            fontsize=9,
        )
    ax.set_yticks(range(1, 6), [p.replace("_", " ") for p in PROFILE_ORDER])
    ax.set_xscale("log")
    ax.set_xlabel("valor do PIX (R$, escala log; caixa = 25–75%, haste = 5–95%)")
    ax.set_title("Valores dos PIX por perfil", loc="left")
    ax.grid(axis="y", visible=False)
    _save(fig, path)


def plot_daily(df: pd.DataFrame, path: Path) -> None:
    daily = df[~df["is_fraud"]].groupby("data").size()
    dates = pd.to_datetime(pd.Series(daily.index))
    payday = dates.dt.day.isin([5, 20]).to_numpy()
    fig, ax = plt.subplots(figsize=(11, 3.4))
    ax.plot(dates, daily.values / 1000, color=BLUE, linewidth=2, label="PIX por dia")
    ax.scatter(
        dates[payday],
        daily.values[payday] / 1000,
        s=36,
        color=ORANGE,
        edgecolor="white",
        linewidth=1.5,
        zorder=3,
        label="dia de pagamento (5 e 20)",
    )
    ax.set_ylabel("mil transações")
    ax.set_title("Volume diário: picos no pagamento, queda aos domingos", loc="left")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.1), ncols=2)
    ax.grid(axis="x", visible=False)
    _save(fig, path)


def plot_relative_amount(df: pd.DataFrame, path: Path) -> None:
    """Valor relativo ao padrão do cliente: fraude e eventos legítimos altos se sobrepõem."""
    groups = [
        ("PIX normal", df["scenario"] == "normal", BLUE),
        (
            "legítimo alto (compra, troca de celular)",
            df["scenario"].isin(["compra_alta", "troca_aparelho_pagamento"]),
            AQUA,
        ),
        ("fraude (saída da vítima)", df["is_fraud"] & (df["fraud_type"] != ANEL_REPASSE), ORANGE),
    ]
    bins = np.logspace(-2, 2.3, 60)
    fig, ax = plt.subplots(figsize=(9, 3.4))
    for label, mask, color in groups:
        values = df.loc[mask, "valor_relativo"].dropna()
        hist, edges = np.histogram(values, bins=bins)
        share = hist / hist.sum() * 100
        ax.stairs(share, edges, color=color, linewidth=2, label=label)
    ax.set_xscale("log")
    ax.set_xlabel("valor ÷ valor mediano do cliente (escala log)")
    ax.set_ylabel("% das transações do grupo")
    ax.set_title("Fraudes são altas para o cliente, mas compras legítimas também", loc="left")
    ax.legend(loc="upper left")
    _save(fig, path)


def plot_fraud_types(df: pd.DataFrame, path: Path) -> pd.DataFrame:
    fraud = df[df["is_fraud"]]
    summary = (
        fraud.groupby("fraud_type")
        .agg(
            transacoes=("id", "size"),
            valor_total=("valor", "sum"),
            valor_mediano=("valor", "median"),
        )
        .sort_values("transacoes")
    )
    fig, axes = plt.subplots(1, 2, figsize=(11, 2.8), sharey=True)
    labels = [t.replace("_", " ") for t in summary.index]
    for ax, column, title, scale in [
        (axes[0], "transacoes", "Transações", 1),
        (axes[1], "valor_total", "Valor total (R$ mil)", 1000),
    ]:
        values = summary[column] / scale
        ax.barh(labels, values, color=BLUE, height=0.6)
        for y, value in enumerate(values):
            ax.annotate(
                f"{value:,.0f}".replace(",", "."),
                xy=(value, y),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
                color=TEXT_2,
                fontsize=9,
            )
        ax.set_title(title, loc="left")
        ax.grid(axis="y", visible=False)
    _save(fig, path)
    return summary.sort_values("transacoes", ascending=False)


def plot_ring(df: pd.DataFrame, ring_accounts: pd.DataFrame, path: Path) -> str:
    """Desenha o anel com mais vítimas: vítimas → primeira camada → segunda camada."""
    ring_tx = df[df["ring_id"].notna()]
    ring_id = ring_tx[ring_tx["fraud_type"] == ANEL_LARANJA].groupby("ring_id").size().idxmax()
    ring_tx = ring_tx[ring_tx["ring_id"] == ring_id]
    members = ring_accounts[ring_accounts["ring_id"] == ring_id]
    layer1 = sorted(members.loc[members["camada"] == 1, "account_id"])
    layer2 = sorted(members.loc[members["camada"] == 2, "account_id"])
    victims = sorted(ring_tx.loc[ring_tx["fraud_type"] == ANEL_LARANJA, "conta_origem"].unique())

    def column(nodes: list[str], x: float) -> dict[str, tuple[float, float]]:
        ys = np.linspace(0, 1, len(nodes)) if len(nodes) > 1 else [0.5]
        return {node: (x, y) for node, y in zip(nodes, ys, strict=True)}

    pos = {**column(victims, 0), **column(layer1, 1), **column(layer2, 2)}
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for row in ring_tx.itertuples():
        (x0, y0), (x1, y1) = pos[row.conta_origem], pos[row.conta_destino]
        ax.plot([x0, x1], [y0, y1], color="#b3b3b3", linewidth=0.7, alpha=0.7, zorder=1)
    for nodes, color, label, size in [
        (victims, BLUE, f"vítimas ({len(victims)}, sem relação entre si)", 30),
        (layer1, ORANGE, f"1ª camada ({len(layer1)} contas recentes)", 90),
        (layer2, AQUA, f"2ª camada ({len(layer2)} agregadoras)", 140),
    ]:
        xs, ys = zip(*(pos[n] for n in nodes), strict=True)
        ax.scatter(
            xs, ys, s=size, color=color, edgecolor="white", linewidth=2, zorder=2, label=label
        )
    received = ring_tx.loc[ring_tx["fraud_type"] == ANEL_LARANJA, "valor"].sum()
    forwarded = ring_tx.loc[ring_tx["fraud_type"] == ANEL_REPASSE, "valor"].sum()
    for x, text in [
        (0, "vítimas"),
        (1, f"recebem R$ {received:,.0f}".replace(",", ".")),
        (2, f"repasse de R$ {forwarded:,.0f}".replace(",", ".")),
    ]:
        ax.text(x, 1.07, text, ha="center", color=TEXT, fontsize=10)
    ax.set_xlim(-0.3, 2.3)
    ax.set_ylim(-0.05, 1.12)
    ax.axis("off")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.12), ncols=3, fontsize=9)
    ax.set_title(
        f"Anel de contas laranja {ring_id}: muitas vítimas → poucas contas novas", loc="left"
    )
    _save(fig, path)
    return str(ring_id)


def _markdown_table(df: pd.DataFrame) -> str:
    header = "| " + " | ".join(df.columns) + " |"
    sep = (
        "|"
        + "|".join("---:" if pd.api.types.is_numeric_dtype(df[c]) else "---" for c in df.columns)
        + "|"
    )
    rows = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([header, sep, *rows])


def _br(value: float, decimals: int = 0) -> str:
    """Número no formato brasileiro (1.234,5)."""
    text = f"{value:,.{decimals}f}"
    return text.replace(",", "_").replace(".", ",").replace("_", ".")


def profile_table(df: pd.DataFrame) -> pd.DataFrame:
    normal = df[df["scenario"] == "normal"]
    n_days = df["data"].nunique()
    rows = []
    for profile in PROFILE_ORDER:
        p = normal[normal["perfil"] == profile]
        senders = df.loc[df["perfil"] == profile, "conta_origem"].nunique()
        night = p["hora"].isin([22, 23, 0, 1, 2, 3, 4, 5]).mean()
        rows.append(
            {
                "perfil": profile.replace("_", " "),
                "clientes ativos": _br(senders),
                "PIX/cliente/dia": _br(len(p) / senders / n_days, 2),
                "valor mediano (R$)": _br(p["valor"].median(), 2),
                "valor p95 (R$)": _br(p["valor"].quantile(0.95), 2),
                "% entre 22h e 6h": _br(100 * night, 1),
            }
        )
    return pd.DataFrame(rows)


def signals_table(df: pd.DataFrame) -> pd.DataFrame:
    """Prévia dos sinais da Fase 2: fraudes diferem, mas não são separáveis por uma regra só."""
    after = df[df["dia"] >= WARMUP_DAYS]
    groups = {
        "normal": after["scenario"] == "normal",
        "legítimo alto": after["scenario"].isin(["compra_alta", "troca_aparelho_pagamento"]),
        "fraude (vítima)": after["is_fraud"] & (after["fraud_type"] != ANEL_REPASSE),
    }
    rows = []
    for name, mask in groups.items():
        g = after[mask]
        rows.append(
            {
                "grupo": name,
                "transações": _br(len(g)),
                "% destinatário novo": _br(100 * g["destinatario_novo"].mean(), 1),
                "valor ÷ mediana do cliente (mediana)": _br(g["valor_relativo"].median(), 1),
                "idade da conta destino (mediana, dias)": _br(
                    g["idade_conta_destino_dias"].median()
                ),
                "% entre 22h e 6h": _br(100 * g["hora"].isin([22, 23, 0, 1, 2, 3, 4, 5]).mean(), 1),
            }
        )
    return pd.DataFrame(rows)


def write_report(df: pd.DataFrame, fraud_summary: pd.DataFrame, ring_id: str, path: Path) -> None:
    fraud_rows = fraud_summary.reset_index()
    fraud_rows = pd.DataFrame(
        {
            "tipo": fraud_rows["fraud_type"],
            "transações": fraud_rows["transacoes"].map(_br),
            "% do total": (100 * fraud_rows["transacoes"] / len(df)).map(lambda v: _br(v, 3)),
            "valor total (R$)": fraud_rows["valor_total"].map(_br),
            "valor mediano (R$)": fraud_rows["valor_mediano"].map(lambda v: _br(v, 2)),
        }
    )
    period = f"{df['ocorrida_em'].min():%d/%m/%Y} a {df['ocorrida_em'].max():%d/%m/%Y}"
    report = f"""# Fase 1: os dados simulados se parecem com comportamento real?

> Gerado por `make analyze` a partir de `data/`. Dados 100% sintéticos.

**Resumo do histórico:** {_br(len(df))} transações de {_br(df["conta_origem"].nunique())} contas,
de {period}. Fraudes: {_br(int(df["is_fraud"].sum()))} transações
({_br(100 * df["is_fraud"].mean(), 3)}%), somando R$ {_br(df.loc[df["is_fraud"], "valor"].sum())}.

## 1. Cada perfil tem a sua rotina

![Horário por perfil](img/fase1_horarios.png)

Aposentados concentram os PIX de manhã, estudantes à noite (inclusive depois das 22h), e
assalariados têm os três picos clássicos: antes do trabalho, almoço e noite.

![Valores por perfil](img/fase1_valores.png)

{_markdown_table(profile_table(df))}

Os valores seguem uma distribuição log-normal: a maioria dos PIX é pequena e há uma cauda longa de
valores altos, como em dados reais de pagamento.

## 2. Sazonalidade

![Volume diário](img/fase1_volume_diario.png)

O volume sobe ~50% nos dias 5 e 20 (pagamento), cai aos domingos e tem picos em datas
comemorativas. Esses ciclos importam para a Fase 6: um alerta de volume precisa comparar com o
mesmo dia da semana, não com a média geral.

## 3. Fraudes injetadas

{_markdown_table(fraud_rows)}

![Fraudes por tipo](img/fase1_fraudes_por_tipo.png)

A taxa de fraude foi aumentada em relação à vida real para haver exemplos suficientes de treino;
isso é documentado e será tratado na Fase 2 (métricas de precisão por faixa e limiar por custo).

## 4. O problema não é trivial (de propósito)

![Valor relativo](img/fase1_valor_relativo.png)

{_markdown_table(signals_table(df))}

*Estatísticas a partir do dia {WARMUP_DAYS}, para que "destinatário novo" não seja inflado pelo
começo do histórico.*

O sinal mais forte é a **idade da conta destino**: fraudes vão para contas de semanas, PIX normais
para contas de anos. Fraudes também vão mais para destinatários novos, acontecem mais de
madrugada e têm valor bem acima do padrão do cliente. Mas nenhum sinal separa sozinho:

- compras legítimas altas ficam *mais* fora do padrão em valor do que as fraudes e vão quase
  sempre para destinatários novos;
- na sequência rápida, só o primeiro PIX vai para um destinatário novo; os seguintes repetem o
  destino e parecem "conhecidos".

Uma regra única ("valor 5× acima da média") bloquearia muitos clientes legítimos e deixaria passar
golpes fracionados. Por isso a Fase 2 combina vários sinais num modelo e escolhe o limiar pelo
custo.

## 5. Um anel de contas laranja

![Anel de laranjas](img/fase1_anel.png)

No anel `{ring_id}`, vítimas sem relação entre si transferem para contas abertas há poucos dias
(1ª camada), que repassam de 80% a 95% do valor em minutos ou horas para poucas contas
agregadoras (2ª camada). O padrão "muitos remetentes distintos → conta nova → repasse rápido" é
o que a Fase 4 vai procurar no grafo de transferências. Comerciantes também recebem de muitos
remetentes, mas têm conta antiga e não repassam: são o contraexemplo natural.
"""
    path.write_text(report, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Gera a análise do histórico simulado.")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--docs", type=Path, default=Path("docs"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    img = args.docs / "img"
    img.mkdir(parents=True, exist_ok=True)
    df = load_data(args.data)
    ring_accounts = pd.read_parquet(args.data / "sim" / "ring_accounts.parquet")

    plot_hours(df, img / "fase1_horarios.png")
    plot_amounts(df, img / "fase1_valores.png")
    plot_daily(df, img / "fase1_volume_diario.png")
    plot_relative_amount(df, img / "fase1_valor_relativo.png")
    fraud_summary = plot_fraud_types(df, img / "fase1_fraudes_por_tipo.png")
    ring_id = plot_ring(df, ring_accounts, img / "fase1_anel.png")
    write_report(df, fraud_summary, ring_id, args.docs / "fase1_analise.md")
    logger.info("Análise gerada em %s", (args.docs / "fase1_analise.md").resolve())


if __name__ == "__main__":
    main()
