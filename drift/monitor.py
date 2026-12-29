"""Monitor de deriva: percorre o segundo semestre dia a dia, como se rodasse toda madrugada.

A tática das fraudes muda em 01/08 (simulator/config.yaml). O monitor não sabe disso. Cada
sinal só usa o que já existiria naquele dia, inclusive os rótulos, que chegam com atraso.

Uso: python -m drift.monitor [--sem-banco]
Saídas: data/drift/sinais.parquet, ops.drift_daily, ops.risk_daily, docs/fase6_deriva.md e a figura.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psycopg
import yaml

from common.settings import get_settings
from drift.features_year import OUT as FEATURES_H2
from drift.scores import labeled_transactions, score_file, score_frame
from drift.signals import (
    bin_edges,
    daily_counts,
    first_alarm,
    psi,
    recall_signal,
    rolling_sum,
    volume_signal,
)
from evals.model_report import brl, inteiro, num, pct, save_results
from model.dataset import load_config as load_model_config
from model.dataset import load_dataset
from model.metrics import alert_metrics, pr_auc
from model.train import MODEL_DIR
from scoring_api.model import LoadedModel, _from_dir
from simulator.analysis import BLUE, ORANGE, TEXT_2
from simulator.config import load_config as load_simulator_config

TZ = "America/Sao_Paulo"
CONFIG_PATH = Path(__file__).with_name("config.yaml")
OUT = Path("data/drift/sinais.parquet")
SQL_PATH = Path("infra/postgres/init/006_monitoring.sql")
DOC = Path("docs/fase6_deriva.md")
FIGURE = Path("docs/img/fase6_deriva.png")
NOMES = {
    "psi_todos": "PSI em todos os PIX",
    "psi_alertados": "PSI só nos PIX alertados",
    "volume_alertas": "Volume de alertas (3 desvios)",
    "recall_atrasado": "Recall com rótulos atrasados",
}


def load_config() -> dict[str, Any]:
    return yaml.safe_load(CONFIG_PATH.read_text("utf-8"))


def important_features(model: LoadedModel, n: int) -> list[str]:
    gain = model.booster.feature_importance(importance_type="gain")
    return [model.features[i] for i in np.argsort(-gain)[:n]]


def _numeric(values: pd.Series) -> np.ndarray:
    if isinstance(values.dtype, pd.CategoricalDtype):
        return values.cat.codes.to_numpy(dtype=float)
    return values.to_numpy(dtype=float)


def psi_signals(
    cfg: dict[str, Any],
    features: list[str],
    reference: pd.DataFrame,
    ref_alert: np.ndarray,
    alert: pd.Series,
    days: pd.DatetimeIndex,
) -> pd.DataFrame:
    """PSI diário de cada feature, em todos os PIX e só nos alertados."""
    window = cfg["janela_dias"]
    first_day = days[0]
    rows = []
    for feature in features:
        current = pd.read_parquet(FEATURES_H2, columns=["transaction_id", "ocorrida_em", feature])
        day = (current["ocorrida_em"].dt.tz_localize(None).dt.normalize() - first_day).dt.days
        in_range = ((day >= 0) & (day < len(days))).to_numpy()
        values, day = _numeric(current[feature])[in_range], day.to_numpy()[in_range]
        is_alert = alert.reindex(current["transaction_id"]).to_numpy()[in_range]
        ref_values = _numeric(reference[feature])
        for name, ref, val, d in (
            ("psi_todos", ref_values, values, day),
            ("psi_alertados", ref_values[ref_alert], values[is_alert], day[is_alert]),
        ):
            edges = bin_edges(ref, cfg["faixas"])
            base = daily_counts(ref, np.zeros(len(ref), dtype=np.int64), 1, edges)[0]
            counts = rolling_sum(daily_counts(val, d, len(days), edges), window)
            value = psi(base, counts)
            enough = counts.sum(axis=1) >= cfg["minimo_na_janela"]
            enough[: window - 1] = False
            value = np.where(enough, value, np.nan)
            rows.append(
                pd.DataFrame(
                    {
                        "dia": days,
                        "sinal": name,
                        "feature": feature,
                        "valor": value,
                        "limite": cfg["limite"],
                        "disparou": value > cfg["limite"],
                    }
                )
            )
    return pd.concat(rows, ignore_index=True)


def save_signals(signals: pd.DataFrame, version: str) -> None:
    with psycopg.connect(get_settings().postgres_conninfo, connect_timeout=5) as conn:
        conn.execute(SQL_PATH.read_text("utf-8"))
        conn.execute("DELETE FROM ops.drift_daily WHERE versao_modelo = %s", (version,))
        valid = signals.dropna(subset=["valor"])
        with (
            conn.cursor() as cur,
            cur.copy(
                "COPY ops.drift_daily "
                "(dia, sinal, feature, valor, limite, disparou, versao_modelo) "
                "FROM STDIN"
            ) as copy,
        ):
            for r in valid.itertuples(index=False):
                copy.write_row(
                    (r.dia.date(), r.sinal, r.feature, r.valor, r.limite, bool(r.disparou), version)
                )


def daily_results(df: pd.DataFrame, alert: pd.Series) -> pd.DataFrame:
    """Alertas, acertos e prejuízo por dia."""
    fraud = df["y"] == 1
    frame = pd.DataFrame(
        {
            "transacoes": 1,
            "fraudes": fraud,
            "alertas": alert,
            "fraudes_pegas": alert & fraud,
            "falsos_positivos": alert & ~fraud,
            "prejuizo_evitado": df["prejuizo"].where(alert, 0.0),
            "prejuizo_perdido": df["prejuizo"].where(~alert, 0.0),
        }
    )
    return frame.groupby(df["dia"]).sum()


def save_daily(conn: psycopg.Connection, daily: pd.DataFrame, modelo: str, versao: str) -> None:
    conn.execute("DELETE FROM ops.risk_daily WHERE modelo = %s", (modelo,))
    columns = ", ".join(daily.columns)
    with (
        conn.cursor() as cur,
        cur.copy(f"COPY ops.risk_daily (dia, modelo, versao_modelo, {columns}) FROM STDIN") as copy,
    ):
        for day, *values in daily.itertuples():
            copy.write_row((day.date(), modelo, versao, *values))


def challenger_daily(df: pd.DataFrame, champion: LoadedModel) -> tuple[pd.DataFrame, str] | None:
    """Mesmos números para o desafiante, só no período que ele não viu no treino."""
    folder = MODEL_DIR / "desafiante"
    if not (folder / "modelo.txt").exists():
        return None
    model = _from_dir(folder, None, "local")
    since = pd.Timestamp(load_model_config()["teste_pos_deriva_desde"])
    if model.versao == champion.versao:
        return None
    test = df[df["dia"] >= since]
    alert = score_file(model).reindex(test.index) >= model.limiar
    return daily_results(test, alert), model.versao


def summarize(signals: pd.DataFrame, change: pd.Timestamp) -> pd.DataFrame:
    """Por sinal: alarmes falsos antes da mudança, dias até detectar e dias em alarme depois."""
    rows = []
    for name in NOMES:
        sub = signals[signals["sinal"] == name].dropna(subset=["valor"])
        fired = sub.groupby("dia")["disparou"].any()
        before, after = fired[fired.index < change], fired[fired.index >= change]
        # Um sinal que já estava disparado na véspera não detectou a mudança.
        already = bool(before.iloc[-1])
        rows.append(
            {
                "sinal": name,
                "dias_controle": len(before),
                "alarmes_falsos": int(before.sum()),
                "ja_disparado": already,
                "dias_ate_detectar": None if already else first_alarm(fired, change),
                "dias_depois": len(after),
                "dias_em_alarme": int(after.sum()),
            }
        )
    return pd.DataFrame(rows).set_index("sinal")


def plot(signals: pd.DataFrame, change: pd.Timestamp) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(9, 7.5), sharex=True)
    for ax, name, title in (
        (axes[0], "psi_todos", "PSI em todos os PIX (maior entre as features)"),
        (axes[1], "psi_alertados", "PSI só nos PIX alertados (maior entre as features)"),
    ):
        sub = signals[signals["sinal"] == name].groupby("dia")["valor"].max()
        ax.plot(sub.index, sub, color=BLUE, lw=2)
        ax.axhline(0.2, color=ORANGE, lw=1.2, ls="--")
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_ylim(bottom=0)
    rec = signals[signals["sinal"] == "recall_atrasado"].set_index("dia")
    axes[2].plot(rec.index, rec["valor"], color=BLUE, lw=2)
    axes[2].plot(rec.index, rec["limite"], color=ORANGE, lw=1.2, ls="--")
    axes[2].set_title("Recall com os rótulos já disponíveis no dia", loc="left", fontsize=10)
    axes[2].yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    for ax in axes:
        ax.axvline(change, color=TEXT_2, lw=1)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].annotate(
        "mudança de tática",
        (change, axes[0].get_ylim()[1]),
        xytext=(4, -10),
        textcoords="offset points",
        fontsize=8,
        color=TEXT_2,
    )
    axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%m/%Y"))
    fig.text(0.99, 0.005, "tracejado: limite do alerta", ha="right", fontsize=8, color=TEXT_2)
    fig.tight_layout()
    fig.savefig(FIGURE, dpi=150)
    plt.close(fig)


def monthly_table(df: pd.DataFrame, threshold: float) -> tuple[list[str], list[tuple]]:
    lines = [
        "| Mês | Fraudes | PR-AUC | Recall (qtd) | Recall (R$) | Alertas | Prejuízo que passou |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    metrics = []
    for month, g in df.groupby(df["dia"].dt.strftime("%Y-%m")):
        m = alert_metrics(g["y"], g["alerta"], g["prejuizo"])
        auc = pr_auc(g["y"], g["score"])
        lines.append(
            f"| {month[5:]}/{month[:4]} | {inteiro(g['y'].sum())} | {num(auc)} | "
            f"{pct(m['recall_qtd'])} | {pct(m['recall_valor'])} | {inteiro(m['alertas'])} | "
            f"{brl(m['prejuizo_perdido'])} |"
        )
        metrics += [(f"mes_{month}", "pr_auc", auc)]
        metrics += [
            (f"mes_{month}", k, m[k]) for k in ("recall_qtd", "recall_valor", "prejuizo_perdido")
        ]
    return lines, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Monitor de deriva do segundo semestre.")
    parser.add_argument("--sem-banco", action="store_true")
    args = parser.parse_args()
    cfg = load_config()
    change = pd.Timestamp(load_simulator_config().fraud.tactic_change.date)
    model = _from_dir(MODEL_DIR, None, "local")
    features = important_features(model, cfg["psi"]["features_importantes"])

    df = labeled_transactions().set_index("transaction_id")
    df["dia"] = df["ocorrida_em"].dt.tz_localize(None).dt.normalize()
    df = df[(df["dia"] >= cfg["inicio"]) & (df["dia"] < "2027-01-01")]
    df["score"] = score_file(model).reindex(df.index)
    df["alerta"] = df["score"] >= model.limiar
    days = pd.date_range(df["dia"].min(), df["dia"].max(), freq="D")

    ref = load_dataset()
    start, end = (pd.Timestamp(cfg["referencia"][k], tz=TZ) for k in ("inicio", "fim"))
    ref = ref[(ref["ocorrida_em"] >= start) & (ref["ocorrida_em"] < end)]
    ref_alert = score_frame(model, ref) >= model.limiar
    baseline = float(ref_alert[ref["y"].to_numpy() == 1].mean())

    all_alerts = df["alerta"].reindex(
        pd.read_parquet(FEATURES_H2, columns=["transaction_id"])["transaction_id"],
        fill_value=False,
    )
    signals = [psi_signals(cfg["psi"], features, ref, ref_alert, all_alerts, days)]
    by_day = df.groupby("dia").agg(alertas=("alerta", "sum"), fraudes=("y", "sum"))
    by_day["pegas"] = df[df["alerta"]].groupby("dia")["y"].sum()
    by_day = by_day.reindex(days).fillna(0)
    ref_day = ref["ocorrida_em"].dt.tz_localize(None).dt.normalize()
    past = pd.Series(ref_alert, index=ref_day).groupby(level=0).sum()
    volume = volume_signal(
        pd.concat([past, by_day["alertas"]]).astype(float),
        cfg["volume"]["historico_dias"],
        cfg["volume"]["desvios"],
    ).loc[days]
    perf = cfg["desempenho"]
    recall = recall_signal(
        by_day["fraudes"],
        by_day["pegas"],
        baseline,
        perf["atraso_rotulos_dias"],
        perf["janela_dias"],
        perf["desvios"],
    )
    for name, frame in (("volume_alertas", volume), ("recall_atrasado", recall)):
        signals.append(frame.rename_axis("dia").reset_index().assign(sinal=name, feature=""))
    result = pd.concat(signals, ignore_index=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(OUT, index=False)
    summary = summarize(result, change)
    print(summary.to_string())
    plot(result, change)
    month_lines, metrics = monthly_table(df, model.limiar)
    write_report(result, summary, month_lines, features, baseline, change, model, cfg)
    for name, row in summary.iterrows():
        metrics.append((name, "alarmes_falsos", row["alarmes_falsos"]))
        if pd.notna(row["dias_ate_detectar"]):
            metrics.append((name, "dias_ate_detectar", row["dias_ate_detectar"]))
    if not args.sem_banco:
        save_signals(result, model.versao)
        challenger = challenger_daily(df, model)
        with psycopg.connect(get_settings().postgres_conninfo) as conn:
            save_daily(conn, daily_results(df, df["alerta"]), "campeao", model.versao)
            if challenger:
                save_daily(conn, challenger[0], "desafiante", challenger[1])
        save_results([(f"deriva_{c}", m, v) for c, m, v in metrics], model.versao)
        print("Gravado em ops.drift_daily e evals.results.")


def write_report(result, summary, month_lines, features, baseline, change, model, cfg) -> None:
    def cell(row) -> str:
        if row["ja_disparado"]:
            return "já estava em alarme"
        value = row["dias_ate_detectar"]
        return "não detectou" if pd.isna(value) else f"{int(value)}"

    lines = [
        "# Fase 6: deriva do modelo",
        "",
        f"Gerado por `make drift`. Campeão: versão {model.versao}, limiar {num(model.limiar, 4)}. "
        f"Em {change:%d/%m/%Y} o simulador muda a tática das fraudes: valores menores, espalhados "
        "em mais transações e destinos. O monitor percorre o semestre dia a dia sem saber disso.",
        "",
        "## Quanto o desempenho cai",
        "",
        *month_lines,
        "",
        "## Quem avisa, e quando",
        "",
        "| Sinal | Alarmes falsos em julho | Dias até detectar | Dias em alarme depois |",
        "|---|---:|---:|---:|",
    ]
    for name, row in summary.astype({"dias_ate_detectar": object}).iterrows():
        lines.append(
            f"| {NOMES[name]} | {row['alarmes_falsos']} de {row['dias_controle']} dias | "
            f"{cell(row)} | {row['dias_em_alarme']} de {row['dias_depois']} |"
        )
    perf = cfg["desempenho"]
    lines += [
        "",
        f"![Sinais de deriva](img/{FIGURE.name})",
        "",
        "## Maior PSI de cada feature depois da mudança",
        "",
        "| Feature | Todos os PIX | Só os alertados |",
        "|---|---:|---:|",
    ]
    after = result[(result["dia"] >= change) & (result["feature"] != "")]
    peak = after.pivot_table(index="feature", columns="sinal", values="valor", aggfunc="max")
    for feature in features:
        row = peak.loc[feature]
        lines.append(f"| `{feature}` | {num(row['psi_todos'])} | {num(row['psi_alertados'])} |")
    lines += [
        "",
        "## Como cada sinal é calculado",
        "",
        f"- **Referência:** junho, o mês de teste. Recall de referência: {pct(baseline)}.",
        f"- **PSI:** janela de {cfg['psi']['janela_dias']} dias contra a referência, nas "
        f"{len(features)} features de maior ganho. Alerta acima de {num(cfg['psi']['limite'], 1)}.",
        f"- **Volume:** alertas do dia contra os {cfg['volume']['historico_dias']} dias "
        "anteriores.",
        f"- **Recall:** janela de {perf['janela_dias']} dias, com rótulos que chegam "
        f"{perf['atraso_rotulos_dias']} dias depois. Alerta abaixo da referência menos "
        f"{perf['desvios']} erros-padrão.",
        "",
        "Julho serve de controle: a tática ainda não mudou, então qualquer disparo é alarme falso.",
        "Nos alertados, o PSI disparou no fim de julho pela idade das contas e chaves de destino: "
        "um anel novo começou a operar e mudou a mistura das fraudes, com o modelo indo bem. O "
        "sinal serve para investigar, não para acionar ninguém de madrugada.",
        "",
    ]
    DOC.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
