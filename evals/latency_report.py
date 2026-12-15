"""Relatório de latência da Fase 3: docs/fase3_latencia.md e docs/img/fase3_*.png

Junta três medições:
1. Tempo por etapa, dentro do processo (sem HTTP), num banco separado do Redis.
2. Teste de carga da API (Locust), lido de data/loadtest/resumo.json.
3. Streaming de ponta a ponta: o que o consumidor gravou em risk.scores e risk.decisions,
   conferido contra o gabarito do tópico sim.ground_truth.

Uso: python -m evals.latency_report [--n 5000]
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psycopg
import redis
from confluent_kafka import OFFSET_BEGINNING, Consumer, TopicPartition

from common.settings import get_settings
from evals.model_report import inteiro, num, pct
from features.online import OnlineFeatureStore
from features.warm import _load_bank
from scoring_api.bands import ORDEM, Bands
from scoring_api.model import load_model
from scoring_api.service import Scorer, load_config

DOCS = Path("docs")
IMG = DOCS / "img"
BENCH_DB = 2
ETAPAS = ["features", "modelo", "explicacao", "estado", "total"]


def bench_in_process(n: int) -> tuple[pd.DataFrame, str]:
    """Pontua n PIX de junho um a um, com estado de verdade, e mede cada etapa."""
    settings = get_settings()
    cfg = load_config()
    model = load_model(cfg["modelo"], settings.mlflow_tracking_uri)
    store = OnlineFeatureStore(redis.Redis.from_url(settings.redis_url, db=BENCH_DB))
    tables = _load_bank(Path("data"))
    cut = pd.Timestamp("2026-06-01", tz="America/Sao_Paulo")
    tx = tables["transactions"]
    store.clear()
    store.load_static(
        tables["accounts"], tables["customers"], tables["devices"], tables["pix_keys"]
    )
    store.warm(tx[tx["ocorrida_em"] < cut])
    scorer = Scorer(store, model, Bands.from_config(cfg["faixas"], model.limiar))
    events = tx[tx["ocorrida_em"] >= cut].sort_values(["ocorrida_em", "id"]).head(n)
    rows = []
    for event in events.itertuples(index=False):
        result = scorer.score(event, origem="benchmark")
        rows.append({**result.etapas_ms, "decisao": result.decisao})
    store.clear()
    return pd.DataFrame(rows), model.versao


def stream_results(conn: psycopg.Connection) -> pd.DataFrame:
    return pd.read_sql(
        """
        SELECT s.transaction_id, s.score, s.latencia_ms, s.pontuado_em, d.decisao
        FROM risk.scores s JOIN risk.decisions d USING (transaction_id)
        """,
        conn,
    )


def ground_truth(ids: set[str], timeout_s: float = 60) -> pd.DataFrame:
    """Lê o gabarito do tópico (só para avaliação; o score nunca o vê)."""
    settings = get_settings()
    consumer = Consumer(
        {
            "bootstrap.servers": settings.kafka_bootstrap_servers,
            "group.id": f"relatorio-{time.time_ns()}",
            "enable.auto.commit": False,
            "auto.offset.reset": "earliest",
        }
    )
    meta = consumer.list_topics("sim.ground_truth", timeout=10).topics["sim.ground_truth"]
    # Do primeiro offset disponível (a retenção pode já ter apagado o início do tópico)
    parts = [TopicPartition("sim.ground_truth", p, OFFSET_BEGINNING) for p in meta.partitions]
    consumer.assign(parts)
    marks = {p.partition: consumer.get_watermark_offsets(p, timeout=10) for p in parts}
    ends = {p: high for p, (_, high) in marks.items()}
    found: dict[str, dict] = {}
    done: set[int] = {p for p, (low, high) in marks.items() if high <= low}
    deadline = time.time() + timeout_s
    while len(done) < len(parts) and time.time() < deadline:
        for msg in consumer.consume(num_messages=2_000, timeout=1.0):
            if msg.error():
                continue
            label = json.loads(msg.value())
            if label["transaction_id"] in ids:
                found[label["transaction_id"]] = label
            if msg.offset() >= ends[msg.partition()] - 1:
                done.add(msg.partition())
    consumer.close()
    return pd.DataFrame(found.values())


def ms(x: float) -> str:
    return f"{num(x, 1)} ms" if x >= 1 else f"{num(x, 2)} ms"


def plot_stages(bench: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 3.6))
    labels = ["features (Redis)", "modelo", "explicação (SHAP)", "estado (Redis)", "total"]
    stats = [bench[e].quantile([0.5, 0.95, 0.99]).to_numpy() for e in ETAPAS]
    y = np.arange(len(ETAPAS))
    for i, (q, label, color) in enumerate(
        zip([0, 1, 2], ["p50", "p95", "p99"], ["#2f6db5", "#7ea6d8", "#c9d9ee"], strict=True)
    ):
        ax.barh(y + (i - 1) * 0.26, [s[q] for s in stats], height=0.24, label=label, color=color)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("milissegundos por PIX")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Tempo por etapa do score (dentro do processo)", loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_load(summary: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for label, levels in summary.items():
        df = pd.DataFrame(levels)
        axes[0].plot(df["usuarios"], df["por_segundo"], marker="o", label=label)
        axes[1].plot(df["usuarios"], df["p95_ms"], marker="o", label=label)
    axes[0].set_title("Vazão (PIX/s)", loc="left")
    axes[1].set_title("Latência p95 (ms)", loc="left")
    for ax in axes:
        ax.set_xlabel("usuários simultâneos")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Relatório de latência da Fase 3.")
    parser.add_argument("--n", type=int, default=5_000)
    args = parser.parse_args()
    IMG.mkdir(parents=True, exist_ok=True)

    bench, versao = bench_in_process(args.n)
    plot_stages(bench, IMG / "fase3_etapas.png")
    summary = json.loads(Path("data/loadtest/resumo.json").read_text(encoding="utf-8"))
    plot_load(summary, IMG / "fase3_carga.png")

    with psycopg.connect(get_settings().postgres_conninfo) as conn:
        stream = stream_results(conn)
    truth = ground_truth(set(stream["transaction_id"])) if len(stream) else pd.DataFrame()
    if len(truth):
        stream = stream.merge(truth[["transaction_id", "is_fraud", "fraud_type"]], how="left")
    stream["is_fraud"] = stream.get("is_fraud", pd.Series(False, index=stream.index))
    stream["is_fraud"] = stream["is_fraud"].fillna(False).astype(bool)
    span = (stream["pontuado_em"].max() - stream["pontuado_em"].min()).total_seconds()

    lines = [
        "# Fase 3: latência do score em tempo real",
        "",
        f"Gerado por `make latency-report` em {datetime.now():%d/%m/%Y %H:%M}, com o modelo "
        f"versão {versao}. Tudo roda num notebook (Windows, Docker Desktop): API, Redis, "
        "Redpanda, Postgres e o próprio gerador de carga disputam a mesma CPU.",
        "",
        "## 1. Tempo por etapa (dentro do processo, sem HTTP)",
        "",
        f"{inteiro(len(bench))} PIX de junho pontuados um a um, com o estado do Redis "
        "aquecido até 31/05 e atualizado a cada PIX.",
        "",
        "| Etapa | p50 | p95 | p99 |",
        "|---|---:|---:|---:|",
    ]
    nomes = {
        "features": "Features (1 ida ao Redis)",
        "modelo": "Modelo (LightGBM)",
        "explicacao": "Explicação (SHAP, só se não aprovar)",
        "estado": "Atualizar o estado (1 ida ao Redis)",
        "total": "**Total**",
    }
    for e in ETAPAS:
        q = bench[e].quantile([0.5, 0.95, 0.99])
        lines.append(f"| {nomes[e]} | {ms(q[0.5])} | {ms(q[0.95])} | {ms(q[0.99])} |")
    lines += ["", "![Tempo por etapa](img/fase3_etapas.png)", ""]

    lines += [
        "## 2. Teste de carga da API (Locust)",
        "",
        "Cada usuário virtual manda um PIX, espera a resposta e manda o próximo, sem pausa. "
        "O teste usa `atualizar_estado=false` para não mexer nas janelas das contas.",
        "",
        "| API | Usuários | Requisições | Falhas | PIX/s | p50 | p95 | p99 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, levels in summary.items():
        for lv in levels:
            lines.append(
                f"| {label} | {lv['usuarios']} | {inteiro(lv['requisicoes'])} | {lv['falhas']} "
                f"| {num(lv['por_segundo'], 0)} | {num(lv['p50_ms'], 0)} ms "
                f"| {num(lv['p95_ms'], 0)} ms | {num(lv['p99_ms'], 0)} ms |"
            )
    lines += ["", "![Carga](img/fase3_carga.png)", ""]

    lines += [
        "## 3. Streaming de ponta a ponta",
        "",
        f"O simulador publicou PIX em `pix.transactions`; o consumidor pontuou "
        f"{inteiro(len(stream))}, publicou as decisões em `pix.decisions` e gravou "
        "`risk.scores` e `risk.decisions`.",
        "",
        f"- Vazão do consumidor (1 processo): **{num(len(stream) / span, 0)} PIX/s** "
        f"({inteiro(len(stream))} em {num(span, 0)} s)",
        f"- Tempo de score por PIX: p50 {ms(stream['latencia_ms'].quantile(0.5))}, "
        f"p95 {ms(stream['latencia_ms'].quantile(0.95))}, "
        f"p99 {ms(stream['latencia_ms'].quantile(0.99))}",
        "",
        "| Decisão | PIX | Fraudes (gabarito) | Parte que era fraude |",
        "|---|---:|---:|---:|",
    ]
    for d in ORDEM:
        sub = stream[stream["decisao"] == d]
        frac = sub["is_fraud"].mean() if len(sub) else 0.0
        lines.append(
            f"| {d} | {inteiro(len(sub))} | {inteiro(sub['is_fraud'].sum())} | {pct(frac)} |"
        )
    frauds = stream["is_fraud"].sum()
    caught = stream.loc[stream["decisao"] != "aprovar", "is_fraud"].sum()
    lines += [
        "",
        f"Das {inteiro(frauds)} fraudes do trecho, {inteiro(caught)} não foram aprovadas direto "
        f"({pct(caught / frauds if frauds else 0)}). O gabarito vem do tópico `sim.ground_truth` "
        "e só é lido aqui, para avaliar; o score nunca o vê.",
        "",
        "Amostra pequena: 20 mil PIX são poucas horas do calendário simulado. A medida de "
        "qualidade do modelo continua sendo a da Fase 2 (junho inteiro, "
        "`docs/fase2_avaliacao.md`); este trecho só mostra que o caminho em tempo real "
        "decide como o modelo treinado.",
        "",
    ]
    (DOCS / "fase3_latencia.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
