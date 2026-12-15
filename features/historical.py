"""Features históricas, calculadas como se cada PIX estivesse sendo pontuado na hora.

Regra de ouro: a linha de um PIX só usa o que aconteceu **antes** dele (ou junto com ele, no
caso das janelas que incluem a própria transação). Nada do futuro e nada do gabarito.
A Fase 3 recalcula as mesmas features em tempo real no Redis; as definições ficam em
`features/spec.py` para as duas versões seguirem o mesmo contrato.

Uso: python -m features.historical  (lê data/bank/*.parquet e grava data/features/features.parquet)
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from features.spec import FEATURE_COLUMNS

DAY_MS = 86_400_000
WINDOWS_MS = {"5min": 5 * 60_000, "1h": 3_600_000, "24h": DAY_MS, "30d": 30 * DAY_MS}
# Folga para montar uma chave única (grupo, tempo) em int64: ms desde 1970 cabem em 10^13.
_GROUP_STRIDE = 10**13


def _epoch_ms(ts: pd.Series) -> np.ndarray:
    return ts.dt.tz_convert("UTC").astype("int64").to_numpy() // 1_000_000


def _days_between(later: pd.Series, earlier: pd.Series) -> np.ndarray:
    return ((later - earlier).dt.total_seconds() / 86_400).to_numpy()


def window_stats(group: np.ndarray, t_ms: np.ndarray, value: np.ndarray, width_ms: int):
    """Quantidade e soma das linhas **anteriores** do mesmo grupo em (t - largura, t].

    Exige as linhas ordenadas por (grupo, tempo). Usa busca binária numa chave única
    grupo × tempo, em vez de um laço por transação.
    """
    key = group.astype(np.int64) * _GROUP_STRIDE + t_ms
    left = np.searchsorted(key, key - width_ms, side="right")
    idx = np.arange(len(key))
    csum = np.concatenate([[0.0], np.cumsum(value)])
    return idx - left, csum[idx] - csum[left]


def distinct_senders(dest: np.ndarray, origin: np.ndarray, t_ms: np.ndarray, width_ms: int):
    """Remetentes distintos de cada conta destino em (t - largura, t], incluindo o PIX atual.

    Varredura por eventos: cada PIX abre um intervalo [t, fim) para o par (destino, origem),
    em que fim = o próximo PIX do mesmo par ou t + largura, o que vier antes. O número de
    intervalos abertos no instante t é a quantidade de remetentes distintos na janela.
    Devolve os valores na ordem original das linhas.
    """
    n = len(dest)
    order = np.lexsort((t_ms, origin, dest))
    d, o, t = dest[order], origin[order], t_ms[order]
    same_pair_next = np.zeros(n, dtype=bool)
    same_pair_next[:-1] = (d[1:] == d[:-1]) & (o[1:] == o[:-1])
    next_t = np.where(same_pair_next, np.roll(t, -1), np.iinfo(np.int64).max)
    end = np.minimum(t + width_ms, next_t)

    # Eventos: fim (-1, prioridade 0), início (+1, prioridade 1), consulta (0, prioridade 2).
    ev_dest = np.concatenate([d, d, d])
    ev_time = np.concatenate([end, t, t])
    ev_prio = np.concatenate([np.zeros(n), np.ones(n), np.full(n, 2)]).astype(np.int8)
    ev_delta = np.concatenate([-np.ones(n), np.ones(n), np.zeros(n)]).astype(np.int64)
    ev_row = np.concatenate([np.full(n, -1), np.full(n, -1), order])

    ev_order = np.lexsort((ev_prio, ev_time, ev_dest))
    running = np.cumsum(ev_delta[ev_order])
    is_query = ev_prio[ev_order] == 2
    out = np.empty(n, dtype=np.int64)
    out[ev_row[ev_order][is_query]] = running[is_query]
    return out


def ring_flag(t: pd.Series, dest: pd.Series, ring_marks: pd.Series | None) -> np.ndarray:
    """1 se a conta destino foi marcada como parte de um anel antes do PIX (Fase 4).

    `ring_marks`: conta -> instante em que a detecção diária a marcou. Sem marcações
    (detecção ainda não rodada), a feature fica zerada.
    """
    if ring_marks is None or ring_marks.empty:
        return np.zeros(len(t), dtype=np.int8)
    marked_at = dest.map(ring_marks)
    return (marked_at.notna() & (marked_at <= t)).to_numpy().astype(np.int8)


def build_features(
    tx: pd.DataFrame,
    accounts: pd.DataFrame,
    customers: pd.DataFrame,
    devices: pd.DataFrame,
    pix_keys: pd.DataFrame,
    ring_marks: pd.Series | None = None,
) -> pd.DataFrame:
    """Uma linha por transação, com as colunas de `FEATURE_COLUMNS` e as chaves para junção."""
    df = tx.sort_values(["ocorrida_em", "id"], kind="stable").reset_index(drop=True)
    t = df["ocorrida_em"]
    t_ms = _epoch_ms(t)
    valor = df["valor"].to_numpy(dtype=float)

    acc = accounts.set_index("id")
    cust = customers.set_index("id")
    customer_id = df["conta_origem"].map(acc["customer_id"])
    out = pd.DataFrame({"transaction_id": df["id"], "ocorrida_em": t})

    # Quem está pagando
    out["perfil"] = customer_id.map(cust["perfil"]).astype("category")
    renda = customer_id.map(cust["renda_mensal"]).to_numpy(dtype=float)
    out["valor"] = valor
    out["valor_sobre_renda"] = valor / renda
    out["idade_conta_origem_dias"] = _days_between(t, df["conta_origem"].map(acc["aberta_em"]))

    # Valor em relação ao histórico do próprio cliente (só PIX anteriores), em escala log
    by_origin = df.groupby("conta_origem", sort=False)
    n_prev = by_origin.cumcount().to_numpy()
    log_v = np.log1p(valor)
    by_origin_log = pd.Series(log_v).groupby(df["conta_origem"], sort=False)
    s_prev = by_origin_log.cumsum().to_numpy() - log_v
    ss_prev = (
        pd.Series(log_v**2).groupby(df["conta_origem"], sort=False).cumsum().to_numpy() - log_v**2
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_prev = np.where(n_prev > 0, s_prev / n_prev, np.nan)
        var_prev = np.where(n_prev > 1, ss_prev / n_prev - mean_prev**2, np.nan)
    std_prev = np.sqrt(np.clip(var_prev, 0, None))
    out["valor_sobre_media_cliente"] = valor / np.expm1(mean_prev)
    out["valor_z_cliente"] = (log_v - mean_prev) / (std_prev + 0.25)

    # Destinatário e conta destino
    out["destinatario_novo"] = (
        df.groupby(["conta_origem", "conta_destino"], sort=False).cumcount().to_numpy() == 0
    ).astype(np.int8)
    out["idade_conta_destino_dias"] = _days_between(t, df["conta_destino"].map(acc["aberta_em"]))
    keys = pix_keys.set_index("chave")["criada_em"]
    out["idade_chave_destino_dias"] = _days_between(t, df["chave_destino"].map(keys))

    # Horário: parte do histórico do cliente feita no mesmo bloco de 3 horas
    hour = t.dt.hour.to_numpy()
    block = hour // 3
    same_block_prev = df.groupby([df["conta_origem"], block], sort=False).cumcount().to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        out["frac_historico_mesmo_horario"] = np.where(n_prev > 0, same_block_prev / n_prev, np.nan)
    out["hora"] = hour

    # Dispositivo
    dev_first = devices.set_index("id")["primeiro_uso"]
    out["idade_dispositivo_horas"] = (
        (t - df["device_id"].map(dev_first)).dt.total_seconds() / 3600
    ).to_numpy()
    out["dispositivo_primeira_vez"] = (
        df.groupby(["conta_origem", "device_id"], sort=False).cumcount().to_numpy() == 0
    ).astype(np.int8)

    # Janelas da conta de origem (PIX anteriores na janela)
    origin_code = pd.factorize(df["conta_origem"])[0]
    order = np.lexsort((t_ms, origin_code))
    for name, width in WINDOWS_MS.items():
        cnt, total = window_stats(origin_code[order], t_ms[order], valor[order], width)
        out.loc[order, f"n_pix_{name}"] = cnt
        out.loc[order, f"valor_pix_{name}"] = total

    # Conta destino: o que ela recebeu nas últimas 24 h (incluindo este PIX)
    dest_code = pd.factorize(df["conta_destino"])[0]
    order_d = np.lexsort((t_ms, dest_code))
    cnt_d, total_d = window_stats(dest_code[order_d], t_ms[order_d], valor[order_d], DAY_MS)
    out.loc[order_d, "n_recebidos_destino_24h"] = cnt_d + 1
    out.loc[order_d, "valor_recebido_destino_24h"] = total_d + valor[order_d]
    out["remetentes_distintos_destino_24h"] = distinct_senders(
        dest_code, origin_code.astype(np.int64), t_ms, DAY_MS
    )

    out["destino_em_anel"] = ring_flag(t, df["conta_destino"], ring_marks)

    for col in ("n_pix_5min", "n_pix_1h", "n_pix_24h", "n_pix_30d", "n_recebidos_destino_24h"):
        out[col] = out[col].astype(np.int64)
    return out[["transaction_id", "ocorrida_em", *FEATURE_COLUMNS]]


def main() -> None:
    parser = argparse.ArgumentParser(description="Calcula as features históricas.")
    parser.add_argument("--data", default="data", type=Path)
    args = parser.parse_args()

    started = time.perf_counter()
    bank = args.data / "bank"
    marks_path = args.data / "graph" / "marcacoes.parquet"
    if marks_path.exists():
        marks = pd.read_parquet(marks_path).set_index("conta")["marcada_em"]
    else:
        marks = None
        print("Sem data/graph/marcacoes.parquet (rode make graph): destino_em_anel fica zerada.")
    feats = build_features(
        pd.read_parquet(bank / "transactions.parquet"),
        pd.read_parquet(bank / "accounts.parquet"),
        pd.read_parquet(bank / "customers.parquet"),
        pd.read_parquet(bank / "devices.parquet"),
        pd.read_parquet(bank / "pix_keys.parquet"),
        marks,
    )
    target = args.data / "features" / "features.parquet"
    target.parent.mkdir(parents=True, exist_ok=True)
    feats.to_parquet(target, index=False)
    elapsed = time.perf_counter() - started
    print(f"{len(feats):,} linhas e {len(FEATURE_COLUMNS)} features em {elapsed:.0f} s -> {target}")


if __name__ == "__main__":
    main()
