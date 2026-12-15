"""Features em tempo real, guardadas no Redis.

Calcula as mesmas 24 features de `features/historical.py`, mas um PIX por vez, no momento em
que ele chega. O contrato é o mesmo (`features/spec.py`), e um teste compara as duas versões
linha a linha: se o cálculo em produção divergir do treino, o modelo erra sem avisar.

Estado no Redis (prefixo `sp:`), por conta:
- `o:{conta}:tx`   PIX enviados nos últimos 30 dias (ZSET, nota = instante em ms)
- `o:{conta}:st`   contagem, soma e soma dos quadrados do log do valor; PIX por bloco de 3 h
- `o:{conta}:dst`  destinatários já usados (SET)
- `o:{conta}:dev`  dispositivos já usados (SET)
- `d:{conta}:rx`   PIX recebidos nas últimas 24 h (ZSET)
- `d:{conta}:snd`  último PIX de cada pagador nas últimas 24 h (ZSET)
Cadastro (estático): `acc:{conta}`, `chave:{chave}`, `disp:{dispositivo}`.
Anéis (Fase 4): `anel` (HASH conta -> instante em ms em que a detecção diária a marcou).

Cada PIX custa duas idas ao Redis: uma leitura (pipeline) e uma escrita (pipeline).
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import redis

from features.historical import DAY_MS, WINDOWS_MS
from features.spec import FEATURE_COLUMNS

TZ = ZoneInfo("America/Sao_Paulo")  # o histórico usa o fuso do banco simulado
PREFIX = "sp:"
KEEP_ORIGIN_MS = WINDOWS_MS["30d"]
KEEP_DEST_MS = DAY_MS
CHUNK = 2_000
SEEN_TTL_S = 3 * 86_400  # janela para reconhecer um PIX reprocessado


@dataclass(frozen=True)
class Tx:
    """O mínimo de um PIX que o cálculo precisa (vem do evento do tópico ou do histórico)."""

    id: str
    t_ms: int
    conta_origem: str
    conta_destino: str
    chave_destino: str
    valor: float
    device_id: str

    @classmethod
    def from_event(cls, event) -> Tx:  # PixTransactionEvent ou objeto com os mesmos campos
        return cls(
            id=event.id,
            t_ms=epoch_ms(event.ocorrida_em),
            conta_origem=event.conta_origem,
            conta_destino=event.conta_destino,
            chave_destino=event.chave_destino,
            valor=float(event.valor),
            device_id=event.device_id,
        )


def epoch_ms(value: datetime | pd.Timestamp) -> int:
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        raise ValueError("ocorrida_em precisa ter fuso horário")
    return ts.value // 1_000_000


def _us(series: pd.Series) -> pd.Series:
    """Microssegundos desde 1970: exato para as datas do cadastro."""
    return series.dt.tz_convert("UTC").astype("datetime64[us, UTC]").astype("int64")


def k(*parts: str) -> str:
    return PREFIX + ":".join(parts)


def _block(t_ms: int) -> int:
    return datetime.fromtimestamp(t_ms / 1000, TZ).hour // 3


def _member(tx_id: str, valor: float) -> str:
    return f"{tx_id}|{float(valor)!r}"


def _sum_values(members: Iterable[bytes | str]) -> tuple[int, float]:
    n, total = 0, 0.0
    for m in members:
        text = m.decode() if isinstance(m, bytes) else m
        total += float(text.rsplit("|", 1)[1])
        n += 1
    return n, total


def _f(value: bytes | str | None) -> float:
    return math.nan if value is None else float(value)


class OnlineFeatureStore:
    def __init__(self, client: redis.Redis) -> None:
        self.r = client

    # ------------------------------------------------------------------ cadastro e aquecimento
    def load_static(
        self,
        accounts: pd.DataFrame,
        customers: pd.DataFrame,
        devices: pd.DataFrame,
        pix_keys: pd.DataFrame,
    ) -> int:
        """Grava o cadastro: conta (com perfil e renda do cliente), chaves e dispositivos."""
        acc = accounts.merge(
            customers[["id", "perfil", "renda_mensal"]].rename(columns={"id": "customer_id"}),
            on="customer_id",
            how="left",
        )
        acc_us = _us(acc["aberta_em"])
        keys_us = _us(pix_keys["criada_em"])
        dev_us = _us(devices["primeiro_uso"])
        pipe = self.r.pipeline(transaction=False)
        written = 0
        for i, (acc_id, aberta, perfil, renda) in enumerate(
            zip(acc["id"], acc_us, acc["perfil"], acc["renda_mensal"], strict=True)
        ):
            pipe.hset(
                k("acc", acc_id),
                mapping={"aberta_us": int(aberta), "perfil": perfil, "renda": repr(float(renda))},
            )
            written += 1
            if i % CHUNK == 0:
                pipe.execute()
        for chave, criada in zip(pix_keys["chave"], keys_us, strict=True):
            pipe.set(k("chave", chave), int(criada))
            written += 1
        for dev_id, primeiro in zip(devices["id"], dev_us, strict=True):
            pipe.set(k("disp", dev_id), int(primeiro))
            written += 1
        pipe.execute()
        return written

    def warm(self, tx: pd.DataFrame) -> int:
        """Monta o estado como se todos os PIX de `tx` já tivessem passado pelo score.

        Vetorizado a partir do histórico, em vez de reprocessar PIX por PIX. `tx` precisa ser
        o histórico completo até o instante de corte (as contagens são desde sempre).
        """
        if tx.empty:
            return 0
        df = tx.sort_values(["ocorrida_em", "id"], kind="stable").reset_index(drop=True)
        t_ms = df["ocorrida_em"].dt.tz_convert("UTC").astype("int64").to_numpy() // 1_000_000
        end_ms = int(t_ms.max())
        log_v = np.log1p(df["valor"].to_numpy(dtype=float))
        block = df["ocorrida_em"].dt.tz_convert(TZ).dt.hour.to_numpy() // 3
        df = df.assign(t_ms=t_ms, log_v=log_v, log_v2=log_v**2, block=block)
        pipe = self.r.pipeline(transaction=False)
        ops = 0

        def flush_if_needed() -> None:
            nonlocal ops
            ops += 1
            if ops % CHUNK == 0:
                pipe.execute()

        stats = df.groupby("conta_origem", sort=False).agg(
            n=("id", "size"), s=("log_v", "sum"), ss=("log_v2", "sum")
        )
        blocks = df.groupby(["conta_origem", "block"], sort=False).size()
        for conta, row in stats.iterrows():
            pipe.hset(
                k("o", conta, "st"),
                mapping={
                    "n": int(row["n"]),
                    "s": repr(float(row["s"])),
                    "ss": repr(float(row["ss"])),
                },
            )
            flush_if_needed()
        for (conta, b), count in blocks.items():
            pipe.hset(k("o", conta, "st"), f"b{b}", int(count))
            flush_if_needed()

        for conta, group in df.groupby("conta_origem", sort=False):
            pipe.sadd(k("o", conta, "dst"), *group["conta_destino"].unique())
            pipe.sadd(k("o", conta, "dev"), *group["device_id"].unique())
            flush_if_needed()

        recent = df[df["t_ms"] > end_ms - KEEP_ORIGIN_MS]
        for conta, group in recent.groupby("conta_origem", sort=False):
            members = {
                _member(i, v): t
                for i, v, t in zip(group["id"], group["valor"], group["t_ms"], strict=True)
            }
            pipe.zadd(k("o", conta, "tx"), members)
            flush_if_needed()

        last_day = df[df["t_ms"] > end_ms - KEEP_DEST_MS]
        for conta, group in last_day.groupby("conta_destino", sort=False):
            members = {
                _member(i, v): t
                for i, v, t in zip(group["id"], group["valor"], group["t_ms"], strict=True)
            }
            pipe.zadd(k("d", conta, "rx"), members)
            senders = group.groupby("conta_origem")["t_ms"].max()
            pipe.zadd(k("d", conta, "snd"), {o: int(t) for o, t in senders.items()})
            flush_if_needed()
        pipe.execute()
        return len(df)

    def load_ring_marks(self, marks: pd.Series) -> int:
        """Contas marcadas pela detecção de anéis (conta -> instante da marcação).

        Guardar o instante, e não só a conta, faz a feature valer apenas para PIX posteriores
        à marcação, igual ao treino.
        """
        if marks.empty:
            return 0
        ms = marks.dt.tz_convert("UTC").astype("datetime64[ms, UTC]").astype("int64")
        self.r.hset(k("anel"), mapping={conta: int(t) for conta, t in ms.items()})
        return len(ms)

    def mark_warm(self, n_pix: int) -> None:
        """Marca que o cadastro e o histórico foram carregados (ver `is_warm`)."""
        self.r.set(k("aquecido"), n_pix)

    def is_warm(self) -> bool:
        """Sem aquecimento, toda conta parece nova e o score sai errado sem dar erro.

        Aconteceu na Fase 5: o Redis reiniciou sem persistência e o consumidor pontuou milhares
        de PIX com o cadastro vazio. Agora a API e o consumidor recusam começar nesse estado.
        """
        return bool(self.r.exists(k("aquecido")))

    def clear(self) -> None:
        for key in self.r.scan_iter(match=PREFIX + "*", count=10_000):
            self.r.delete(key)

    # ------------------------------------------------------------------ tempo real
    def compute(self, tx: Tx) -> dict[str, float | int | str | None]:
        """Features do PIX com o estado atual (só o passado). Não altera nada."""
        return self._read(tx, claim=False)[0]

    def compute_and_claim(self, tx: Tx) -> tuple[dict[str, float | int | str | None], bool]:
        """Como `compute`, e marca o PIX como visto na mesma ida ao Redis.

        Devolve False se o PIX já tinha passado por aqui (reprocessamento depois de uma
        queda): nesse caso o estado não deve ser atualizado de novo.
        """
        return self._read(tx, claim=True)

    def _read(self, tx: Tx, claim: bool) -> tuple[dict[str, float | int | str | None], bool]:
        t = tx.t_ms
        block = _block(t)
        p = self.r.pipeline(transaction=False)
        p.hmget(k("acc", tx.conta_origem), "aberta_us", "perfil", "renda")
        p.hget(k("acc", tx.conta_destino), "aberta_us")
        p.get(k("chave", tx.chave_destino))
        p.get(k("disp", tx.device_id))
        p.hmget(k("o", tx.conta_origem, "st"), "n", "s", "ss", f"b{block}")
        p.sismember(k("o", tx.conta_origem, "dst"), tx.conta_destino)
        p.sismember(k("o", tx.conta_origem, "dev"), tx.device_id)
        p.zrangebyscore(k("o", tx.conta_origem, "tx"), f"({t - KEEP_ORIGIN_MS}", t, withscores=True)
        p.zrangebyscore(k("d", tx.conta_destino, "rx"), f"({t - KEEP_DEST_MS}", t)
        p.zcount(k("d", tx.conta_destino, "snd"), f"({t - KEEP_DEST_MS}", t)
        p.zscore(k("d", tx.conta_destino, "snd"), tx.conta_origem)
        p.hget(k("anel"), tx.conta_destino)
        if claim:
            p.set(k("visto", tx.id), 1, nx=True, ex=SEEN_TTL_S)
        results = p.execute()
        is_new = bool(results.pop()) if claim else True
        (
            (aberta_o, perfil, renda),
            aberta_d,
            chave_us,
            disp_us,
            (n_raw, s_raw, ss_raw, b_raw),
            known_dest,
            known_dev,
            sent,
            received,
            senders,
            sender_last,
            ring_mark,
        ) = results

        t_us = t * 1000
        valor = tx.valor
        log_v = math.log1p(valor)
        n_prev = int(n_raw or 0)
        mean = float(s_raw) / n_prev if n_prev > 0 else math.nan
        if n_prev > 1:
            var = float(ss_raw) / n_prev - mean**2
            std = math.sqrt(max(var, 0.0))
        else:
            std = math.nan

        feats: dict[str, float | int | str | None] = {
            "perfil": perfil.decode() if isinstance(perfil, bytes) else perfil,
            "valor": valor,
            "valor_sobre_renda": valor / _f(renda),
            "idade_conta_origem_dias": (t_us - _f(aberta_o)) / 86_400e6,
            "valor_sobre_media_cliente": valor / math.expm1(mean) if n_prev > 0 else math.nan,
            "valor_z_cliente": (log_v - mean) / (std + 0.25),
            "destinatario_novo": 0 if known_dest else 1,
            "idade_conta_destino_dias": (t_us - _f(aberta_d)) / 86_400e6,
            "idade_chave_destino_dias": (t_us - _f(chave_us)) / 86_400e6,
            "frac_historico_mesmo_horario": int(b_raw or 0) / n_prev if n_prev > 0 else math.nan,
            "hora": datetime.fromtimestamp(t / 1000, TZ).hour,
            "idade_dispositivo_horas": (t_us - _f(disp_us)) / 3_600e6,
            "dispositivo_primeira_vez": 0 if known_dev else 1,
        }
        for name, width in WINDOWS_MS.items():
            in_window = [m for m, score in sent if score > t - width]
            n, total = _sum_values(in_window)
            feats[f"n_pix_{name}"] = n
            feats[f"valor_pix_{name}"] = total
        n_rx, total_rx = _sum_values(received)
        feats["n_recebidos_destino_24h"] = n_rx + 1
        feats["valor_recebido_destino_24h"] = total_rx + valor
        already = sender_last is not None and sender_last > t - KEEP_DEST_MS
        feats["remetentes_distintos_destino_24h"] = int(senders) + (0 if already else 1)
        feats["destino_em_anel"] = 1 if ring_mark is not None and int(ring_mark) <= t else 0
        return {name: feats[name] for name in FEATURE_COLUMNS}, is_new

    def update(self, tx: Tx) -> None:
        """Registra o PIX no estado, depois do score."""
        t = tx.t_ms
        log_v = math.log1p(tx.valor)
        member = _member(tx.id, tx.valor)
        o_tx, o_st = k("o", tx.conta_origem, "tx"), k("o", tx.conta_origem, "st")
        d_rx, d_snd = k("d", tx.conta_destino, "rx"), k("d", tx.conta_destino, "snd")
        p = self.r.pipeline(transaction=True)
        p.zadd(o_tx, {member: t})
        p.zremrangebyscore(o_tx, "-inf", t - KEEP_ORIGIN_MS)
        p.hincrby(o_st, "n", 1)
        p.hincrbyfloat(o_st, "s", log_v)
        p.hincrbyfloat(o_st, "ss", log_v**2)
        p.hincrby(o_st, f"b{_block(t)}", 1)
        p.sadd(k("o", tx.conta_origem, "dst"), tx.conta_destino)
        p.sadd(k("o", tx.conta_origem, "dev"), tx.device_id)
        p.zadd(d_rx, {member: t})
        p.zremrangebyscore(d_rx, "-inf", t - KEEP_DEST_MS)
        p.zadd(d_snd, {tx.conta_origem: t}, gt=True)
        p.zremrangebyscore(d_snd, "-inf", t - KEEP_DEST_MS)
        p.execute()
