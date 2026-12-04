"""Injeção de fraudes, em nível geral, como num material de prevenção.

Duas etapas:
1. Planejamento (na criação do mundo): quem são os laranjas, quando cada anel opera e quais
   clientes viram vítimas em quais dias.
2. Geração (a cada dia): transforma os eventos planejados em transações, com valores, horários
   e destinos, aplicando a mudança de tática a partir da data configurada.

Tipos:
- valor_alto_destino_novo: um PIX muito acima do padrão da vítima para uma conta recente.
- sequencia_rapida: vários PIX em poucos minutos saindo da mesma conta.
- troca_dispositivo: um dispositivo novo aparece e, pouco depois, sai uma transferência alta.
- anel_laranja: contas recentes recebem de várias vítimas sem relação entre si e repassam
  rapidamente para uma segunda camada (os repasses são rotulados `anel_laranja_repasse`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from simulator.behavior import SECONDS_PER_HOUR, sample_seconds
from simulator.config import SimulatorConfig
from simulator.schema import build_rows
from simulator.world import World

VALOR_ALTO = "valor_alto_destino_novo"
SEQUENCIA_RAPIDA = "sequencia_rapida"
TROCA_DISPOSITIVO = "troca_dispositivo"
ANEL_LARANJA = "anel_laranja"
ANEL_REPASSE = "anel_laranja_repasse"
FRAUD_TYPES = (VALOR_ALTO, SEQUENCIA_RAPIDA, TROCA_DISPOSITIVO, ANEL_LARANJA, ANEL_REPASSE)

MULE_RECENT_WINDOW_DAYS = 60
FRAUD_CHANNEL = "app"


@dataclass
class MulePlan:
    """Laranjas planejados, com índices locais (0 = primeiro laranja)."""

    open_day: np.ndarray
    key_day: np.ndarray
    rings: list[tuple[str, np.ndarray, np.ndarray, int, int]]
    pool: np.ndarray


def plan_mules(config: SimulatorConfig, rng: np.random.Generator) -> MulePlan:
    rc = config.fraud.anel_laranja
    horizon = config.horizon_days
    open_days: list[np.ndarray] = []
    key_days: list[np.ndarray] = []
    rings = []
    cursor = 0

    for r in range(rc.n_rings):
        size = int(rng.integers(rc.ring_size[0], rc.ring_size[1] + 1))
        start = int(rng.integers(0, max(1, horizon - rc.active_days[0])))
        end = min(horizon - 1, start + int(rng.integers(rc.active_days[0], rc.active_days[1] + 1)))
        n_first = int(np.clip(round(size * rc.first_layer_share), 1, size - 1))
        # Contas abertas pouco antes de o anel operar; chave PIX criada às vésperas
        opened = start - rng.integers(rc.account_age_days[0], rc.account_age_days[1] + 1, size)
        keys = np.maximum(start - rng.integers(0, 4, size), opened)
        open_days.append(opened)
        key_days.append(keys)
        local = np.arange(cursor, cursor + size)
        rings.append((f"ring_{r:03d}", local[:n_first], local[n_first:], start, end))
        cursor += size

    pool_size = config.fraud.mule_pool_size
    pool_open = rng.integers(-30, horizon, size=pool_size)
    open_days.append(pool_open)
    key_days.append(pool_open)
    pool = np.arange(cursor, cursor + pool_size)

    return MulePlan(
        open_day=np.concatenate(open_days),
        key_day=np.concatenate(key_days),
        rings=rings,
        pool=pool,
    )


def plan_fraud_events(world: World, rng: np.random.Generator) -> pd.DataFrame:
    """Sorteia vítimas e dias de cada golpe. Vítimas são clientes regulares com conta já aberta,
    com peso maior para perfis mais visados (victim_weight)."""
    fc = world.config.fraud
    regular = np.arange(world.n_regular)
    weights = world.profile_victim_weight[world.profile_idx[regular]]
    rates = [
        (VALOR_ALTO, fc.valor_alto_destino_novo.events_per_day),
        (SEQUENCIA_RAPIDA, fc.sequencia_rapida.events_per_day),
        (TROCA_DISPOSITIVO, fc.troca_dispositivo.events_per_day),
    ]
    rows: list[tuple[int, str, int, str | None, str | None]] = []

    def pick_victims(day: int, k: int) -> np.ndarray:
        eligible = world.open_day[regular] < day
        p = weights * eligible
        return rng.choice(regular, size=k, p=p / p.sum())

    for day in range(world.config.horizon_days):
        for fraud_type, rate in rates:
            for victim in pick_victims(day, int(rng.poisson(rate))):
                device = None
                if fraud_type == TROCA_DISPOSITIVO:
                    device = world.register_device(int(victim), day, rng)
                rows.append((day, fraud_type, int(victim), None, device))

    rc = fc.anel_laranja
    for ring in world.rings.values():
        n_victims = int(rng.integers(rc.victims_per_ring[0], rc.victims_per_ring[1] + 1))
        days = np.sort(rng.integers(ring.start_day, ring.end_day + 1, size=n_victims))
        for day in days:
            victim = int(pick_victims(int(day), 1)[0])
            rows.append((int(day), ANEL_LARANJA, victim, ring.ring_id, None))

    columns = ["day", "fraud_type", "victim", "ring_id", "device_id"]
    return pd.DataFrame(rows, columns=columns).sort_values("day", kind="stable")


# ------------------------------------------------------------------------------------------
# Geração diária
# ------------------------------------------------------------------------------------------


def tactic_changed(config: SimulatorConfig, day: int) -> bool:
    tc = config.fraud.tactic_change
    return tc.enabled and day >= config.date_to_day(tc.date)


def _fraud_amount(
    world: World, victim: int, multiplier: tuple[float, float], rng: np.random.Generator
) -> float:
    # Ruído log-normal no multiplicador: evita cortes abruptos e artificiais na distribuição
    amount = world.typical_amount[victim] * rng.uniform(*multiplier) * rng.lognormal(0.0, 0.25)
    return float(min(amount, world.income[victim] * world.config.fraud.max_amount_income_multiple))


def _attack_second(world: World, victim: int, rng: np.random.Generator) -> float:
    """Metade dos golpes no horário habitual da vítima, metade a qualquer hora."""
    if rng.random() < 0.5:
        return float(sample_seconds(world, world.profile_idx[[victim]], rng)[0])
    return float(rng.uniform(0, 24 * SECONDS_PER_HOUR))


def _split(
    world: World, day: int, amount: float, start_second: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Após a mudança de tática, um golpe vira várias transações menores e espaçadas."""
    if not tactic_changed(world.config, day):
        return np.array([amount]), np.array([start_second])
    tc = world.config.fraud.tactic_change
    k = int(rng.integers(tc.split_into[0], tc.split_into[1] + 1))
    gaps = rng.uniform(*tc.spread_minutes, size=k - 1) * 60
    seconds = start_second + np.concatenate([[0.0], np.cumsum(gaps)])
    amounts = amount * tc.amount_factor * rng.uniform(0.8, 1.2, size=k)
    return amounts, seconds


def pick_mules(world: World, day: int, k: int, rng: np.random.Generator) -> np.ndarray:
    """Contas de passagem abertas recentemente (até 60 dias antes do golpe)."""
    opened = world.open_day[world.mule_pool]
    candidates = world.mule_pool[(opened < day) & (opened >= day - MULE_RECENT_WINDOW_DAYS)]
    if candidates.size == 0:
        candidates = world.mule_pool[opened < day]
    return rng.choice(candidates, size=k, replace=candidates.size < k)


def _high_value(
    world: World, event: Any, day: int, devices: np.ndarray, rng: np.random.Generator
) -> pd.DataFrame:
    victim = event.victim
    amount = _fraud_amount(
        world, victim, world.config.fraud.valor_alto_destino_novo.amount_multiplier, rng
    )
    amounts, seconds = _split(world, day, amount, _attack_second(world, victim, rng), rng)
    dest = pick_mules(world, day, amounts.size, rng)
    return build_rows(
        seconds,
        [victim] * amounts.size,
        dest,
        amounts,
        devices[victim],
        FRAUD_CHANNEL,
        VALOR_ALTO,
        fraud_type=VALOR_ALTO,
    )


def _rapid_sequence(
    world: World, event: Any, day: int, devices: np.ndarray, rng: np.random.Generator
) -> pd.DataFrame:
    cfg = world.config.fraud.sequencia_rapida
    victim = event.victim
    n_tx = int(rng.integers(cfg.n_tx[0], cfg.n_tx[1] + 1))
    start = _attack_second(world, victim, rng)
    seconds = start + np.sort(rng.uniform(0, cfg.window_minutes * 60, size=n_tx))
    amounts = np.array(
        [_fraud_amount(world, victim, cfg.amount_multiplier, rng) for _ in range(n_tx)]
    )
    if tactic_changed(world.config, day):
        amounts *= world.config.fraud.tactic_change.amount_factor
    targets = pick_mules(world, day, int(rng.integers(1, 3)), rng)
    dest = rng.choice(targets, size=n_tx)
    return build_rows(
        seconds,
        [victim] * n_tx,
        dest,
        amounts,
        devices[victim],
        FRAUD_CHANNEL,
        SEQUENCIA_RAPIDA,
        fraud_type=SEQUENCIA_RAPIDA,
    )


def _device_takeover(
    world: World, event: Any, day: int, devices: np.ndarray, rng: np.random.Generator
) -> pd.DataFrame:
    cfg = world.config.fraud.troca_dispositivo
    victim = event.victim
    first_use = _attack_second(world, victim, rng)
    start = first_use + rng.uniform(*cfg.delay_minutes) * 60
    amount = _fraud_amount(world, victim, cfg.amount_multiplier, rng)
    amounts, seconds = _split(world, day, amount, start, rng)
    dest = pick_mules(world, day, amounts.size, rng)
    return build_rows(
        seconds,
        [victim] * amounts.size,
        dest,
        amounts,
        event.device_id,
        FRAUD_CHANNEL,
        TROCA_DISPOSITIVO,
        fraud_type=TROCA_DISPOSITIVO,
    )


def _mule_ring(
    world: World, event: Any, day: int, devices: np.ndarray, rng: np.random.Generator
) -> pd.DataFrame:
    cfg = world.config.fraud.anel_laranja
    ring = world.rings[event.ring_id]
    victim = event.victim
    amount = _fraud_amount(world, victim, cfg.amount_multiplier, rng)
    start = rng.uniform(8, 22) * SECONDS_PER_HOUR
    amounts, seconds = _split(world, day, amount, start, rng)
    first_layer = rng.choice(ring.first_layer, size=amounts.size)
    received = build_rows(
        seconds,
        [victim] * amounts.size,
        first_layer,
        amounts,
        devices[victim],
        FRAUD_CHANNEL,
        ANEL_LARANJA,
        fraud_type=ANEL_LARANJA,
        ring_id=ring.ring_id,
    )

    # Repasse rápido de quase tudo o que entrou para a segunda camada
    forward_amounts = amounts * rng.uniform(*cfg.forward_share, size=amounts.size)
    forward_seconds = seconds + rng.uniform(*cfg.forward_delay_minutes, size=amounts.size) * 60
    second_layer = rng.choice(ring.second_layer, size=amounts.size)
    forwarded = build_rows(
        forward_seconds,
        first_layer,
        second_layer,
        forward_amounts,
        devices[first_layer],
        FRAUD_CHANNEL,
        ANEL_REPASSE,
        fraud_type=ANEL_REPASSE,
        ring_id=ring.ring_id,
    )
    return pd.concat([received, forwarded], ignore_index=True)


_GENERATORS = {
    VALOR_ALTO: _high_value,
    SEQUENCIA_RAPIDA: _rapid_sequence,
    TROCA_DISPOSITIVO: _device_takeover,
    ANEL_LARANJA: _mule_ring,
}


def fraud_transactions(
    world: World, day: int, devices: np.ndarray, rng: np.random.Generator
) -> pd.DataFrame:
    events = world.fraud_events_on(day)
    frames = [
        _GENERATORS[event.fraud_type](world, event, day, devices, rng)
        for event in events.itertuples(index=False)
    ]
    if not frames:
        return build_rows([], [], [], [], [], [], "normal")
    return pd.concat(frames, ignore_index=True)
