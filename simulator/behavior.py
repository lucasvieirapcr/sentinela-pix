"""Geração das transações legítimas de um dia.

Para cada cliente, o número de PIX do dia segue uma Poisson cuja taxa é:
    taxa do perfil × atividade do cliente × sazonalidade do dia
A "atividade" (gama com média 1) faz alguns clientes serem bem mais ativos que outros do mesmo
perfil, como na vida real. Horário, destinatário e valor vêm do perfil e da rede de contatos.
Tudo é vetorizado com numpy: um dia inteiro (~17 mil PIX) é gerado de uma vez.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from simulator.config import SimulatorConfig
from simulator.schema import build_rows
from simulator.world import World

SECONDS_PER_HOUR = 3600.0
SECONDS_PER_DAY = 86_400.0


def seasonal_multiplier(config: SimulatorConfig, day: int) -> float:
    """Multiplicador de volume do dia: dia de pagamento × dia da semana × feriados e datas."""
    s = config.seasonality
    current = config.day_to_date(day)
    multiplier = s.weekday_multipliers[current.weekday()]
    if current.day in s.payday_days:
        multiplier *= s.payday_multiplier
    multiplier *= s.holidays.get(current, 1.0)
    return multiplier


def sample_seconds(world: World, profile_idx: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Sorteia o instante do dia (em segundos) a partir dos picos de horário de cada perfil."""
    hours, sds, cdf = world.peak_arrays
    u = rng.random(profile_idx.size)
    component = (u[:, None] > cdf[profile_idx]).sum(axis=1)
    hour = rng.normal(hours[profile_idx, component], sds[profile_idx, component]) % 24
    return hour * SECONDS_PER_HOUR


def sample_channel(world: World, origin: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    ib_share = world.profile_ib_share[world.profile_idx[origin]]
    return np.where(rng.random(origin.size) < ib_share, "internet_banking", "app").astype(object)


def fix_unavailable_destinations(
    world: World, origin: np.ndarray, dest: np.ndarray, day: int, rng: np.random.Generator
) -> np.ndarray:
    """Troca destinos inválidos (conta ainda não aberta ou a própria conta) por um comerciante."""
    dest = dest.copy()
    while True:
        invalid = (world.open_day[dest] > day) | (dest == origin)
        if not invalid.any():
            return dest
        dest[invalid] = rng.choice(world.stable_merchants, size=int(invalid.sum()))


def normal_transactions(
    world: World, day: int, devices: np.ndarray, rng: np.random.Generator
) -> pd.DataFrame:
    b = world.config.behavior
    active = world.open_day <= day
    rates = (
        world.profile_rate[world.profile_idx]
        * world.activity
        * seasonal_multiplier(world.config, day)
        * active
    )
    counts = rng.poisson(rates)
    origin = np.repeat(np.arange(world.n_accounts), counts)
    m = origin.size
    profile = world.profile_idx[origin]
    seconds = sample_seconds(world, profile, rng)

    # Destinatário: contato habitual (pesos Zipf) ou alguém novo (comerciante ou qualquer conta)
    u = rng.random(m)
    rank = (u[:, None] > world.contact_cdf[origin]).sum(axis=1)
    dest_known = world.contacts[origin, rank]
    dest_merchant = rng.choice(world.merchants, size=m, p=world.merchant_probs)
    dest_any = rng.integers(0, world.n_accounts, size=m)
    is_known = rng.random(m) < b.known_recipient_prob
    is_merchant = rng.random(m) < b.new_recipient_merchant_prob
    dest = np.where(is_known, dest_known, np.where(is_merchant, dest_merchant, dest_any))
    dest = fix_unavailable_destinations(world, origin, dest, day, rng)

    # Valor: log-normal em torno do valor típico do cliente, com teto proporcional à renda
    amount = rng.lognormal(
        np.log(world.typical_amount[origin]), world.profile_amount_sigma[profile]
    )
    amount = np.minimum(amount, world.income[origin] * b.max_amount_income_multiple)

    channel = sample_channel(world, origin, rng)
    return build_rows(seconds, origin, dest, amount, devices[origin], channel, "normal")


def recurring_transactions(
    world: World, day: int, devices: np.ndarray, rng: np.random.Generator
) -> pd.DataFrame:
    """Pagamentos de dia fixo (aluguel, escola), pela manhã, com valor quase constante."""
    today = world.config.day_to_date(day)
    rec = world.recurring[world.recurring["day_of_month"] == today.day]
    origin = rec["customer"].to_numpy()
    dest = rec["payee"].to_numpy()
    valid = (world.open_day[origin] <= day) & (world.open_day[dest] <= day)
    origin, dest = origin[valid], dest[valid]
    amount = rec["amount"].to_numpy()[valid] * rng.lognormal(0.0, 0.02, size=origin.size)
    seconds = np.clip(rng.normal(9.0, 1.5, size=origin.size), 6, 22) * SECONDS_PER_HOUR
    channel = sample_channel(world, origin, rng)
    return build_rows(seconds, origin, dest, amount, devices[origin], channel, "recorrente")


def legit_event_transactions(
    world: World, day: int, devices: np.ndarray, rng: np.random.Generator
) -> pd.DataFrame:
    """Eventos legítimos que parecem golpe: valor alto para um comerciante (destinatário novo)."""
    events = world.legit_events_on(day)
    if events.empty:
        return build_rows([], [], [], [], [], [], "normal")
    b = world.config.behavior
    frames = []
    for scenario, group in events.groupby("scenario"):
        origin = group["customer"].to_numpy()
        dest = rng.choice(world.stable_merchants, size=origin.size)
        dest = fix_unavailable_destinations(world, origin, dest, day, rng)
        amount = world.typical_amount[origin] * group["multiplier"].to_numpy()
        amount = np.minimum(amount, world.income[origin] * b.large_event_max_income_multiple)
        seconds = sample_seconds(world, world.profile_idx[origin], rng)
        channel = sample_channel(world, origin, rng)
        frames.append(
            build_rows(seconds, origin, dest, amount, devices[origin], channel, str(scenario))
        )
    return pd.concat(frames, ignore_index=True)
