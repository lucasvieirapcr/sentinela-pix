"""Construção do "mundo" do banco simulado.

O mundo é montado uma única vez a partir da seed: clientes, contas, chaves PIX, dispositivos e,
principalmente, *com quem cada cliente costuma transacionar*. As transações de cada dia
(behavior.py e fraud.py) são geradas em cima dessas relações estáveis. É isso que dá sentido a
features como "destinatário novo" ou "remetentes distintos da conta destino".

Convenção: cada cliente tem exatamente uma conta, e o índice inteiro `i` identifica os dois
(cliente `cli_00000i`, conta `acc_00000i`). Os laranjas vêm depois dos clientes regulares.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
import pandas as pd

from simulator.config import SimulatorConfig

TIMEZONE = "America/Sao_Paulo"
MERCHANT_PROFILE = "pequeno_comerciante"
KEY_TYPES = np.array(["cpf", "email", "telefone", "evp"], dtype=object)
KEY_TYPE_PROBS = np.array([0.35, 0.20, 0.25, 0.20])
MULE_ACTIVITY = 0.3  # laranjas movimentam pouco além dos golpes


@dataclass
class Ring:
    """Anel de contas laranja: a primeira camada recebe das vítimas e repassa para a segunda."""

    ring_id: str
    first_layer: np.ndarray
    second_layer: np.ndarray
    start_day: int
    end_day: int

    @property
    def accounts(self) -> np.ndarray:
        return np.concatenate([self.first_layer, self.second_layer])


@dataclass
class World:
    config: SimulatorConfig
    profile_names: list[str]
    n_regular: int
    # Atributos por conta (índice = conta)
    profile_idx: np.ndarray
    income: np.ndarray
    activity: np.ndarray
    typical_amount: np.ndarray
    open_day: np.ndarray  # negativo = conta aberta antes do início da simulação
    is_mule: np.ndarray
    customer_ids: np.ndarray
    account_ids: np.ndarray
    pix_key: np.ndarray
    pix_key_type: np.ndarray
    key_day: np.ndarray
    contacts: np.ndarray  # (contas, max_contatos), -1 = vazio
    contact_cdf: np.ndarray  # probabilidade acumulada de escolher cada contato (Zipf)
    merchants: np.ndarray
    merchant_probs: np.ndarray
    stable_merchants: np.ndarray  # comerciantes com conta antiga, sempre disponíveis
    base_device: np.ndarray
    device_changes: pd.DataFrame  # day, customer, device_id (trocas legítimas)
    device_registry: list[tuple[str, int, int]]  # (device_id, cliente, dia do primeiro uso)
    recurring: pd.DataFrame  # customer, payee, day_of_month, amount
    legit_events: pd.DataFrame  # day, customer, scenario, multiplier
    rings: dict[str, Ring]
    mule_pool: np.ndarray  # contas de passagem avulsas
    fraud_events: pd.DataFrame = field(default_factory=pd.DataFrame)

    # ---------- parâmetros por perfil, em arrays para geração vetorizada ----------

    @cached_property
    def _profiles(self) -> list:
        return [self.config.profiles[name] for name in self.profile_names]

    @cached_property
    def profile_rate(self) -> np.ndarray:
        return np.array([p.daily_tx_rate for p in self._profiles])

    @cached_property
    def profile_amount_sigma(self) -> np.ndarray:
        return np.array([p.amount_sigma for p in self._profiles])

    @cached_property
    def profile_ib_share(self) -> np.ndarray:
        return np.array([p.internet_banking_share for p in self._profiles])

    @cached_property
    def profile_victim_weight(self) -> np.ndarray:
        return np.array([p.victim_weight for p in self._profiles])

    @cached_property
    def peak_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Picos de horário por perfil: (hora, desvio, prob. acumulada), com preenchimento."""
        n_peaks = max(len(p.hour_peaks) for p in self._profiles)
        hours = np.zeros((len(self._profiles), n_peaks))
        sds = np.ones((len(self._profiles), n_peaks))
        cdf = np.ones((len(self._profiles), n_peaks))
        for i, profile in enumerate(self._profiles):
            weights = np.array([peak.weight for peak in profile.hour_peaks])
            k = len(weights)
            hours[i, :k] = [peak.hour for peak in profile.hour_peaks]
            sds[i, :k] = [peak.sd for peak in profile.hour_peaks]
            cdf[i, :k] = np.cumsum(weights) / weights.sum()
        return hours, sds, cdf

    @cached_property
    def _fraud_events_by_day(self) -> dict[int, pd.DataFrame]:
        if self.fraud_events.empty:
            return {}
        return {int(day): group for day, group in self.fraud_events.groupby("day")}

    @cached_property
    def _legit_events_by_day(self) -> dict[int, pd.DataFrame]:
        return {int(day): group for day, group in self.legit_events.groupby("day")}

    # ---------- consultas usadas na geração diária ----------

    @property
    def n_accounts(self) -> int:
        return self.profile_idx.size

    def fraud_events_on(self, day: int) -> pd.DataFrame:
        return self._fraud_events_by_day.get(day, self.fraud_events.iloc[0:0])

    def legit_events_on(self, day: int) -> pd.DataFrame:
        return self._legit_events_by_day.get(day, self.legit_events.iloc[0:0])

    def devices_on(self, day: int) -> np.ndarray:
        """Dispositivo em uso por cada cliente no dia (aplica as trocas legítimas até ali)."""
        current = self.base_device.copy()
        changes = self.device_changes[self.device_changes["day"] <= day]
        current[changes["customer"].to_numpy()] = changes["device_id"].to_numpy()
        return current

    def day_start(self, day: int) -> pd.Timestamp:
        start = pd.Timestamp(self.config.day_to_date(day))
        return start.tz_localize(TIMEZONE)

    def register_device(self, customer: int, day: int, rng: np.random.Generator) -> str:
        """Cadastra um dispositivo novo para o cliente (usado na troca de dispositivo do golpe)."""
        device_id = _random_ids(rng, "dev", 1, existing=self._device_id_set)[0]
        self.device_registry.append((device_id, customer, day))
        return device_id

    @cached_property
    def _device_id_set(self) -> set[str]:
        return {device_id for device_id, _, _ in self.device_registry}

    # ---------- tabelas do banco (bank.*) e do gabarito (sim.*) ----------

    def _days_to_timestamps(self, days: np.ndarray) -> pd.Series:
        start = pd.Timestamp(self.config.start_date)
        values = start + pd.to_timedelta(np.asarray(days), unit="D")
        # Até 2019 o Brasil teve horário de verão: em dias de início, a meia-noite não existiu
        # (o relógio pulou para 01:00). Datas antigas de abertura podem cair nesses dias.
        return pd.Series(values).dt.tz_localize(TIMEZONE, nonexistent="shift_forward")

    def customers_table(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "id": self.customer_ids,
                "perfil": np.array(self.profile_names, dtype=object)[self.profile_idx],
                "renda_mensal": self.income.round(2),
                "criado_em": self._days_to_timestamps(self.open_day),
            }
        )

    def accounts_table(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "id": self.account_ids,
                "customer_id": self.customer_ids,
                "aberta_em": self._days_to_timestamps(self.open_day),
                "status": "ativa",
            }
        )

    def pix_keys_table(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "chave": self.pix_key,
                "account_id": self.account_ids,
                "tipo": self.pix_key_type,
                "criada_em": self._days_to_timestamps(self.key_day),
            }
        )

    def devices_table(self) -> pd.DataFrame:
        registry = pd.DataFrame(self.device_registry, columns=["id", "customer", "day"])
        return pd.DataFrame(
            {
                "id": registry["id"],
                "customer_id": self.customer_ids[registry["customer"].to_numpy()],
                "primeiro_uso": self._days_to_timestamps(registry["day"].to_numpy()),
            }
        )

    def ring_accounts_table(self) -> pd.DataFrame:
        rows = []
        for ring in self.rings.values():
            rows += [(self.account_ids[a], ring.ring_id, 1) for a in ring.first_layer]
            rows += [(self.account_ids[a], ring.ring_id, 2) for a in ring.second_layer]
        return pd.DataFrame(rows, columns=["account_id", "ring_id", "camada"])


def _random_ids(
    rng: np.random.Generator, prefix: str, n: int, existing: set[str] | None = None
) -> list[str]:
    """Ids aleatórios (hexadecimais). Aleatórios para não vazar ordem de criação no id."""
    seen = existing if existing is not None else set()
    ids: list[str] = []
    while len(ids) < n:
        candidate = f"{prefix}_{int(rng.integers(0, 16**10)):010x}"
        if candidate not in seen:
            seen.add(candidate)
            ids.append(candidate)
    return ids


def _make_pix_keys(rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Uma chave PIX por conta, claramente fictícia (domínio .invalid, prefixo 'sint')."""
    types = rng.choice(KEY_TYPES, size=n, p=KEY_TYPE_PROBS)
    evp_ids = iter(_random_ids(rng, "evp", int((types == "evp").sum())))
    keys = []
    for i, key_type in enumerate(types):
        match key_type:
            case "cpf":
                keys.append(f"cpf-sint-{i:06d}")
            case "email":
                keys.append(f"cli_{i:06d}@exemplo.invalid")
            case "telefone":
                keys.append(f"tel-sint-{i:06d}")
            case _:
                keys.append(next(evp_ids))
    return np.array(keys, dtype=object), types


def _build_contacts(
    rng: np.random.Generator,
    world_profile_idx: np.ndarray,
    n_regular: int,
    merchants: np.ndarray,
    merchant_probs: np.ndarray,
    config: SimulatorConfig,
    profile_names: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Sorteia os contatos habituais de cada conta e a probabilidade de escolher cada um.

    Pesos seguem a lei de Zipf (1/k^s): o primeiro contato (ex.: cônjuge, aluguel) recebe
    muito mais PIX que o décimo. Contatos são sempre clientes regulares.
    """
    b = config.behavior
    ranges = [config.profiles[name].n_contacts for name in profile_names]
    max_contacts = max(hi for _, hi in ranges)
    n = world_profile_idx.size
    contacts = np.full((n, max_contacts), -1, dtype=np.int64)
    cdf = np.ones((n, max_contacts))

    for i in range(n):
        lo, hi = ranges[world_profile_idx[i]]
        n_contacts = int(rng.integers(lo, hi + 1))
        n_merchants = min(round(n_contacts * b.merchant_share_in_contacts), merchants.size)
        chosen_merchants = rng.choice(merchants, size=n_merchants, replace=False, p=merchant_probs)
        others = rng.integers(0, n_regular, size=n_contacts * 2 + 5)
        candidates = np.concatenate([chosen_merchants, others])
        candidates = candidates[candidates != i]
        _, first_pos = np.unique(candidates, return_index=True)
        unique = candidates[np.sort(first_pos)][:n_contacts]
        rng.shuffle(unique)
        k = unique.size
        weights = 1.0 / np.arange(1, k + 1) ** b.contact_zipf_exponent
        contacts[i, :k] = unique
        cdf[i, :k] = np.cumsum(weights) / weights.sum()
    return contacts, cdf


def build_world(config: SimulatorConfig) -> World:
    # Import local para evitar import circular (fraud.py usa World).
    from simulator.fraud import plan_fraud_events, plan_mules

    rng = np.random.default_rng(config.seed)
    b = config.behavior
    horizon = config.horizon_days
    profile_names = list(config.profiles)
    profiles = [config.profiles[name] for name in profile_names]
    n_regular = config.n_customers

    # 1. Clientes regulares: perfil e data de abertura da conta
    shares = np.array([p.share for p in profiles])
    regular_profile = rng.choice(len(profiles), size=n_regular, p=shares / shares.sum())
    regular_open = -rng.integers(30, 3650, size=n_regular)
    recent = rng.random(n_regular) < b.recent_account_share
    regular_open[recent] = rng.integers(0, horizon, size=int(recent.sum()))

    # 2. Laranjas (anéis e contas de passagem avulsas), anexados depois dos regulares
    mule_plan = plan_mules(config, rng)
    n_mules = mule_plan.open_day.size
    mule_profile_choices = [profile_names.index(p) for p in ("estudante", "autonomo")]
    mule_profile = rng.choice(mule_profile_choices, size=n_mules)

    profile_idx = np.concatenate([regular_profile, mule_profile])
    open_day = np.concatenate([regular_open, mule_plan.open_day])
    key_day = np.concatenate([regular_open, mule_plan.key_day])
    is_mule = np.concatenate([np.zeros(n_regular, bool), np.ones(n_mules, bool)])
    n = profile_idx.size

    # 3. Renda (log-normal: assimétrica como a renda real), atividade e valor típico
    income_median = np.array([p.income_median for p in profiles])[profile_idx]
    income_sigma = np.array([p.income_sigma for p in profiles])[profile_idx]
    income = rng.lognormal(np.log(income_median), income_sigma)
    activity = rng.gamma(b.activity_gamma_shape, 1.0 / b.activity_gamma_shape, size=n)
    activity[is_mule] = MULE_ACTIVITY
    pct = np.array([p.amount_median_pct_income for p in profiles])[profile_idx]
    typical_amount = income * pct * rng.lognormal(0.0, 0.3, size=n)

    customer_ids = np.array([f"cli_{i:06d}" for i in range(n)], dtype=object)
    account_ids = np.array([f"acc_{i:06d}" for i in range(n)], dtype=object)
    pix_key, pix_key_type = _make_pix_keys(rng, n)

    # 4. Comerciantes e rede de contatos habituais
    merchant_profile = profile_names.index(MERCHANT_PROFILE)
    merchants = np.flatnonzero(profile_idx[:n_regular] == merchant_profile)
    popularity = rng.lognormal(0.0, 1.0, size=merchants.size)
    merchant_probs = popularity / popularity.sum()
    stable_merchants = merchants[open_day[merchants] <= 0]
    contacts, contact_cdf = _build_contacts(
        rng, profile_idx, n_regular, merchants, merchant_probs, config, profile_names
    )

    # 5. Dispositivos: um por cliente + trocas legítimas ao longo do período
    base_device = np.array(_random_ids(rng, "dev", n), dtype=object)
    registry = [(base_device[i], i, int(open_day[i])) for i in range(n)]
    n_changes = rng.poisson(b.device_changes_per_year * horizon / 365, size=n_regular)
    change_customer = np.repeat(np.arange(n_regular), n_changes)
    change_day = rng.integers(0, horizon, size=change_customer.size)
    change_day = np.maximum(change_day, open_day[change_customer] + 1)
    change_ids = _random_ids(rng, "dev", change_customer.size, existing=set(base_device))
    device_changes = (
        pd.DataFrame({"day": change_day, "customer": change_customer, "device_id": change_ids})
        .query("day < @horizon")
        .sort_values("day", kind="stable")
        .reset_index(drop=True)
    )
    registry += list(
        zip(
            device_changes["device_id"],
            device_changes["customer"],
            device_changes["day"],
            strict=True,
        )
    )

    # 6. Pagamentos recorrentes (aluguel, escola, contas): o contato principal, dia fixo do mês
    recurring_prob = np.array([p.recurring_prob for p in profiles])[profile_idx[:n_regular]]
    payers = np.flatnonzero(rng.random(n_regular) < recurring_prob)
    recurring = pd.DataFrame(
        {
            "customer": payers,
            "payee": contacts[payers, 0],
            "day_of_month": rng.integers(1, 29, size=payers.size),
            "amount": (income[payers] * rng.uniform(0.10, 0.30, size=payers.size)).round(2),
        }
    )

    # 7. Ruído legítimo que parece fraude: compras altas e troca de celular + pagamento alto
    n_purchases = rng.poisson(b.legit_large_purchase_per_customer_year * horizon / 365, n_regular)
    purchase_customer = np.repeat(np.arange(n_regular), n_purchases)
    purchase_day = np.maximum(
        rng.integers(0, horizon, size=purchase_customer.size), open_day[purchase_customer]
    )
    purchases = pd.DataFrame(
        {
            "day": purchase_day,
            "customer": purchase_customer,
            "scenario": "compra_alta",
            "multiplier": rng.uniform(*b.large_purchase_multiplier, size=purchase_customer.size)
            * rng.lognormal(0.0, 0.25, size=purchase_customer.size),
        }
    )
    pays_after_change = rng.random(len(device_changes)) < b.device_change_then_payment_prob
    changed = device_changes[pays_after_change]
    change_payments = pd.DataFrame(
        {
            "day": changed["day"].to_numpy(),
            "customer": changed["customer"].to_numpy(),
            "scenario": "troca_aparelho_pagamento",
            "multiplier": rng.uniform(*b.device_change_payment_multiplier, size=len(changed))
            * rng.lognormal(0.0, 0.25, size=len(changed)),
        }
    )
    legit_events = pd.concat([purchases, change_payments], ignore_index=True)
    legit_events = legit_events[legit_events["day"] < horizon].reset_index(drop=True)

    rings = {
        ring_id: Ring(ring_id, first + n_regular, second + n_regular, start, end)
        for ring_id, first, second, start, end in mule_plan.rings
    }

    world = World(
        config=config,
        profile_names=profile_names,
        n_regular=n_regular,
        profile_idx=profile_idx,
        income=income,
        activity=activity,
        typical_amount=typical_amount,
        open_day=open_day,
        is_mule=is_mule,
        customer_ids=customer_ids,
        account_ids=account_ids,
        pix_key=pix_key,
        pix_key_type=pix_key_type,
        key_day=key_day,
        contacts=contacts,
        contact_cdf=contact_cdf,
        merchants=merchants,
        merchant_probs=merchant_probs,
        stable_merchants=stable_merchants,
        base_device=base_device,
        device_changes=device_changes,
        device_registry=registry,
        recurring=recurring,
        legit_events=legit_events,
        rings=rings,
        mule_pool=mule_plan.pool + n_regular,
    )
    # 8. Agenda de golpes (vítimas e datas), sorteada também a partir da seed
    world.fraud_events = plan_fraud_events(world, rng)
    return world
