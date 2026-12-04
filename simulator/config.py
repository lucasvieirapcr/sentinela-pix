"""Configuração do simulador: lida do YAML e validada com Pydantic.

Validar a configuração na entrada evita erros silenciosos (ex.: frações que não somam 1),
que distorceriam os dados sem ninguém perceber.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, model_validator

DEFAULT_CONFIG_PATH = Path(__file__).parent / "config.yaml"

FloatRange = tuple[float, float]
IntRange = tuple[int, int]


class HourPeak(BaseModel):
    """Um pico de atividade no dia: hora central, desvio (em horas) e peso relativo."""

    hour: float = Field(ge=0, lt=24)
    sd: float = Field(gt=0)
    weight: float = Field(gt=0)


class ProfileConfig(BaseModel):
    share: float = Field(gt=0, le=1)
    income_median: float = Field(gt=0)
    income_sigma: float = Field(gt=0)
    daily_tx_rate: float = Field(gt=0)
    amount_median_pct_income: float = Field(gt=0)
    amount_sigma: float = Field(gt=0)
    n_contacts: IntRange
    hour_peaks: list[HourPeak] = Field(min_length=1)
    recurring_prob: float = Field(ge=0, le=1)
    victim_weight: float = Field(ge=0)
    internet_banking_share: float = Field(ge=0, le=1)


class SeasonalityConfig(BaseModel):
    payday_days: list[int]
    payday_multiplier: float = Field(gt=0)
    weekday_multipliers: list[float] = Field(min_length=7, max_length=7)
    holidays: dict[date, float] = Field(default_factory=dict)


class BehaviorConfig(BaseModel):
    known_recipient_prob: float = Field(ge=0, le=1)
    new_recipient_merchant_prob: float = Field(ge=0, le=1)
    merchant_share_in_contacts: float = Field(ge=0, le=1)
    contact_zipf_exponent: float = Field(gt=0)
    activity_gamma_shape: float = Field(gt=0)
    max_amount_income_multiple: float = Field(gt=0)
    device_changes_per_year: float = Field(ge=0)
    recent_account_share: float = Field(ge=0, le=1)
    legit_large_purchase_per_customer_year: float = Field(ge=0)
    large_purchase_multiplier: FloatRange
    device_change_then_payment_prob: float = Field(ge=0, le=1)
    device_change_payment_multiplier: FloatRange
    large_event_max_income_multiple: float = Field(gt=0)


class SimpleFraudConfig(BaseModel):
    events_per_day: float = Field(ge=0)
    amount_multiplier: FloatRange


class RapidSequenceConfig(SimpleFraudConfig):
    n_tx: IntRange
    window_minutes: float = Field(gt=0)


class DeviceTakeoverConfig(SimpleFraudConfig):
    delay_minutes: FloatRange


class RingConfig(BaseModel):
    n_rings: int = Field(ge=0)
    ring_size: IntRange
    first_layer_share: float = Field(gt=0, lt=1)
    victims_per_ring: IntRange
    active_days: IntRange
    account_age_days: IntRange
    amount_multiplier: FloatRange
    forward_share: FloatRange
    forward_delay_minutes: FloatRange


class TacticChangeConfig(BaseModel):
    enabled: bool
    date: date
    amount_factor: float = Field(gt=0)
    split_into: IntRange
    spread_minutes: FloatRange


class FraudConfig(BaseModel):
    mule_pool_size: int = Field(ge=1)
    max_amount_income_multiple: float = Field(gt=0)
    valor_alto_destino_novo: SimpleFraudConfig
    sequencia_rapida: RapidSequenceConfig
    troca_dispositivo: DeviceTakeoverConfig
    anel_laranja: RingConfig
    tactic_change: TacticChangeConfig


class StreamConfig(BaseModel):
    topic: str
    ground_truth_topic: str


class SimulatorConfig(BaseModel):
    seed: int
    start_date: date
    history_days: int = Field(gt=0)
    horizon_days: int = Field(gt=0)
    n_customers: int = Field(gt=10)
    profiles: dict[str, ProfileConfig]
    seasonality: SeasonalityConfig
    behavior: BehaviorConfig
    fraud: FraudConfig
    stream: StreamConfig

    @model_validator(mode="after")
    def _check_consistency(self) -> SimulatorConfig:
        total_share = sum(p.share for p in self.profiles.values())
        if abs(total_share - 1.0) > 1e-6:
            raise ValueError(f"As frações dos perfis devem somar 1 (somam {total_share:.4f}).")
        if self.horizon_days < self.history_days:
            raise ValueError("horizon_days deve ser maior ou igual a history_days.")
        if "pequeno_comerciante" not in self.profiles:
            raise ValueError("O perfil 'pequeno_comerciante' é obrigatório (recebe pagamentos).")
        return self

    def day_to_date(self, day: int) -> date:
        """Converte o índice do dia simulado (0 = start_date) em data."""
        return self.start_date + timedelta(days=day)

    def date_to_day(self, value: date) -> int:
        return (value - self.start_date).days


def load_config(path: Path | str = DEFAULT_CONFIG_PATH) -> SimulatorConfig:
    with open(path, encoding="utf-8") as file:
        raw = yaml.safe_load(file)
    return SimulatorConfig.model_validate(raw)
