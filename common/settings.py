"""Configurações de infraestrutura lidas do ambiente (.env). Nenhum segredo fica no código."""

from __future__ import annotations

from functools import lru_cache

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    postgres_host: str = "127.0.0.1"
    postgres_port: int = 15432
    postgres_db: str = "sentinela"
    postgres_user: str = "sentinela"
    postgres_password: str  # obrigatório: vem do .env

    kafka_bootstrap_servers: str = "127.0.0.1:19092"
    redis_url: str = "redis://127.0.0.1:6379/0"
    stream_rate_tps: float = 50.0
    mlflow_tracking_uri: str = ""  # vazio: o treino roda sem registrar no MLflow

    # Fase 5: IA generativa. Vazios: valem os padrões de ai/config.yaml.
    llm_provider: str = ""
    llm_model: str = ""
    # Sem chave aqui, o SDK da Anthropic procura ANTHROPIC_API_KEY no ambiente ou o login
    # feito com `ant auth login`.
    anthropic_api_key: SecretStr | None = None

    @property
    def postgres_conninfo(self) -> str:
        return (
            f"host={self.postgres_host} port={self.postgres_port} dbname={self.postgres_db} "
            f"user={self.postgres_user} password={self.postgres_password}"
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]  # valores vêm do ambiente
