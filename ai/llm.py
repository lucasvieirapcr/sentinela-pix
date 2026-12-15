"""Cliente de LLM com saída estruturada, registro de cada chamada e um modo offline.

- `anthropic`: Claude pela API oficial (SDK `anthropic`), resposta validada com Pydantic.
- `offline`: respostas fixas, sem rede, sem chave e sem custo. Serve para testes, para a
  demonstração rodar em qualquer máquina e como linha de base nas avaliações.

Toda chamada vira um `CallLog` (tokens, custo estimado, latência, sucesso, erro de formato),
gravado em ops.llm_calls por quem usa o cliente.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from string import Template
from typing import Any, TypeVar

import yaml
from pydantic import BaseModel

from common.settings import get_settings

AI_DIR = Path(__file__).parent
CONFIG_PATH = AI_DIR / "config.yaml"
PROMPTS_DIR = AI_DIR / "prompts"

T = TypeVar("T", bound=BaseModel)


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    with open(path, encoding="utf-8") as file:
        cfg = yaml.safe_load(file)
    settings = get_settings()
    if settings.llm_provider:
        cfg["provedor"] = settings.llm_provider
    if settings.llm_model:
        cfg["modelo"] = settings.llm_model
    return cfg


def render_prompt(name: str, **values: str) -> str:
    """Lê ai/prompts/{name}.md e troca os $campos. Campo faltando é erro, não texto vazio."""
    text = (PROMPTS_DIR / f"{name}.md").read_text(encoding="utf-8")
    return Template(text).substitute(**values)


class LLMError(RuntimeError):
    """O LLM não devolveu uma resposta utilizável (recusa, formato inválido, erro de API)."""


@dataclass
class CallLog:
    etapa: str
    prompt_versao: str
    provedor: str
    modelo: str
    latencia_ms: float
    sucesso: bool
    tokens_entrada: int = 0
    tokens_saida: int = 0
    custo_estimado: float = 0.0
    erro_formato: bool = False
    erro: str | None = None
    transaction_id: str | None = None


@dataclass
class LLM:
    """Gera uma resposta no formato de `schema` para um prompt versionado."""

    provedor: str
    modelo: str
    cfg: dict[str, Any]
    sink: Callable[[CallLog], None] | None = None
    logs: list[CallLog] = field(default_factory=list)

    @classmethod
    def from_config(cls, sink: Callable[[CallLog], None] | None = None, **overrides: Any) -> LLM:
        cfg = load_config()
        provedor = overrides.get("provedor", cfg["provedor"])
        modelo = "offline" if provedor == "offline" else overrides.get("modelo", cfg["modelo"])
        return cls(provedor=provedor, modelo=modelo, cfg=cfg, sink=sink)

    def generate(
        self,
        etapa: str,
        schema: type[T],
        prompt: str,
        *,
        transaction_id: str | None = None,
        offline: Callable[[], T] | None = None,
    ) -> T:
        """Chama o LLM e devolve a resposta validada. Levanta LLMError se não der."""
        started = time.perf_counter()
        log = CallLog(
            etapa=etapa,
            prompt_versao=self.cfg["prompts"][etapa],
            provedor=self.provedor,
            modelo=self.modelo,
            latencia_ms=0.0,
            sucesso=False,
            transaction_id=transaction_id,
        )
        try:
            if self.provedor == "offline":
                if offline is None:
                    raise LLMError(f"Sem resposta offline para a etapa {etapa}.")
                result = offline()
            elif self.provedor == "anthropic":
                result = self._anthropic(etapa, schema, prompt, log)
            else:
                raise LLMError(f"Provedor desconhecido: {self.provedor}")
            log.sucesso = True
            return result
        except LLMError as exc:
            log.erro = str(exc)
            raise
        finally:
            log.latencia_ms = (time.perf_counter() - started) * 1000
            self.logs.append(log)
            if self.sink:
                self.sink(log)

    def _anthropic(self, etapa: str, schema: type[T], prompt: str, log: CallLog) -> T:
        import anthropic

        key = get_settings().anthropic_api_key
        client = anthropic.Anthropic(api_key=key.get_secret_value() if key else None)
        try:
            response = client.beta.messages.parse(
                model=self.modelo,
                max_tokens=8000,
                output_config={"effort": self.cfg["esforco"][etapa]},
                output_format=schema,
                # Se o modelo recusar por política, a API tenta de novo num modelo de reserva
                # escolhido por ela (fallbacks="default"), dentro da mesma chamada.
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
                messages=[{"role": "user", "content": prompt}],
            )
        except anthropic.AuthenticationError as exc:
            raise LLMError("Credencial da Anthropic ausente ou inválida.") from exc
        except anthropic.RateLimitError as exc:
            raise LLMError("Limite de requisições da Anthropic atingido.") from exc
        except anthropic.APIStatusError as exc:
            raise LLMError(f"Erro da API da Anthropic ({exc.status_code}).") from exc
        except anthropic.APIConnectionError as exc:
            raise LLMError("Sem conexão com a API da Anthropic.") from exc

        log.modelo = response.model
        log.tokens_entrada = response.usage.input_tokens
        log.tokens_saida = response.usage.output_tokens
        price = self.cfg["precos"].get(response.model, self.cfg["precos"].get(self.modelo))
        if price:
            log.custo_estimado = (
                log.tokens_entrada * price["entrada"] + log.tokens_saida * price["saida"]
            ) / 1_000_000
        if response.stop_reason == "refusal":
            raise LLMError("O modelo recusou a solicitação.")
        if response.stop_reason == "max_tokens" or response.parsed_output is None:
            log.erro_formato = True
            raise LLMError("Resposta fora do formato esperado.")
        return response.parsed_output
