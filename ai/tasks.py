"""As três tarefas de IA do analista: explicar o caso, classificar o relato e rascunhar o MED.

Cada tarefa tem a versão com LLM e uma versão sem LLM (modo offline e plano B). O analista
sempre sabe de onde veio o texto: o caso guarda `explicacao_origem`.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

from ai.facts import Fact, brl, standard_explanation
from ai.llm import LLM, LLMError, render_prompt
from ai.numbers import allowed_numbers, unknown_numbers

TYPES_PATH = Path(__file__).with_name("fraud_types.yaml")
MARCA_RASCUNHO = "RASCUNHO – revisão humana obrigatória antes de qualquer envio."


@lru_cache
def fraud_types() -> dict[str, dict[str, str]]:
    return yaml.safe_load(TYPES_PATH.read_text(encoding="utf-8"))["tipos"]


# --- Explicação -----------------------------------------------------------------------------


class Explicacao(BaseModel):
    texto: str = Field(description="Explicação de 2 a 4 frases, em português.")


@dataclass
class ExplanationResult:
    texto: str
    origem: Literal["llm", "modelo_padrao"]
    tentativas: int
    numeros_reprovados: list[float]


def explain(
    llm: LLM, facts: list[Fact], *, transaction_id: str | None = None, tentativas: int = 2
) -> ExplanationResult:
    """Explicação pelo LLM, aprovada só se todo número citado estiver nos fatos."""
    lines = [f.linha() for f in facts]
    allowed = allowed_numbers(lines)
    prompt = render_prompt(llm.cfg["prompts"]["explicacao"], fatos="\n".join(lines))
    reprovados: list[float] = []
    for attempt in range(1, tentativas + 1):
        try:
            out = llm.generate(
                "explicacao",
                Explicacao,
                prompt,
                transaction_id=transaction_id,
                offline=lambda: Explicacao(texto=standard_explanation(facts)),
            )
        except LLMError:
            break
        reprovados = unknown_numbers(out.texto, allowed)
        if not reprovados:
            origem = "modelo_padrao" if llm.provedor == "offline" else "llm"
            return ExplanationResult(out.texto, origem, attempt, [])
    return ExplanationResult(standard_explanation(facts), "modelo_padrao", tentativas, reprovados)


# --- Classificação do relato ----------------------------------------------------------------


class Classificacao(BaseModel):
    tipo: str = Field(description="Código do tipo de golpe, exatamente como na lista.")
    confianca: float = Field(ge=0, le=1)
    justificativa: str


def _plain(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in text if not unicodedata.combining(c))


# Linha de base sem LLM: palavras-chave por tipo. Serve para o modo offline e para medir o
# quanto o LLM ganha na avaliação.
KEYWORDS: dict[str, tuple[str, ...]] = {
    "falso_parente": ("filho", "filha", "mae", "pai", "sobrinh", "numero novo", "trocou de numero"),
    "falsa_central": ("central", "gerente", "atendente", "funcionario do banco", "conta segura"),
    "falsa_venda": ("anuncio", "produto", "entrega", "vendedor", "comprei", "loja"),
    "falso_investimento": ("investimento", "rendimento", "lucro", "retorno", "aplicacao"),
    "conta_invadida": ("nao reconheco", "nao fiz", "invadi", "celular roubado", "sem eu saber"),
    "nao_e_golpe": ("errei", "engano", "desisti", "arrependi", "reconheco", "fui eu"),
}


def keyword_classify(relato: str) -> Classificacao:
    text = _plain(relato)
    hits = {t: sum(k in text for k in words) for t, words in KEYWORDS.items()}
    best = max(hits, key=lambda t: (hits[t], t == "conta_invadida"))
    if hits[best] == 0:
        return Classificacao(tipo="conta_invadida", confianca=0.2, justificativa="Sem pistas.")
    return Classificacao(
        tipo=best, confianca=min(0.9, 0.4 + 0.2 * hits[best]), justificativa="Palavras-chave."
    )


def classify(llm: LLM, relato: str, *, transaction_id: str | None = None) -> Classificacao:
    tipos = "\n".join(f"- {code}: {t['descricao']}".strip() for code, t in fraud_types().items())
    prompt = render_prompt(llm.cfg["prompts"]["classificacao"], tipos=tipos, relato=relato)
    try:
        out = llm.generate(
            "classificacao",
            Classificacao,
            prompt,
            transaction_id=transaction_id,
            offline=lambda: keyword_classify(relato),
        )
    except LLMError:
        return keyword_classify(relato)
    if out.tipo not in fraud_types():  # código fora da taxonomia conta como erro de formato
        if llm.logs:
            llm.logs[-1].erro_formato = True
        return keyword_classify(relato)
    return out


# --- Rascunho do MED ------------------------------------------------------------------------


class RascunhoMED(BaseModel):
    texto: str


def med_data(case: dict[str, Any], tipo: str | None) -> str:
    nome_tipo = fraud_types().get(tipo or "", {}).get("nome", "não classificado")
    return "\n".join(
        [
            f"- PIX: {case['transaction_id']}",
            f"- Data e hora: {case['ocorrida_em']:%d/%m/%Y %H:%M}",
            f"- Valor: {brl(case['valor'])}",
            f"- Conta destino: {case['conta_destino']}",
            f"- Tipo de golpe indicado: {nome_tipo}",
            f"- Explicação do caso: {case.get('explicacao') or '-'}",
        ]
    )


def draft_med(
    llm: LLM, case: dict[str, Any], tipo: str | None, *, transaction_id: str | None = None
) -> str:
    dados = med_data(case, tipo)

    def offline() -> RascunhoMED:
        return RascunhoMED(
            texto=(
                "Solicitamos a devolução do PIX abaixo pelo Mecanismo Especial de Devolução, "
                "por suspeita de fraude confirmada em análise.\n" + dados
            )
        )

    prompt = render_prompt(llm.cfg["prompts"]["med"], dados=dados)
    try:
        out = llm.generate(
            "med", RascunhoMED, prompt, transaction_id=transaction_id, offline=offline
        )
    except LLMError:
        out = offline()
    return f"{MARCA_RASCUNHO}\n\n{out.texto}"
