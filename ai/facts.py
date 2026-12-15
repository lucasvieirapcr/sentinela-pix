"""Fatos de um caso em texto, com os números já formatados como devem aparecer.

O LLM recebe esta lista e só pode citar números que estão nela. A checagem (ai/numbers.py)
compara o texto gerado com os mesmos valores formatados aqui.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


def brl(v: float) -> str:
    """R$ 1.234,56"""
    text = f"{v:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return f"R$ {text}"


def num(v: float, casas: int = 0) -> str:
    text = f"{v:,.{casas}f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return text


def _vezes(v: float) -> str:
    return f"{num(v, 1)} vezes"


def _dias(v: float) -> str:
    return f"{num(math.floor(v))} dias"


def _pct(v: float) -> str:
    return f"{num(100 * v)}%"


# feature -> (descrição, formatação). Features fora daqui não viram fato.
FORMATS: dict[str, tuple[str, Callable[[Any], str]]] = {
    "valor": ("valor do PIX", brl),
    "valor_sobre_renda": ("valor em relação à renda mensal do cliente", _pct),
    "valor_sobre_media_cliente": ("valor em relação ao PIX típico do cliente", _vezes),
    "destinatario_novo": (
        "primeiro PIX do cliente para esta conta",
        lambda v: "sim" if v else "não",
    ),
    "idade_conta_destino_dias": ("idade da conta que recebe", _dias),
    "idade_chave_destino_dias": ("idade da chave PIX usada", _dias),
    "idade_conta_origem_dias": ("idade da conta que paga", _dias),
    "hora": ("hora do PIX", lambda v: f"{int(v)}h"),
    "dispositivo_primeira_vez": (
        "primeiro PIX do cliente neste aparelho",
        lambda v: "sim" if v else "não",
    ),
    "idade_dispositivo_horas": ("tempo de uso do aparelho", lambda v: f"{num(v)} horas"),
    "n_pix_5min": ("PIX do cliente nos 5 minutos anteriores", lambda v: num(v)),
    "n_pix_1h": ("PIX do cliente na hora anterior", lambda v: num(v)),
    "valor_pix_1h": ("valor enviado pelo cliente na hora anterior", brl),
    "n_pix_24h": ("PIX do cliente nas 24 horas anteriores", lambda v: num(v)),
    "valor_pix_24h": ("valor enviado pelo cliente nas 24 horas anteriores", brl),
    "n_recebidos_destino_24h": ("PIX recebidos pela conta destino em 24 horas", lambda v: num(v)),
    "remetentes_distintos_destino_24h": (
        "pagadores diferentes da conta destino em 24 horas",
        lambda v: num(v),
    ),
    "frac_historico_mesmo_horario": (
        "parte dos PIX do cliente feitos neste horário",
        _pct,
    ),
    "destino_em_anel": (
        "conta destino marcada em anel de contas laranja",
        lambda v: "sim" if v else "não",
    ),
}

# Ordem dos fatos que não vieram do SHAP (contexto do caso).
CONTEXTO = (
    "valor",
    "destinatario_novo",
    "idade_conta_destino_dias",
    "n_pix_1h",
    "remetentes_distintos_destino_24h",
    "destino_em_anel",
)


@dataclass(frozen=True)
class Fact:
    feature: str
    descricao: str
    texto: str  # valor formatado, exatamente como pode aparecer na explicação
    direcao: str | None = None  # "pesou para cima" / "pesou para baixo" (SHAP)

    def linha(self) -> str:
        peso = f" ({self.direcao})" if self.direcao else ""
        return f"- {self.descricao}: {self.texto}{peso}"


def _valid(v: Any) -> bool:
    return v is not None and not (isinstance(v, float) and math.isnan(v))


def case_facts(
    features: dict[str, Any], shap_top: list[dict], score: float, decisao: str
) -> list[Fact]:
    """Fatos do caso: score e decisão, as features do SHAP e o contexto."""
    facts = [
        # 99,97% arredondado viraria "100%", que soa como certeza
        Fact("score", "risco estimado pelo modelo", "mais de 99%" if score > 0.99 else _pct(score)),
        Fact("decisao", "decisão automática", decisao),
    ]
    seen: set[str] = set()
    for item in shap_top:
        name = item["feature"]
        if name in FORMATS and _valid(features.get(name)):
            desc, fmt = FORMATS[name]
            sentido = "pesou para cima" if item["contribuicao"] > 0 else "pesou para baixo"
            facts.append(Fact(name, desc, fmt(features[name]), sentido))
            seen.add(name)
    for name in CONTEXTO:
        if name not in seen and _valid(features.get(name)):
            desc, fmt = FORMATS[name]
            facts.append(Fact(name, desc, fmt(features[name])))
    return facts


def standard_explanation(facts: list[Fact]) -> str:
    """Explicação montada sem LLM: usada no modo offline e quando a checagem reprova o LLM."""
    by_name = {f.feature: f for f in facts}
    up = [f for f in facts if f.direcao == "pesou para cima"]
    partes = [f"O modelo estimou risco de {by_name['score'].texto}."]
    if up:
        fatores = "; ".join(f"{f.descricao}: {f.texto}" for f in up)
        partes.append(f"O que mais pesou: {fatores}.")
    else:
        partes.append("Nenhum fator isolado se destacou; o risco vem da combinação.")
    if "valor" in by_name:
        partes.append(f"Valor do PIX: {by_name['valor'].texto}.")
    return " ".join(partes)
