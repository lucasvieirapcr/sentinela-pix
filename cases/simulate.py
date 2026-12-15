"""O que vem de fora do sistema, simulado a partir do gabarito: relatos de clientes e um
analista automático.

Nada aqui é usado pelo score nem pela explicação. Serve para a fila ter volume na
demonstração e para medir a concordância analista × modelo. Na tela do analista, a decisão é
de uma pessoa; o analista simulado fica marcado como tal em `risk.cases.analista`.
"""

from __future__ import annotations

import numpy as np

from ai.reports import NUCLEOS

ANALISTA_SIMULADO = "analista_simulado"

# Tipo do simulador -> tipos de relato possíveis (a vítima conta a história do jeito dela)
RELATO_POR_FRAUDE: dict[str, tuple[str, ...]] = {
    "valor_alto_destino_novo": ("falsa_central", "falso_parente"),
    "sequencia_rapida": ("conta_invadida",),
    "troca_dispositivo": ("conta_invadida",),
    "anel_laranja": ("falsa_venda", "falso_investimento"),
}


def _rng(transaction_id: str, seed: int) -> np.random.Generator:
    """Gerador fixo por PIX: o mesmo caso recebe sempre o mesmo relato e a mesma decisão."""
    return np.random.default_rng([seed, int.from_bytes(transaction_id.encode()[-8:], "big")])


def customer_report(
    transaction_id: str, is_fraud: bool, fraud_type: str | None, seed: int = 42
) -> tuple[str | None, str | None]:
    """(relato, tipo verdadeiro do relato). Sem relato: o cliente não entrou em contato."""
    rng = _rng(transaction_id, seed)
    if is_fraud:
        options = RELATO_POR_FRAUDE.get(fraud_type or "")
        if not options:  # repasse entre laranjas: não há vítima para reclamar
            return None, None
        tipo = str(rng.choice(options))
    elif rng.random() < 0.4:
        tipo = "nao_e_golpe"
    else:
        return None, None
    nucleo = str(rng.choice(NUCLEOS[tipo]))
    return nucleo[0].upper() + nucleo[1:] + ".", tipo


def simulated_decision(
    transaction_id: str, is_fraud: bool, acerto: float = 0.95, seed: int = 42
) -> str:
    """Decisão de um analista que acerta `acerto` das vezes."""
    certo = _rng(transaction_id, seed + 1).random() < acerto
    return (
        ("fraude" if is_fraud else "legitimo") if certo else ("legitimo" if is_fraud else "fraude")
    )
