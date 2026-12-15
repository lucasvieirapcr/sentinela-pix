"""Linha de base: regras simples, do tipo que uma equipe de prevenção escreveria sem modelo.

Servem para medir quanto o modelo acrescenta. Se o LightGBM não ganhar com folga das regras,
não vale a complexidade.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

RULES: dict[str, str] = {
    "valor_alto_para_conta_nova": (
        "destinatário novo, valor 5x acima da média e conta destino < 90 dias"
    ),
    "rajada_de_pix": "3 ou mais PIX na última hora e destinatário novo",
    "aparelho_novo_valor_alto": "primeiro PIX com o dispositivo e valor 3x acima da média",
    "conta_recebendo_de_muitos": (
        "conta destino < 90 dias com 4 ou mais pagadores distintos em 24 h"
    ),
}


def rule_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Uma coluna booleana por regra."""
    ratio = df["valor_sobre_media_cliente"].fillna(1.0)
    new_dest_acc = df["idade_conta_destino_dias"] < 90
    return pd.DataFrame(
        {
            "valor_alto_para_conta_nova": (df["destinatario_novo"] == 1)
            & (ratio >= 5)
            & new_dest_acc,
            "rajada_de_pix": (df["n_pix_1h"] >= 3) & (df["destinatario_novo"] == 1),
            "aparelho_novo_valor_alto": (df["dispositivo_primeira_vez"] == 1) & (ratio >= 3),
            "conta_recebendo_de_muitos": new_dest_acc
            & (df["remetentes_distintos_destino_24h"] >= 4),
        },
        index=df.index,
    )


def apply_rules(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Devolve (alerta, primeira regra que disparou ou vazio)."""
    flags = rule_flags(df)
    alert = flags.any(axis=1)
    first = pd.Series(np.where(alert, flags.idxmax(axis=1), ""), index=df.index, dtype="object")
    return alert, first
