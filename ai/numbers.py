"""Checagem de números: todo número citado na explicação tem que estar nos fatos do caso.

O LLM pode errar uma conta, trocar uma unidade ou inventar um valor plausível. Em vez de
confiar no texto, extraímos os números dele e comparamos com os números da lista de fatos
que ele recebeu (formatados em ai/facts.py). Qualquer número fora da lista reprova o texto.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

# Números no formato brasileiro: 1.234,56 | 1234,5 | 87 | 0,3
NUMBER = re.compile(r"(?<![\w,.])\d{1,3}(?:\.\d{3})+(?:,\d+)?(?![\d])|(?<![\w,.])\d+(?:,\d+)?")


def parse_numbers(text: str) -> list[float]:
    values = []
    for match in NUMBER.findall(text):
        values.append(float(match.replace(".", "").replace(",", ".")))
    return values


def allowed_numbers(lines: Iterable[str]) -> set[float]:
    allowed: set[float] = set()
    for line in lines:
        allowed.update(parse_numbers(line))
    return allowed


def unknown_numbers(text: str, allowed: set[float]) -> list[float]:
    """Números do texto que não aparecem nos fatos (lista vazia = texto aprovado)."""
    return [v for v in parse_numbers(text) if not any(abs(v - a) < 1e-9 for a in allowed)]
