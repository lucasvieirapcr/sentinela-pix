"""Teste de carga da API de score.

Cada usuário virtual manda PIX reais do histórico simulado (junho) para POST /score, sem
atualizar o estado (atualizar_estado=false): assim o teste mede o caminho completo (Redis,
modelo, explicação) sem bagunçar as janelas das contas.

Uso (com a API no ar): make load-test   (ou: locust -f loadtest/locustfile.py --host http://127.0.0.1:8000)
"""

from __future__ import annotations

import random
from pathlib import Path

import pandas as pd
from locust import FastHttpUser, constant, task

SAMPLE = 20_000
_tx = pd.read_parquet(Path("data/bank/transactions.parquet"))
_tx = _tx[_tx["ocorrida_em"] >= pd.Timestamp("2026-06-01", tz="America/Sao_Paulo")]
_tx = _tx.sample(n=min(SAMPLE, len(_tx)), random_state=42)
_tx["ocorrida_em"] = _tx["ocorrida_em"].map(lambda t: t.isoformat())
EVENTS = _tx.to_dict("records")


class ScoringUser(FastHttpUser):
    # Sem pausa entre requisições: cada usuário manda o próximo PIX assim que recebe a resposta.
    wait_time = constant(0)

    @task
    def score(self) -> None:
        self.client.post("/score?atualizar_estado=false", json=random.choice(EVENTS), name="/score")
