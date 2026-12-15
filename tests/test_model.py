"""Testes de regras, métricas, curva de custo e divisão no tempo."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from model.dataset import TZ, add_labels, load_config, temporal_split
from model.metrics import alert_metrics, best_threshold, cost_curve, precision_by_band
from model.rules import RULES, apply_rules, rule_flags


def _row(**kw) -> dict:
    base = {
        "valor_sobre_media_cliente": 1.0,
        "destinatario_novo": 0,
        "idade_conta_destino_dias": 2000.0,
        "n_pix_1h": 0,
        "dispositivo_primeira_vez": 0,
        "remetentes_distintos_destino_24h": 1,
    }
    return base | kw


@pytest.mark.parametrize(
    ("rule", "row"),
    [
        (
            "valor_alto_para_conta_nova",
            _row(destinatario_novo=1, valor_sobre_media_cliente=6, idade_conta_destino_dias=20),
        ),
        ("rajada_de_pix", _row(n_pix_1h=3, destinatario_novo=1)),
        ("aparelho_novo_valor_alto", _row(dispositivo_primeira_vez=1, valor_sobre_media_cliente=3)),
        (
            "conta_recebendo_de_muitos",
            _row(idade_conta_destino_dias=10, remetentes_distintos_destino_24h=4),
        ),
    ],
)
def test_each_rule_fires_only_on_its_pattern(rule: str, row: dict) -> None:
    flags = rule_flags(pd.DataFrame([row, _row()]))
    assert flags.loc[0, rule]
    assert not flags.loc[1].any()
    assert set(flags.columns) == set(RULES)


def test_apply_rules_names_the_first_rule() -> None:
    alert, first = apply_rules(pd.DataFrame([_row(n_pix_1h=5, destinatario_novo=1), _row()]))
    assert alert.tolist() == [True, False]
    assert first.tolist() == ["rajada_de_pix", ""]


def test_alert_metrics_known_values() -> None:
    y = np.array([1, 1, 0, 0, 0, 1])
    alert = np.array([1, 0, 1, 0, 0, 1], dtype=bool)
    loss = np.array([100.0, 50.0, 0, 0, 0, 30.0])
    m = alert_metrics(y, alert, loss)
    assert (m["verdadeiros_positivos"], m["falsos_positivos"], m["fraudes_perdidas"]) == (2, 1, 1)
    assert m["precisao"] == pytest.approx(2 / 3)
    assert m["recall_qtd"] == pytest.approx(2 / 3)
    assert m["recall_valor"] == pytest.approx(130 / 180)
    assert m["taxa_falso_positivo"] == pytest.approx(1 / 3)
    assert m["prejuizo_perdido"] == pytest.approx(50.0)


def test_cost_curve_matches_brute_force() -> None:
    rng = np.random.default_rng(3)
    y = rng.random(2000) < 0.05
    score = np.clip(rng.normal(0.2 + 0.5 * y, 0.2), 0, 1)
    loss = np.where(y, rng.uniform(100, 5000, 2000), 0.0)
    thresholds = np.linspace(0, 1, 51)
    curve = cost_curve(y, score, loss, cost_fp=15.0, thresholds=thresholds)
    for thr, total in zip(thresholds, curve["custo_total"], strict=True):
        alert = score >= thr
        expected = loss[~alert].sum() + 15.0 * (alert & ~y).sum()
        assert total == pytest.approx(expected)


def test_best_threshold_prefers_the_highest_on_ties() -> None:
    curve = pd.DataFrame({"limiar": [0.1, 0.2, 0.3], "custo_total": [5.0, 3.0, 3.0]})
    assert best_threshold(curve) == 0.3


def test_precision_by_band_counts_every_transaction() -> None:
    y = np.array([0, 1, 1, 0, 1])
    score = np.array([0.0, 0.05, 0.6, 0.6, 1.0])
    out = precision_by_band(y, score, [0.0, 0.1, 0.5])
    assert out["transacoes"].tolist() == [2, 0, 3]
    assert out["fraudes"].tolist() == [1, 0, 2]


def test_victim_loss_is_not_counted_twice_on_mule_transfers() -> None:
    df = add_labels(
        pd.DataFrame(
            {
                "valor": [100.0, 90.0, 50.0],
                "is_fraud": [True, True, False],
                "fraud_type": ["anel_laranja", "anel_laranja_repasse", None],
            }
        )
    )
    assert df["prejuizo"].tolist() == [100.0, 0.0, 0.0]
    assert df["y"].tolist() == [1, 1, 0]


def test_temporal_split_respects_time_and_skips_warmup() -> None:
    cfg = load_config()
    t = pd.date_range("2026-01-01", "2026-06-29", freq="6h", tz=TZ)
    split = temporal_split(pd.DataFrame({"ocorrida_em": t}), cfg)
    assert split.treino["ocorrida_em"].min() >= pd.Timestamp(cfg["split"]["aquecimento_ate"], tz=TZ)
    assert split.treino["ocorrida_em"].max() < split.validacao["ocorrida_em"].min()
    assert split.validacao["ocorrida_em"].max() < split.teste["ocorrida_em"].min()
    assert len(split.treino) + len(split.validacao) + len(split.teste) < len(t)  # janeiro fora
