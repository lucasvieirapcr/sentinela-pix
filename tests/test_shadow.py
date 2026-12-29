"""Testes do modo sombra: o desafiante observa e nunca muda uma decisão."""

from __future__ import annotations

import pytest

from scoring_api import runtime
from scoring_api.shadow import ShadowScorer, _agreement
from tests.test_scoring import _event, _tiny_model, scorer  # noqa: F401  (fixture)


class BrokenModel:
    versao = "quebrado"
    limiar = 0.5

    def to_row(self, feats):
        raise RuntimeError("falha de propósito")


def test_shadow_scores_the_same_pix_with_its_own_threshold(scorer, tmp_path) -> None:  # noqa: F811
    results = [scorer.score(_event(1, 50.0)), scorer.score(_event(2, 9_500.0))]
    before = [(r.score, r.decisao) for r in results]
    challenger = _tiny_model(tmp_path)
    challenger.limiar = 0.5
    shadow = ShadowScorer(challenger).score_batch(results)
    assert [s.transaction_id for s in shadow] == ["tx1", "tx2"]
    assert [s.alertaria for s in shadow] == [False, True]
    assert shadow[1].score == pytest.approx(results[1].score)  # mesmo modelo, mesmas features
    assert [(r.score, r.decisao) for r in results] == before


def test_broken_challenger_never_reaches_the_decision(scorer) -> None:  # noqa: F811
    results = [scorer.score(_event(1, 50.0))]
    assert ShadowScorer(BrokenModel()).score_batch(results) == []


def test_empty_batch(tmp_path) -> None:
    assert ShadowScorer(_tiny_model(tmp_path)).score_batch([]) == []


@pytest.mark.parametrize(
    ("campeao", "desafiante", "esperado"),
    [
        (True, True, "ambos_alertam"),
        (False, False, "ambos_aprovam"),
        (True, False, "so_campeao"),
        (False, True, "so_desafiante"),
    ],
)
def test_agreement_labels(campeao: bool, desafiante: bool, esperado: str) -> None:
    assert _agreement(campeao, desafiante) == esperado


def test_shadow_is_off_when_challenger_is_the_champion(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(runtime, "load_model", lambda *a: _tiny_model(tmp_path))
    assert runtime.build_shadow("t") is None
    assert runtime.build_shadow("outra") is not None


def test_missing_challenger_does_not_stop_the_score(monkeypatch) -> None:
    def fail(*args):
        raise FileNotFoundError("sem desafiante")

    monkeypatch.setattr(runtime, "load_model", fail)
    assert runtime.build_shadow("4") is None
