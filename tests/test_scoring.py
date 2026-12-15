"""Testes das faixas de decisão e do núcleo do score (sem Redis nem Kafka de verdade)."""

from __future__ import annotations

import math
from datetime import UTC, datetime

import fakeredis
import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from features.online import OnlineFeatureStore
from features.spec import FEATURE_COLUMNS
from scoring_api.bands import Bands
from scoring_api.model import LoadedModel
from scoring_api.service import Scorer, load_config
from streaming.schemas import PixTransactionEvent

BANDS = Bands(confirmar=0.01, segurar=0.2, bloquear=0.95)


@pytest.mark.parametrize(
    ("score", "esperado"),
    [
        (0.0, "aprovar"),
        (0.0099, "aprovar"),
        (0.01, "confirmar"),
        (0.1999, "confirmar"),
        (0.2, "segurar"),
        (0.9499, "segurar"),
        (0.95, "bloquear"),
        (1.0, "bloquear"),
    ],
)
def test_each_band_and_its_edges(score: float, esperado: str) -> None:
    decisao, regra = BANDS.decide(score)
    assert decisao == esperado
    assert regra


def test_bands_must_be_increasing() -> None:
    with pytest.raises(ValueError):
        Bands(confirmar=0.3, segurar=0.2, bloquear=0.95)
    with pytest.raises(ValueError):
        Bands(confirmar=0.0, segurar=0.2, bloquear=0.95)


def test_confirm_band_uses_model_threshold() -> None:
    cfg = load_config()["faixas"]
    bands = Bands.from_config(cfg, limiar_modelo=0.0081)
    assert bands.confirmar == pytest.approx(0.0081)
    assert bands.decide(0.0080)[0] == "aprovar"
    assert bands.decide(0.0082)[0] == "confirmar"


def _tiny_model(tmp_path) -> LoadedModel:
    """Modelo pequeno com as mesmas features do campeão: score alto para valor alto."""
    rng = np.random.default_rng(0)
    n = 2_000
    x = pd.DataFrame({c: rng.uniform(0, 100, n) for c in FEATURE_COLUMNS})
    x["perfil"] = pd.Categorical(rng.choice(["assalariado", "estudante"], n))
    x["valor"] = rng.uniform(1, 10_000, n)
    y = (x["valor"] > 7_000).astype(int)
    booster = lgb.train(
        {"objective": "binary", "verbose": -1, "num_leaves": 4, "deterministic": True},
        lgb.Dataset(x, label=y, categorical_feature=["perfil"]),
        num_boost_round=20,
    )
    path = tmp_path / "m.txt"
    booster.save_model(str(path))
    return LoadedModel(lgb.Booster(model_file=str(path)), limiar=0.01, versao="t", origem="local")


def _event(i: int, valor: float) -> PixTransactionEvent:
    return PixTransactionEvent(
        id=f"tx{i}",
        ocorrida_em=datetime(2026, 7, 1, 12, 0, i, tzinfo=UTC),
        conta_origem="A",
        conta_destino="B",
        chave_destino="k",
        valor=valor,
        device_id="d",
        canal="app",
    )


@pytest.fixture
def scorer(tmp_path) -> Scorer:
    return Scorer(OnlineFeatureStore(fakeredis.FakeRedis()), _tiny_model(tmp_path), BANDS)


def test_numpy_row_scores_like_the_training_dataframe(scorer: Scorer) -> None:
    """A linha montada à mão (com o código da categoria) dá o mesmo score do DataFrame."""
    feats = {c: 5.0 for c in FEATURE_COLUMNS} | {"perfil": "estudante", "valor": 9_000.0}
    df = pd.DataFrame([feats])
    df["perfil"] = pd.Categorical(df["perfil"], categories=["assalariado", "estudante"])
    expected = scorer.model.booster.predict(df[FEATURE_COLUMNS])[0]
    assert scorer.model.predict(scorer.model.to_row(feats)) == pytest.approx(expected)


def test_score_returns_decision_and_explanation(scorer: Scorer) -> None:
    low = scorer.score(_event(1, 50.0))
    high = scorer.score(_event(2, 9_500.0))
    assert low.decisao == BANDS.decide(low.score)[0]
    assert low.decisao in {"aprovar", "confirmar"}
    assert high.decisao in {"segurar", "bloquear"}
    assert high.score > low.score
    assert len(high.shap_top) == 3
    assert high.shap_top[0]["feature"] == "valor"
    assert set(high.etapas_ms) == {"features", "modelo", "explicacao", "estado", "total"}
    message = high.decision_message()
    assert message["transaction_id"] == "tx2"
    assert not any(isinstance(v, float) and math.isnan(v) for v in high.features_json().values())


def test_state_is_updated_once_even_if_reprocessed(scorer: Scorer) -> None:
    scorer.score(_event(1, 50.0))
    scorer.score(_event(1, 50.0))  # mesmo PIX de novo (queda antes de confirmar o offset)
    third = scorer.score(_event(3, 60.0))
    assert third.features["n_pix_5min"] == 1


def test_dry_run_does_not_change_windows(scorer: Scorer) -> None:
    scorer.score(_event(1, 50.0), atualizar_estado=False)
    after = scorer.score(_event(2, 60.0), atualizar_estado=False)
    assert after.features["n_pix_5min"] == 0


def test_approved_pix_skips_the_explanation(scorer: Scorer) -> None:
    """A explicação só é calculada quando alguém vai olhar o caso."""
    result = scorer.score(_event(1, 50.0))
    if result.decisao == "aprovar":
        assert result.shap_top == []
    bands = Bands(confirmar=0.999, segurar=0.9995, bloquear=0.9999)
    quiet = Scorer(scorer.store, scorer.model, bands).score(_event(5, 40.0))
    assert quiet.decisao == "aprovar"
    assert quiet.shap_top == []
