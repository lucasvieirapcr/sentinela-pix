"""Testes da detecção de anéis (Fase 4) com um anel plantado num mundo pequeno."""

from __future__ import annotations

import fakeredis
import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from features.historical import ring_flag
from features.online import OnlineFeatureStore, Tx
from features.spec import FEATURE_COLUMNS
from graph.detect import TZ, detect_day, load_config, prepare, run_period
from scoring_api.model import LoadedModel

DAY = pd.Timestamp("2026-03-20", tz=TZ)
FIRST = [f"laranja_{i}" for i in range(4)]
AGGS = ["agrega_0", "agrega_1"]


def _world(seed: int = 7) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Contas antigas pagando umas às outras e a uma loja, mais um anel de 6 contas novas."""
    rng = np.random.default_rng(seed)
    old = [f"cliente_{i}" for i in range(60)]
    rows = []

    def pix(t: pd.Timestamp, src: str, dst: str, valor: float) -> None:
        rows.append(
            {
                "id": f"t{len(rows):05d}",
                "ocorrida_em": t,
                "conta_origem": src,
                "conta_destino": dst,
                "valor": valor,
            }
        )

    start = DAY - pd.Timedelta(days=7)
    for _ in range(1_500):  # vida normal: pagamentos entre clientes e para a loja
        t = start + pd.Timedelta(seconds=int(rng.integers(0, 7 * 86_400)))
        src = rng.choice(old)
        dst = "loja" if rng.random() < 0.4 else rng.choice([o for o in old if o != src])
        pix(t, src, dst, float(rng.uniform(10, 300)))
    victims = [f"vitima_{i}" for i in range(16)]
    for i, victim in enumerate(victims):  # cada vítima paga uma laranja, que repassa logo
        t = start + pd.Timedelta(hours=10 + 9 * i)
        mule = FIRST[i % len(FIRST)]
        pix(t, victim, mule, 2_000.0)
        pix(t + pd.Timedelta(minutes=20), mule, AGGS[(i // len(FIRST)) % 2], 1_900.0)
    tx = pd.DataFrame(rows)

    opened = {a: pd.Timestamp("2020-01-01", tz=TZ) for a in [*old, *victims, "loja"]}
    opened |= {a: DAY - pd.Timedelta(days=30) for a in FIRST + AGGS}
    accounts = pd.DataFrame({"id": list(opened), "aberta_em": list(opened.values())})
    return tx, accounts


def test_planted_ring_is_found_and_nothing_else() -> None:
    tx, accounts = _world()
    result = detect_day(prepare(tx), accounts.set_index("id")["aberta_em"], DAY, load_config())
    assert len(result.comunidades) == 1
    ring = result.comunidades[0]
    assert set(ring["primeira_camada"]) == set(FIRST)
    assert set(ring["agregadoras"]) == set(AGGS)
    assert ring["frac_repasse"] == pytest.approx(0.95)


def test_detection_ignores_pix_from_the_future() -> None:
    tx, accounts = _world()
    opened = accounts.set_index("id")["aberta_em"]
    cfg = load_config()
    before = detect_day(prepare(tx), opened, DAY, cfg)
    future = pd.DataFrame(
        {
            "id": [f"f{i}" for i in range(40)],
            "ocorrida_em": [DAY + pd.Timedelta(minutes=i) for i in range(40)],
            "conta_origem": [f"cliente_{i}" for i in range(40)],
            "conta_destino": ["laranja_0"] * 40,
            "valor": [5_000.0] * 40,
        }
    )
    after = detect_day(prepare(pd.concat([tx, future])), opened, DAY, cfg)
    assert after.comunidades == before.comunidades
    pd.testing.assert_frame_equal(after.candidatas, before.candidatas)


def test_old_accounts_are_never_candidates() -> None:
    tx, accounts = _world()
    accounts["aberta_em"] = pd.Timestamp("2020-01-01", tz=TZ)
    result = detect_day(prepare(tx), accounts.set_index("id")["aberta_em"], DAY, load_config())
    assert result.comunidades == []


def test_run_period_marks_each_account_once() -> None:
    tx, accounts = _world()
    marks = run_period(tx, accounts, "2026-03-18", "2026-03-22")
    assert marks["conta"].is_unique
    assert set(marks["conta"]) == set(FIRST + AGGS)
    assert marks["ring_id"].nunique() == 1
    assert (marks["marcada_em"] >= pd.Timestamp("2026-03-18", tz=TZ)).all()


def test_ring_flag_only_after_the_mark() -> None:
    marks = pd.Series({"laranja_0": DAY})
    t = pd.Series([DAY - pd.Timedelta(seconds=1), DAY, DAY + pd.Timedelta(hours=1)])
    dest = pd.Series(["laranja_0", "laranja_0", "outra"])
    assert ring_flag(t, dest, marks).tolist() == [0, 1, 0]
    assert ring_flag(t, dest, None).tolist() == [0, 0, 0]


def test_online_ring_flag_matches_training() -> None:
    store = OnlineFeatureStore(fakeredis.FakeRedis())
    store.load_ring_marks(pd.Series({"B": DAY}))
    ms = int(DAY.timestamp() * 1000)
    assert store.compute(Tx("t1", ms - 1, "A", "B", "k", 10.0, "d"))["destino_em_anel"] == 0
    assert store.compute(Tx("t2", ms, "A", "B", "k", 10.0, "d"))["destino_em_anel"] == 1
    assert store.compute(Tx("t3", ms, "A", "C", "k", 10.0, "d"))["destino_em_anel"] == 0


def test_model_without_the_new_feature_still_scores(tmp_path) -> None:
    """O campeão da Fase 2 (24 features) continua funcionando com o cálculo de 25."""
    old = [c for c in FEATURE_COLUMNS if c != "destino_em_anel"]
    rng = np.random.default_rng(0)
    x = pd.DataFrame({c: rng.uniform(0, 100, 500) for c in old})
    x["perfil"] = pd.Categorical(rng.choice(["assalariado", "estudante"], 500))
    booster = lgb.train(
        {"objective": "binary", "verbose": -1, "num_leaves": 4},
        lgb.Dataset(x, label=(x["valor"] > 70).astype(int), categorical_feature=["perfil"]),
        num_boost_round=5,
    )
    path = tmp_path / "m.txt"
    booster.save_model(str(path))
    model = LoadedModel(lgb.Booster(model_file=str(path)), limiar=0.5, versao="t", origem="local")
    feats = {c: 1.0 for c in FEATURE_COLUMNS} | {"perfil": "estudante", "destino_em_anel": 1}
    assert model.features == old
    assert 0.0 <= model.predict(model.to_row(feats)) <= 1.0
