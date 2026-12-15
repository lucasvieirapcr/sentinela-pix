"""Testes da IA do analista (Fase 5), sem rede: o LLM é substituído por respostas fixas."""

from __future__ import annotations

import pandas as pd
import pytest

from ai.facts import brl, case_facts, standard_explanation
from ai.llm import LLM, LLMError, load_config, render_prompt
from ai.numbers import allowed_numbers, parse_numbers, unknown_numbers
from ai.reports import synthetic_reports
from ai.tasks import (
    MARCA_RASCUNHO,
    Classificacao,
    Explicacao,
    classify,
    draft_med,
    explain,
    fraud_types,
    keyword_classify,
)
from cases.queue import priority
from cases.simulate import customer_report, simulated_decision
from model.dataset import apply_analyst_labels

FEATURES = {
    "valor": 2350.0,
    "destinatario_novo": 1,
    "idade_conta_destino_dias": 12.7,
    "n_pix_1h": 3,
    "remetentes_distintos_destino_24h": 9,
    "destino_em_anel": 1,
    "valor_sobre_renda": 0.85,
}
SHAP = [
    {"feature": "idade_conta_destino_dias", "valor": 12.7, "contribuicao": 3.1},
    {"feature": "valor_sobre_renda", "valor": 0.85, "contribuicao": 1.2},
    {"feature": "n_pix_1h", "valor": 3, "contribuicao": -0.4},
]


class ScriptedLLM(LLM):
    """LLM de teste: devolve as respostas da lista, em ordem."""

    def __init__(self, answers: list) -> None:
        super().__init__(provedor="teste", modelo="teste", cfg=load_config())
        self.answers = list(answers)

    def generate(self, etapa, schema, prompt, *, transaction_id=None, offline=None):
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


@pytest.fixture
def facts():
    return case_facts(FEATURES, SHAP, 0.873, "segurar")


def test_brazilian_number_formats() -> None:
    assert brl(2350) == "R$ 2.350,00"
    assert parse_numbers("risco de 87%, R$ 2.350,00 em 12 dias, 0,5 vezes") == [
        87.0,
        2350.0,
        12.0,
        0.5,
    ]


def test_facts_follow_shap_and_format_values(facts) -> None:
    by_name = {f.feature: f for f in facts}
    assert by_name["score"].texto == "87%"
    assert by_name["idade_conta_destino_dias"].texto == "12 dias"
    assert by_name["idade_conta_destino_dias"].direcao == "pesou para cima"
    assert by_name["n_pix_1h"].direcao == "pesou para baixo"
    assert by_name["valor"].texto == "R$ 2.350,00"
    assert by_name["destino_em_anel"].texto == "sim"


def test_number_check_accepts_only_numbers_from_the_facts(facts) -> None:
    allowed = allowed_numbers(f.linha() for f in facts)
    good = "Risco de 87%: a conta destino tem 12 dias e o PIX é de R$ 2.350,00."
    assert unknown_numbers(good, allowed) == []
    assert unknown_numbers("A conta destino tem 13 dias.", allowed) == [13.0]
    assert unknown_numbers("Valor de R$ 2.530,00.", allowed) == [2530.0]


def test_explanation_with_wrong_number_is_retried_then_replaced(facts) -> None:
    llm = ScriptedLLM(
        [Explicacao(texto="Conta de 30 dias."), Explicacao(texto="Conta de 31 dias.")]
    )
    result = explain(llm, facts, tentativas=2)
    assert result.origem == "modelo_padrao"
    assert result.texto == standard_explanation(facts)
    assert result.numeros_reprovados == [31.0]


def test_explanation_passes_on_second_try(facts) -> None:
    llm = ScriptedLLM(
        [Explicacao(texto="Conta de 30 dias."), Explicacao(texto="Conta de 12 dias, risco 87%.")]
    )
    result = explain(llm, facts, tentativas=2)
    assert (result.origem, result.tentativas) == ("llm", 2)


def test_llm_error_falls_back_to_standard_text(facts) -> None:
    result = explain(ScriptedLLM([LLMError("fora do ar")]), facts)
    assert result.origem == "modelo_padrao"


def test_standard_explanation_passes_its_own_check(facts) -> None:
    allowed = allowed_numbers(f.linha() for f in facts)
    assert unknown_numbers(standard_explanation(facts), allowed) == []


def test_classification_outside_taxonomy_uses_keywords() -> None:
    llm = ScriptedLLM([Classificacao(tipo="inventado", confianca=0.9, justificativa="x")])
    out = classify(llm, "Não reconheço esse PIX, não fiz essa transferência.")
    assert out.tipo == "conta_invadida"


def test_keyword_baseline_on_synthetic_reports() -> None:
    reports = synthetic_reports(n_por_tipo=8)
    assert set(reports["tipo"]) == set(fraud_types())
    acc = (reports["relato"].map(lambda r: keyword_classify(r).tipo) == reports["tipo"]).mean()
    assert 0.5 < acc < 1.0  # a linha de base acerta muito, mas não tudo


def test_prompts_render_without_missing_fields() -> None:
    cfg = load_config()
    assert "$" not in render_prompt(cfg["prompts"]["explicacao"], fatos="- x: 1")
    assert "$" not in render_prompt(cfg["prompts"]["classificacao"], tipos="-", relato="oi")
    assert "$" not in render_prompt(cfg["prompts"]["med"], dados="-")


def test_offline_provider_needs_no_key(facts) -> None:
    llm = LLM.from_config(provedor="offline")
    result = explain(llm, facts)
    assert result.origem == "modelo_padrao"
    assert llm.logs[0].sucesso and llm.logs[0].custo_estimado == 0


def test_med_draft_is_always_marked() -> None:
    case = {
        "transaction_id": "tx_1",
        "ocorrida_em": pd.Timestamp("2026-07-02 14:30", tz="America/Sao_Paulo"),
        "valor": 2350.0,
        "conta_destino": "acc_9",
        "explicacao": "Conta nova.",
    }
    text = draft_med(LLM.from_config(provedor="offline"), case, "falsa_central")
    assert text.startswith(MARCA_RASCUNHO)
    assert "R$ 2.350,00" in text and "Falsa central do banco" in text


def test_priority_is_expected_loss_doubled_in_rings() -> None:
    assert priority(0.5, 1000.0, False) == 500.0
    assert priority(0.5, 1000.0, True) == 1000.0
    assert priority(0.6, 5000.0, False) > priority(0.9, 200.0, False)


def test_simulated_outside_world_is_deterministic() -> None:
    assert customer_report("tx_1", True, "troca_dispositivo") == customer_report(
        "tx_1", True, "troca_dispositivo"
    )
    assert customer_report("tx_1", True, "troca_dispositivo")[1] == "conta_invadida"
    assert customer_report("tx_2", True, "anel_laranja_repasse") == (None, None)
    decisions = [simulated_decision(f"tx_{i}", True) for i in range(2000)]
    assert 0.93 < decisions.count("fraude") / 2000 < 0.97


def test_analyst_labels_override_ground_truth(tmp_path) -> None:
    df = pd.DataFrame({"transaction_id": ["a", "b", "c"], "y": pd.Series([0, 1, 0], dtype="int8")})
    path = tmp_path / "analista.parquet"
    pd.DataFrame({"transaction_id": ["a", "b"], "rotulo": [True, False]}).to_parquet(path)
    out = apply_analyst_labels(df, path)
    assert out["y"].tolist() == [1, 0, 0]
    assert out.attrs["rotulos_analista"] == 2
    assert apply_analyst_labels(df, tmp_path / "nao_existe.parquet") is df
