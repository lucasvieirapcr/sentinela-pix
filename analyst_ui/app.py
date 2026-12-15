"""Tela do analista: fila de casos, detalhe, explicação, relato, decisão e rascunho do MED.

Uso: streamlit run analyst_ui/app.py   (ou make analyst-ui)
"""

from __future__ import annotations

import pandas as pd
import psycopg
import streamlit as st

from ai.facts import brl, case_facts
from ai.llm import LLM
from ai.tasks import fraud_types
from cases.queue import case_row, decide
from common.settings import get_settings
from features.spec import FEATURES

st.set_page_config(page_title="Sentinela PIX · Analista", layout="wide")


@st.cache_resource
def connection() -> psycopg.Connection:
    return psycopg.connect(get_settings().postgres_conninfo, autocommit=False)


@st.cache_resource
def llm() -> LLM:
    return LLM.from_config()


def queue(conn: psycopg.Connection, status: str) -> pd.DataFrame:
    rows = conn.execute(
        """
        SELECT c.id, c.prioridade, d.decisao, s.score, (s.features->>'valor')::float AS valor,
               (s.features->>'destino_em_anel') = '1' AS anel, c.tipo_golpe_sugerido,
               c.criado_em, c.analista_decisao
        FROM risk.cases c
        JOIN risk.scores s USING (transaction_id)
        JOIN risk.decisions d USING (transaction_id)
        WHERE c.status = %s
        ORDER BY c.prioridade DESC
        LIMIT 500
        """,
        (status,),
    ).fetchall()
    conn.commit()
    cols = [
        "caso",
        "prioridade",
        "decisão",
        "score",
        "valor",
        "anel",
        "tipo sugerido",
        "aberto em",
        "analista",
    ]
    return pd.DataFrame(rows, columns=cols)


conn = connection()
st.title("Fila do analista")
st.caption(
    "Dados sintéticos. Projeto educacional: não representa nenhuma instituição real. "
    f"IA: {llm().provedor} / {llm().modelo}."
)

aba = st.sidebar.radio("Casos", ["Abertos", "Decididos"])
fila = queue(conn, "aberto" if aba == "Abertos" else "decidido")
st.sidebar.metric("Casos nesta lista", len(fila))
if fila.empty:
    st.info("Nenhum caso. Rode `make cases` para abrir os casos dos PIX não aprovados.")
    st.stop()

st.dataframe(
    fila.assign(
        valor=fila["valor"].map(brl),
        score=fila["score"].map(lambda v: "> 99%" if v > 0.99 else f"{v:.1%}"),
    ),
    hide_index=True,
    use_container_width=True,
    height=260,
)
case_id = st.selectbox("Abrir caso", fila["caso"].tolist())
case = case_row(conn, int(case_id))
conn.commit()

col1, col2 = st.columns([3, 2])
with col1:
    risco = "> 99%" if case["score"] > 0.99 else f"{case['score']:.1%}"
    st.subheader(f"Caso {case['id']} · {case['decisao']} · risco {risco}")
    st.write(
        f"**{brl(case['valor'])}** em {case['ocorrida_em']:%d/%m/%Y %H:%M} · "
        f"de `{case['conta_origem']}` para `{case['conta_destino']}`"
    )
    origem = {"llm": "gerada pelo LLM e conferida", "modelo_padrao": "texto padrão, sem LLM"}
    st.markdown("**Por que parou**")
    st.info(
        f"{case['explicacao_llm'] or '(sem explicação ainda)'}\n\n"
        f"_Origem: {origem.get(case['explicacao_origem'], '-')}_"
    )
    st.markdown("**Fatos do caso** (todo número da explicação vem desta lista)")
    facts = case_facts(case["features"], case["shap_top"], case["score"], case["decisao"])
    st.dataframe(
        pd.DataFrame(
            [
                {"fato": f.descricao, "valor": f.texto, "peso no score": f.direcao or ""}
                for f in facts
            ]
        ),
        hide_index=True,
        use_container_width=True,
    )
    with st.expander("Todas as features"):
        st.dataframe(
            pd.DataFrame(
                [
                    {"feature": k, "significado": FEATURES.get(k, ""), "valor": v}
                    for k, v in case["features"].items()
                ]
            ),
            hide_index=True,
            use_container_width=True,
        )

with col2:
    st.markdown("**Relato do cliente**")
    if case["relato_cliente"]:
        st.write(f"> {case['relato_cliente']}")
        tipo = case["tipo_golpe_sugerido"]
        st.write(f"Tipo sugerido: **{fraud_types().get(tipo, {}).get('nome', tipo)}**")
        st.caption("Sugestão automática: confira com o relato antes de decidir.")
    else:
        st.write("O cliente não entrou em contato.")

    st.markdown("**Decisão**")
    if case["status"] == "decidido":
        st.success(f"Decidido como **{case['analista_decisao']}** por {case['analista']}.")
    else:
        analista = st.text_input("Seu nome", value="analista_1")
        b1, b2 = st.columns(2)
        if b1.button("Confirmar fraude", type="primary", use_container_width=True):
            decide(conn, llm(), int(case_id), "fraude", analista)
            st.rerun()
        if b2.button("É legítimo", use_container_width=True):
            decide(conn, llm(), int(case_id), "legitimo", analista)
            st.rerun()
    if case["rascunho_med"]:
        st.markdown("**Rascunho do pedido de devolução (MED)**")
        st.text_area("Revise antes de usar", case["rascunho_med"], height=260)
