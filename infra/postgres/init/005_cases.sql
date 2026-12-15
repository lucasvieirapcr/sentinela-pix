-- Fase 5: fila do analista, rótulos e registro das chamadas ao LLM.
-- Roda na criação do volume e também em `make cases` (IF NOT EXISTS).

CREATE SCHEMA IF NOT EXISTS risk;
CREATE SCHEMA IF NOT EXISTS ops;

COMMENT ON SCHEMA ops IS 'Operação: chamadas ao LLM e execuções de rotinas (Fase 5).';

-- Um caso por PIX que o score não aprovou direto (confirmar, segurar ou bloquear).
CREATE TABLE IF NOT EXISTS risk.cases (
    id                   BIGSERIAL PRIMARY KEY,
    transaction_id       TEXT NOT NULL UNIQUE REFERENCES risk.decisions (transaction_id),
    criado_em            TIMESTAMPTZ NOT NULL DEFAULT now(),
    prioridade           DOUBLE PRECISION NOT NULL,
    status               TEXT NOT NULL DEFAULT 'aberto'
                         CHECK (status IN ('aberto', 'decidido')),
    explicacao_llm       TEXT,
    explicacao_origem    TEXT CHECK (explicacao_origem IN ('llm', 'modelo_padrao')),
    relato_cliente       TEXT,
    tipo_golpe_sugerido  TEXT,
    rascunho_med         TEXT,
    analista_decisao     TEXT CHECK (analista_decisao IN ('fraude', 'legitimo')),
    analista             TEXT,
    decidido_em          TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS ix_cases_fila ON risk.cases (status, prioridade DESC);

-- Uma linha por chamada ao LLM: custo, tokens, latência e se a saída veio no formato certo.
CREATE TABLE IF NOT EXISTS ops.llm_calls (
    id               BIGSERIAL PRIMARY KEY,
    chamado_em       TIMESTAMPTZ NOT NULL DEFAULT now(),
    etapa            TEXT NOT NULL,
    prompt_versao    TEXT NOT NULL,
    provedor         TEXT NOT NULL,
    modelo           TEXT NOT NULL,
    tokens_entrada   INTEGER NOT NULL DEFAULT 0,
    tokens_saida     INTEGER NOT NULL DEFAULT 0,
    custo_estimado   DOUBLE PRECISION NOT NULL DEFAULT 0,
    latencia_ms      DOUBLE PRECISION NOT NULL,
    sucesso          BOOLEAN NOT NULL,
    erro_formato     BOOLEAN NOT NULL DEFAULT false,
    erro             TEXT,
    transaction_id   TEXT
);

CREATE INDEX IF NOT EXISTS ix_llm_calls_etapa ON ops.llm_calls (etapa, chamado_em);
