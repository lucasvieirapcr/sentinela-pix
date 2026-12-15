-- Fase 3: scores e decisões do score em tempo real.
-- Roda na criação do volume e também na partida do consumidor (IF NOT EXISTS).

CREATE SCHEMA IF NOT EXISTS risk;

COMMENT ON SCHEMA risk IS 'Score de risco, decisões, casos e anéis (Fases 3 a 5).';

CREATE TABLE IF NOT EXISTS risk.scores (
    transaction_id  TEXT PRIMARY KEY,
    score           DOUBLE PRECISION NOT NULL,
    versao_modelo   TEXT NOT NULL,
    latencia_ms     DOUBLE PRECISION NOT NULL,
    features        JSONB NOT NULL,
    shap_top        JSONB NOT NULL,
    pontuado_em     TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS risk.decisions (
    transaction_id  TEXT PRIMARY KEY REFERENCES risk.scores (transaction_id),
    decisao         TEXT NOT NULL CHECK (decisao IN ('aprovar', 'confirmar', 'segurar', 'bloquear')),
    regra           TEXT NOT NULL,
    decidido_em     TIMESTAMPTZ NOT NULL
);

CREATE INDEX IF NOT EXISTS ix_decisions_decisao_tempo ON risk.decisions (decisao, decidido_em);
