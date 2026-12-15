-- Fase 4: anéis de contas laranja encontrados pela detecção diária no grafo.
-- Roda na criação do volume e também em `make graph` (IF NOT EXISTS).

CREATE SCHEMA IF NOT EXISTS risk;

CREATE TABLE IF NOT EXISTS risk.rings (
    ring_id       TEXT PRIMARY KEY,
    contas        TEXT[] NOT NULL,
    detectado_em  TIMESTAMPTZ NOT NULL,
    metricas      JSONB NOT NULL
);

-- Uma linha por conta marcada, com o instante da marcação: é o que a feature
-- destino_em_anel consulta (só vale para PIX posteriores à marcação).
CREATE TABLE IF NOT EXISTS risk.ring_accounts (
    conta       TEXT PRIMARY KEY,
    ring_id     TEXT NOT NULL REFERENCES risk.rings (ring_id),
    camada      SMALLINT NOT NULL,
    marcada_em  TIMESTAMPTZ NOT NULL
);
