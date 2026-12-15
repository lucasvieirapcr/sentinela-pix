-- Resultados das avaliações (Fase 2 em diante). Idempotente: o `make eval` também roda este
-- arquivo, porque os scripts de init só são executados quando o volume é criado.

CREATE SCHEMA IF NOT EXISTS evals;

COMMENT ON SCHEMA evals IS 'Métricas de cada avaliação: modelo, grafo, IA generativa e deriva.';

CREATE TABLE IF NOT EXISTS evals.results (
    id            bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    execucao      text        NOT NULL,
    conjunto      text        NOT NULL,
    metrica       text        NOT NULL,
    valor         double precision NOT NULL,
    versao_modelo text        NOT NULL,
    executado_em  timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS ix_results_metrica ON evals.results (metrica, executado_em);
