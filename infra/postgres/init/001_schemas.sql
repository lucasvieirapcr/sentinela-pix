-- Schemas e tabelas da Fase 1 (banco simulado e gabarito).
-- Executado automaticamente pelo Postgres na primeira inicialização do volume.
-- Os schemas risk, ops e evals serão criados nas fases seguintes.

CREATE SCHEMA IF NOT EXISTS bank;
CREATE SCHEMA IF NOT EXISTS sim;

COMMENT ON SCHEMA bank IS 'Dados operacionais do banco simulado (o que o banco enxerga).';
COMMENT ON SCHEMA sim IS 'Gabarito do simulador. Acessível apenas para avaliação, nunca para o modelo em tempo real.';

CREATE TABLE IF NOT EXISTS bank.customers (
    id            TEXT PRIMARY KEY,
    perfil        TEXT NOT NULL,
    renda_mensal  NUMERIC(12, 2) NOT NULL,
    criado_em     TIMESTAMPTZ NOT NULL
);

CREATE TABLE IF NOT EXISTS bank.accounts (
    id           TEXT PRIMARY KEY,
    customer_id  TEXT NOT NULL REFERENCES bank.customers (id),
    aberta_em    TIMESTAMPTZ NOT NULL,
    status       TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS bank.devices (
    id            TEXT PRIMARY KEY,
    customer_id   TEXT NOT NULL REFERENCES bank.customers (id),
    primeiro_uso  TIMESTAMPTZ NOT NULL,
    ultimo_uso    TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS bank.pix_keys (
    chave       TEXT PRIMARY KEY,
    account_id  TEXT NOT NULL REFERENCES bank.accounts (id),
    tipo        TEXT NOT NULL,
    criada_em   TIMESTAMPTZ NOT NULL
);

-- Sem chaves estrangeiras na tabela de transações: a carga em lote (COPY) de milhões
-- de linhas fica muito mais rápida, e a integridade é garantida pelo simulador e pelos testes.
CREATE TABLE IF NOT EXISTS bank.transactions (
    id             TEXT PRIMARY KEY,
    ocorrida_em    TIMESTAMPTZ NOT NULL,
    conta_origem   TEXT NOT NULL,
    conta_destino  TEXT NOT NULL,
    chave_destino  TEXT NOT NULL,
    valor          NUMERIC(14, 2) NOT NULL CHECK (valor > 0),
    device_id      TEXT NOT NULL,
    canal          TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS ix_transactions_origem_tempo ON bank.transactions (conta_origem, ocorrida_em);
CREATE INDEX IF NOT EXISTS ix_transactions_destino_tempo ON bank.transactions (conta_destino, ocorrida_em);
CREATE INDEX IF NOT EXISTS ix_transactions_tempo ON bank.transactions (ocorrida_em);

CREATE TABLE IF NOT EXISTS sim.ground_truth (
    transaction_id  TEXT PRIMARY KEY,
    is_fraud        BOOLEAN NOT NULL,
    fraud_type      TEXT,
    ring_id         TEXT,
    scenario        TEXT NOT NULL
);

COMMENT ON COLUMN sim.ground_truth.scenario IS
    'Cenário que gerou a transação (normal, recorrente, compra_alta, ...). Útil para analisar falsos positivos.';

CREATE TABLE IF NOT EXISTS sim.ring_accounts (
    account_id  TEXT PRIMARY KEY,
    ring_id     TEXT NOT NULL,
    camada      SMALLINT NOT NULL
);
