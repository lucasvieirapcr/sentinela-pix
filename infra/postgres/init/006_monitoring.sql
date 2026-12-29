-- Fase 6: desafiante em modo sombra e sinais de deriva.
-- Roda na criação do volume e também na partida do consumidor e em `make drift`.

CREATE SCHEMA IF NOT EXISTS risk;
CREATE SCHEMA IF NOT EXISTS ops;

-- Score do desafiante para o mesmo PIX. Nenhuma decisão lê esta tabela.
CREATE TABLE IF NOT EXISTS risk.shadow_scores (
    transaction_id  TEXT PRIMARY KEY,
    score           DOUBLE PRECISION NOT NULL,
    alertaria       BOOLEAN NOT NULL,
    versao_modelo   TEXT NOT NULL,
    latencia_ms     DOUBLE PRECISION NOT NULL,
    pontuado_em     TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS ix_shadow_tempo ON risk.shadow_scores (pontuado_em);
CREATE INDEX IF NOT EXISTS ix_scores_tempo ON risk.scores (pontuado_em);

CREATE TABLE IF NOT EXISTS ops.drift_daily (
    dia            DATE NOT NULL,
    sinal          TEXT NOT NULL,
    feature        TEXT NOT NULL DEFAULT '',
    valor          DOUBLE PRECISION NOT NULL,
    limite         DOUBLE PRECISION NOT NULL,
    disparou       BOOLEAN NOT NULL,
    versao_modelo  TEXT NOT NULL,
    PRIMARY KEY (dia, sinal, feature, versao_modelo)
);

-- Resultado por dia, com o gabarito (só avaliação): alimenta os painéis de risco e de modelo.
CREATE TABLE IF NOT EXISTS ops.risk_daily (
    dia                DATE NOT NULL,
    modelo             TEXT NOT NULL CHECK (modelo IN ('campeao', 'desafiante')),
    versao_modelo      TEXT NOT NULL,
    transacoes         INTEGER NOT NULL,
    fraudes            INTEGER NOT NULL,
    alertas            INTEGER NOT NULL,
    fraudes_pegas      INTEGER NOT NULL,
    falsos_positivos   INTEGER NOT NULL,
    prejuizo_evitado   DOUBLE PRECISION NOT NULL,
    prejuizo_perdido   DOUBLE PRECISION NOT NULL,
    PRIMARY KEY (dia, modelo)
);
