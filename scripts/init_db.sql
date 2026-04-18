-- NEXUS database initialization
-- TimescaleDB hypertable setup for time-series data

CREATE EXTENSION IF NOT EXISTS timescaledb CASCADE;

-- Trade history
CREATE TABLE IF NOT EXISTS trades (
    id BIGSERIAL,
    ts TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    pair_id TEXT NOT NULL,
    symbol_a TEXT NOT NULL,
    symbol_b TEXT NOT NULL,
    direction TEXT NOT NULL,
    entry_z DOUBLE PRECISION,
    exit_z DOUBLE PRECISION,
    entry_price_a DOUBLE PRECISION,
    entry_price_b DOUBLE PRECISION,
    exit_price_a DOUBLE PRECISION,
    exit_price_b DOUBLE PRECISION,
    hedge_ratio DOUBLE PRECISION,
    pnl_usd DOUBLE PRECISION DEFAULT 0,
    commission_usd DOUBLE PRECISION DEFAULT 0,
    funding_usd DOUBLE PRECISION DEFAULT 0,
    regime TEXT,
    duration_seconds INTEGER,
    decision_id TEXT,
    trace_id TEXT,
    metadata JSONB DEFAULT '{}'
);
SELECT create_hypertable('trades', 'ts', if_not_exists => TRUE);

-- Spread snapshots
CREATE TABLE IF NOT EXISTS spread_snapshots (
    ts TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    pair_id TEXT NOT NULL,
    z_score DOUBLE PRECISION,
    spread_value DOUBLE PRECISION,
    hedge_ratio DOUBLE PRECISION,
    half_life DOUBLE PRECISION,
    correlation DOUBLE PRECISION,
    adf_pvalue DOUBLE PRECISION,
    regime TEXT,
    price_a DOUBLE PRECISION,
    price_b DOUBLE PRECISION
);
SELECT create_hypertable('spread_snapshots', 'ts', if_not_exists => TRUE);

-- Agent decisions
CREATE TABLE IF NOT EXISTS agent_decisions (
    ts TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    decision_id TEXT UNIQUE NOT NULL,
    pair_id TEXT NOT NULL,
    action TEXT NOT NULL,
    confidence TEXT,
    regime TEXT,
    z_score DOUBLE PRECISION,
    risk_vetoed BOOLEAN DEFAULT FALSE,
    veto_reason TEXT,
    consensus BOOLEAN DEFAULT FALSE,
    vote_count INTEGER,
    trace_id TEXT,
    metadata JSONB DEFAULT '{}'
);
SELECT create_hypertable('agent_decisions', 'ts', if_not_exists => TRUE);

-- Equity curve
CREATE TABLE IF NOT EXISTS equity_snapshots (
    ts TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    equity_usd DOUBLE PRECISION NOT NULL,
    pnl_day_usd DOUBLE PRECISION DEFAULT 0,
    drawdown_pct DOUBLE PRECISION DEFAULT 0,
    open_pairs INTEGER DEFAULT 0,
    regime TEXT
);
SELECT create_hypertable('equity_snapshots', 'ts', if_not_exists => TRUE);

-- Post-mortem analysis
CREATE TABLE IF NOT EXISTS trade_postmortems (
    ts TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    trade_id TEXT NOT NULL,
    pair_id TEXT NOT NULL,
    pnl_usd DOUBLE PRECISION,
    outcome TEXT,
    grade TEXT,
    lessons JSONB DEFAULT '[]',
    regime TEXT,
    entry_z DOUBLE PRECISION,
    exit_z DOUBLE PRECISION,
    agent_consensus TEXT,
    analysis JSONB DEFAULT '{}'
);
SELECT create_hypertable('trade_postmortems', 'ts', if_not_exists => TRUE);

-- Indexes
CREATE INDEX IF NOT EXISTS idx_trades_pair ON trades (pair_id, ts DESC);
CREATE INDEX IF NOT EXISTS idx_spreads_pair ON spread_snapshots (pair_id, ts DESC);
CREATE INDEX IF NOT EXISTS idx_decisions_pair ON agent_decisions (pair_id, ts DESC);
CREATE INDEX IF NOT EXISTS idx_equity_ts ON equity_snapshots (ts DESC);
CREATE INDEX IF NOT EXISTS idx_postmortems_pair ON trade_postmortems (pair_id, ts DESC);

-- Continuous aggregates for daily summaries
CREATE MATERIALIZED VIEW IF NOT EXISTS daily_pnl
WITH (timescaledb.continuous) AS
SELECT
    time_bucket('1 day', ts) AS day,
    pair_id,
    COUNT(*) AS trade_count,
    SUM(CASE WHEN pnl_usd > 0 THEN 1 ELSE 0 END) AS wins,
    SUM(pnl_usd) AS total_pnl,
    AVG(pnl_usd) AS avg_pnl,
    MAX(pnl_usd) AS best_trade,
    MIN(pnl_usd) AS worst_trade,
    SUM(commission_usd) AS total_commission,
    SUM(funding_usd) AS total_funding
FROM trades
GROUP BY day, pair_id
WITH NO DATA;
