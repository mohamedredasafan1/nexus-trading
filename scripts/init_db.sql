-- NEXUS database initialization
-- Standard PostgreSQL schema (no TimescaleDB required)

-- Trade history
CREATE TABLE IF NOT EXISTS trades (
    id BIGSERIAL PRIMARY KEY,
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

-- Spread snapshots
CREATE TABLE IF NOT EXISTS spread_snapshots (
    id BIGSERIAL PRIMARY KEY,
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

-- Agent decisions
CREATE TABLE IF NOT EXISTS agent_decisions (
    id BIGSERIAL PRIMARY KEY,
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

-- Equity curve
CREATE TABLE IF NOT EXISTS equity_snapshots (
    id BIGSERIAL PRIMARY KEY,
    ts TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    equity_usd DOUBLE PRECISION NOT NULL,
    pnl_day_usd DOUBLE PRECISION DEFAULT 0,
    drawdown_pct DOUBLE PRECISION DEFAULT 0,
    open_pairs INTEGER DEFAULT 0,
    regime TEXT
);

-- Post-mortem analysis
CREATE TABLE IF NOT EXISTS trade_postmortems (
    id BIGSERIAL PRIMARY KEY,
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

-- Time-series indexes (replace TimescaleDB hypertables)
CREATE INDEX IF NOT EXISTS idx_trades_pair_ts ON trades (pair_id, ts DESC);
CREATE INDEX IF NOT EXISTS idx_trades_ts ON trades (ts DESC);
CREATE INDEX IF NOT EXISTS idx_spreads_pair_ts ON spread_snapshots (pair_id, ts DESC);
CREATE INDEX IF NOT EXISTS idx_spreads_ts ON spread_snapshots (ts DESC);
CREATE INDEX IF NOT EXISTS idx_decisions_pair_ts ON agent_decisions (pair_id, ts DESC);
CREATE INDEX IF NOT EXISTS idx_decisions_ts ON agent_decisions (ts DESC);
CREATE INDEX IF NOT EXISTS idx_equity_ts ON equity_snapshots (ts DESC);
CREATE INDEX IF NOT EXISTS idx_postmortems_pair_ts ON trade_postmortems (pair_id, ts DESC);
CREATE INDEX IF NOT EXISTS idx_postmortems_ts ON trade_postmortems (ts DESC);

-- Daily P&L summary view (standard materialized view, no TimescaleDB)
CREATE MATERIALIZED VIEW IF NOT EXISTS daily_pnl AS
SELECT
    DATE_TRUNC('day', ts) AS day,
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

CREATE UNIQUE INDEX IF NOT EXISTS idx_daily_pnl_day_pair ON daily_pnl (day, pair_id);
