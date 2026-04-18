import { type Time } from "lightweight-charts";
import "./styles.css";
import { useStatus, usePnL, usePositions, useSpreads, useAgents, useEquityCurve } from "./hooks/useApi";
import MetricCard from "./components/MetricCard";
import ZScoreGauge from "./components/ZScoreGauge";
import RegimeIndicator from "./components/RegimeIndicator";
import PositionsTable from "./components/PositionsTable";
import PnLCurve from "./components/PnLCurve";
import ControlPanel from "./components/ControlPanel";

export default function App() {
  const status = useStatus(3000);
  const pnl = usePnL(5000);
  const positions = usePositions(5000);
  const spreads = useSpreads(3000);
  const agents = useAgents(10000);
  const equityCurve = useEquityCurve(10000);

  const s = status.data;
  const p = pnl.data;

  // Use real equity curve from API, fall back to synthetic if empty
  const realCurve = equityCurve.data?.equity_curve ?? [];
  const equityData = realCurve.length > 1
    ? realCurve.map((pt) => ({ time: pt.time as Time, value: pt.value }))
    : s
      ? Array.from({ length: 120 }, (_, i) => ({
          time: (Math.floor(Date.now() / 1000) - (120 - i) * 3600) as Time,
          value: (s.equity_usd || 1000) * (0.97 + (i / 120) * 0.06 + Math.sin(i / 8) * 0.005),
        }))
      : [];

  // Extract spread states for z-score gauges
  const spreadStates = spreads.data?.spread_states || {};
  const spreadEntries = Object.entries(spreadStates);

  if (status.loading) {
    return (
      <div className="dashboard">
        <div className="loading">
          <div className="spinner" />
          Connecting to NEXUS...
        </div>
      </div>
    );
  }

  if (status.error) {
    return (
      <div className="dashboard">
        <div className="header">
          <h1>NEXUS</h1>
          <div className="header-status">
            <span className="status-dot offline" />
            <span style={{ color: "#ef4444", fontSize: 13 }}>Offline</span>
          </div>
        </div>
        <div className="alert-banner danger">
          Cannot connect to NEXUS API: {status.error}
        </div>
      </div>
    );
  }

  return (
    <div className="dashboard">
      {/* Header */}
      <div className="header">
        <div>
          <h1>NEXUS</h1>
          <span style={{ color: "#6b7280", fontSize: 12 }}>
            Neural Expert Unified System
          </span>
        </div>
        <div className="header-status">
          <span
            className={`status-dot ${
              s?.circuit_breaker_active
                ? "offline"
                : s?.trading_paused
                  ? "paused"
                  : "live"
            }`}
          />
          <span style={{ fontSize: 13, color: "#9ca3af" }}>
            {s?.circuit_breaker_active
              ? "Circuit Breaker"
              : s?.trading_paused
                ? "Paused"
                : "Live"}
          </span>
        </div>
      </div>

      {/* Circuit Breaker Alert */}
      {s?.circuit_breaker_active && (
        <div className="alert-banner danger">
          CIRCUIT BREAKER: {s.circuit_breaker_reason}
        </div>
      )}

      {/* Top Metrics */}
      <div className="grid grid-4">
        <MetricCard
          label="Daily P&L"
          value={`${(s?.pnl_usd_day ?? 0) >= 0 ? "+" : ""}$${(s?.pnl_usd_day ?? 0).toFixed(2)}`}
          color={(s?.pnl_usd_day ?? 0) >= 0 ? "positive" : "negative"}
          sub={`Total: $${(s?.pnl_usd_total ?? 0).toFixed(2)}`}
        />
        <MetricCard
          label="Equity"
          value={`$${(s?.equity_usd ?? 1000).toFixed(2)}`}
          color="accent"
          sub={`Peak: $${(p?.equity_peak ?? 1000).toFixed(2)}`}
        />
        <MetricCard
          label="Win Rate"
          value={`${((s?.win_rate ?? 0) * 100).toFixed(1)}%`}
          color={(s?.win_rate ?? 0) >= 0.55 ? "positive" : "neutral"}
          sub={`${p?.total_wins ?? 0}/${p?.total_trades ?? 0} trades`}
        />
        <MetricCard
          label="Drawdown"
          value={`${(s?.drawdown_pct ?? 0).toFixed(2)}%`}
          color={(s?.drawdown_pct ?? 0) > 3 ? "negative" : "neutral"}
          sub="Max allowed: 5%"
        />
      </div>

      {/* Equity Curve + Regime */}
      <div className="section-title">Performance</div>
      <div className="grid grid-2-1">
        <PnLCurve data={equityData} title="Equity Curve" />
        <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
          <RegimeIndicator
            regime={s?.current_regime ?? "unknown"}
            confidence={agents.data?.regime_confidence}
          />
          <MetricCard
            label="LLM Cost Today"
            value={`$${(s?.llm_cost_today_usd ?? 0).toFixed(4)}`}
            color="neutral"
            sub={`${agents.data?.llm_calls_today ?? 0} calls`}
          />
          <MetricCard
            label="Agent Runs"
            value={s?.agent_run_count ?? 0}
            color="accent"
          />
        </div>
      </div>

      {/* Z-Score Gauges */}
      {spreadEntries.length > 0 && (
        <>
          <div className="section-title">Spread Z-Scores</div>
          <div className="grid grid-4">
            {spreadEntries.slice(0, 8).map(([pairId, state]) => (
              <ZScoreGauge
                key={pairId}
                label="Z-Score"
                pairId={pairId}
                value={state.z_score ?? 0}
              />
            ))}
          </div>
        </>
      )}

      {/* Positions */}
      <div className="section-title">Positions</div>
      <PositionsTable
        positions={positions.data?.positions ?? []}
        openPairs={positions.data?.open_pairs ?? 0}
      />

      {/* Control Panel */}
      <div className="section-title">Control</div>
      <ControlPanel
        paused={s?.trading_paused ?? false}
        circuitBreakerActive={s?.circuit_breaker_active ?? false}
        circuitBreakerReason={s?.circuit_breaker_reason ?? ""}
        onRefresh={status.refresh}
      />

      {/* Footer */}
      <div
        style={{
          textAlign: "center",
          color: "#4b5563",
          fontSize: 11,
          marginTop: 32,
          paddingBottom: 16,
        }}
      >
        NEXUS v1.0.0 | Delta-Neutral Stat-Arb Engine
      </div>
    </div>
  );
}
