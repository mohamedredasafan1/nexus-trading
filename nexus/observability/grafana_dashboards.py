"""Grafana dashboard — JSON dashboard model export for NEXUS monitoring.

Generates Grafana dashboard JSON that can be imported into any
Grafana instance. Dashboards connect to Prometheus/InfluxDB metrics
exported by the NEXUS trading engine.

Features:
- Main overview dashboard (equity, P&L, positions, risk)
- Execution quality dashboard (slippage, fill rates, venue comparison)
- Risk monitoring dashboard (VaR, drawdown, margin, Greeks)
- Strategy performance dashboard (per-pair, per-strategy attribution)
- Agent AI dashboard (LLM costs, accuracy, consensus rates)
- Market microstructure dashboard (spreads, depth, toxicity)
"""

from __future__ import annotations

import json
import time
from typing import Any

import structlog

logger = structlog.get_logger(__name__)


class GrafanaDashboardBuilder:
    """
    Builds Grafana dashboard JSON for NEXUS monitoring.

    Generates complete dashboard definitions that can be imported
    into Grafana via the dashboard API or JSON import.
    """

    def __init__(self, datasource: str = "Prometheus") -> None:
        self.datasource = datasource
        self._dashboards: dict[str, dict] = {}

    def build_all(self) -> dict[str, dict]:
        """Build all NEXUS dashboards."""
        self._dashboards = {
            "nexus_overview": self._build_overview_dashboard(),
            "nexus_execution": self._build_execution_dashboard(),
            "nexus_risk": self._build_risk_dashboard(),
            "nexus_strategies": self._build_strategy_dashboard(),
            "nexus_agents": self._build_agent_dashboard(),
            "nexus_microstructure": self._build_microstructure_dashboard(),
        }
        return self._dashboards

    def export_json(self, dashboard_name: str) -> str:
        """Export a single dashboard as JSON string."""
        if dashboard_name not in self._dashboards:
            self.build_all()
        dashboard = self._dashboards.get(dashboard_name, {})
        return json.dumps(dashboard, indent=2)

    def export_all_json(self) -> dict[str, str]:
        """Export all dashboards as JSON strings."""
        if not self._dashboards:
            self.build_all()
        return {name: json.dumps(d, indent=2) for name, d in self._dashboards.items()}

    # ── Dashboard Builders ───────────────────────────────────────────────

    def _build_overview_dashboard(self) -> dict:
        """Main NEXUS overview dashboard."""
        return {
            "dashboard": {
                "id": None,
                "uid": "nexus-overview",
                "title": "NEXUS Trading Engine — Overview",
                "tags": ["nexus", "trading", "overview"],
                "timezone": "utc",
                "refresh": "10s",
                "time": {"from": "now-24h", "to": "now"},
                "panels": [
                    # Row 1: Key metrics
                    self._stat_panel(
                        title="Portfolio Equity", gridPos={"h": 4, "w": 4, "x": 0, "y": 0},
                        expr="nexus_portfolio_equity_usd", unit="currencyUSD", decimals=2,
                    ),
                    self._stat_panel(
                        title="Daily P&L", gridPos={"h": 4, "w": 4, "x": 4, "y": 0},
                        expr="nexus_daily_pnl_usd", unit="currencyUSD", decimals=2,
                        thresholds=[{"color": "red", "value": None}, {"color": "green", "value": 0}],
                    ),
                    self._stat_panel(
                        title="Open Pairs", gridPos={"h": 4, "w": 3, "x": 8, "y": 0},
                        expr="nexus_open_pairs_count",
                    ),
                    self._stat_panel(
                        title="Win Rate", gridPos={"h": 4, "w": 3, "x": 11, "y": 0},
                        expr="nexus_win_rate", unit="percentunit", decimals=1,
                    ),
                    self._stat_panel(
                        title="Net Delta", gridPos={"h": 4, "w": 3, "x": 14, "y": 0},
                        expr="nexus_net_delta_usd", unit="currencyUSD",
                        thresholds=[{"color": "red", "value": None}, {"color": "green", "value": -100}, {"color": "red", "value": 100}],
                    ),
                    self._stat_panel(
                        title="Circuit Breaker", gridPos={"h": 4, "w": 3, "x": 17, "y": 0},
                        expr="nexus_circuit_breaker_active",
                        thresholds=[{"color": "green", "value": None}, {"color": "red", "value": 1}],
                    ),
                    self._gauge_panel(
                        title="Margin Utilization", gridPos={"h": 4, "w": 4, "x": 20, "y": 0},
                        expr="nexus_margin_utilization_pct", min_val=0, max_val=100,
                        thresholds=[{"color": "green", "value": None}, {"color": "yellow", "value": 60}, {"color": "red", "value": 80}],
                    ),

                    # Row 2: Equity curve and P&L
                    self._timeseries_panel(
                        title="Equity Curve", gridPos={"h": 8, "w": 12, "x": 0, "y": 4},
                        targets=[
                            {"expr": "nexus_portfolio_equity_usd", "legendFormat": "Equity"},
                            {"expr": "nexus_equity_peak_usd", "legendFormat": "High-Water Mark"},
                        ],
                    ),
                    self._timeseries_panel(
                        title="P&L by Strategy", gridPos={"h": 8, "w": 12, "x": 12, "y": 4},
                        targets=[
                            {"expr": 'nexus_strategy_pnl_usd{strategy="stat_arb"}', "legendFormat": "Stat Arb"},
                            {"expr": 'nexus_strategy_pnl_usd{strategy="funding_arb"}', "legendFormat": "Funding Arb"},
                            {"expr": 'nexus_strategy_pnl_usd{strategy="mr_grid"}', "legendFormat": "MR Grid"},
                        ],
                    ),

                    # Row 3: Positions and spreads
                    self._table_panel(
                        title="Active Positions", gridPos={"h": 8, "w": 12, "x": 0, "y": 12},
                        expr="nexus_position_pnl_usd",
                        columns=["pair", "side", "pnl_usd", "z_score", "hold_hours"],
                    ),
                    self._timeseries_panel(
                        title="Spread Z-Scores", gridPos={"h": 8, "w": 12, "x": 12, "y": 12},
                        targets=[
                            {"expr": "nexus_spread_zscore", "legendFormat": "{{pair}}"},
                        ],
                    ),

                    # Row 4: Market regime and funding
                    self._timeseries_panel(
                        title="Market Regime", gridPos={"h": 6, "w": 12, "x": 0, "y": 20},
                        targets=[
                            {"expr": "nexus_regime_confidence", "legendFormat": "{{regime}}"},
                        ],
                    ),
                    self._timeseries_panel(
                        title="Funding Rates", gridPos={"h": 6, "w": 12, "x": 12, "y": 20},
                        targets=[
                            {"expr": "nexus_funding_rate", "legendFormat": "{{instrument}}"},
                        ],
                    ),
                ],
            },
        }

    def _build_execution_dashboard(self) -> dict:
        """Execution quality monitoring dashboard."""
        return {
            "dashboard": {
                "id": None,
                "uid": "nexus-execution",
                "title": "NEXUS — Execution Quality",
                "tags": ["nexus", "execution"],
                "timezone": "utc",
                "refresh": "30s",
                "time": {"from": "now-24h", "to": "now"},
                "panels": [
                    self._stat_panel(
                        title="Avg Slippage (bps)", gridPos={"h": 4, "w": 4, "x": 0, "y": 0},
                        expr="nexus_avg_slippage_bps", decimals=2,
                    ),
                    self._stat_panel(
                        title="Fill Rate", gridPos={"h": 4, "w": 4, "x": 4, "y": 0},
                        expr="nexus_fill_rate", unit="percentunit",
                    ),
                    self._stat_panel(
                        title="Maker Ratio", gridPos={"h": 4, "w": 4, "x": 8, "y": 0},
                        expr="nexus_maker_ratio", unit="percentunit",
                    ),
                    self._stat_panel(
                        title="Total Commission", gridPos={"h": 4, "w": 4, "x": 12, "y": 0},
                        expr="nexus_total_commission_usd", unit="currencyUSD",
                    ),
                    self._stat_panel(
                        title="Execution Score", gridPos={"h": 4, "w": 4, "x": 16, "y": 0},
                        expr="nexus_execution_quality_score",
                        thresholds=[{"color": "red", "value": None}, {"color": "yellow", "value": 50}, {"color": "green", "value": 75}],
                    ),
                    self._timeseries_panel(
                        title="Slippage Over Time", gridPos={"h": 8, "w": 12, "x": 0, "y": 4},
                        targets=[
                            {"expr": 'nexus_slippage_bps{venue="hyperliquid"}', "legendFormat": "Hyperliquid"},
                            {"expr": 'nexus_slippage_bps{venue="binance"}', "legendFormat": "Binance"},
                        ],
                    ),
                    self._timeseries_panel(
                        title="Venue Latency (ms)", gridPos={"h": 8, "w": 12, "x": 12, "y": 4},
                        targets=[
                            {"expr": "nexus_venue_latency_ms", "legendFormat": "{{venue}}"},
                        ],
                    ),
                    self._barchart_panel(
                        title="Orders by Strategy Type", gridPos={"h": 6, "w": 12, "x": 0, "y": 12},
                        expr='sum by (strategy) (nexus_orders_total)',
                    ),
                    self._barchart_panel(
                        title="Commission by Venue", gridPos={"h": 6, "w": 12, "x": 12, "y": 12},
                        expr='sum by (venue) (nexus_commission_usd)',
                    ),
                ],
            },
        }

    def _build_risk_dashboard(self) -> dict:
        """Risk monitoring dashboard."""
        return {
            "dashboard": {
                "id": None,
                "uid": "nexus-risk",
                "title": "NEXUS — Risk Monitoring",
                "tags": ["nexus", "risk"],
                "timezone": "utc",
                "refresh": "30s",
                "time": {"from": "now-7d", "to": "now"},
                "panels": [
                    self._stat_panel(
                        title="VaR (95%)", gridPos={"h": 4, "w": 4, "x": 0, "y": 0},
                        expr="nexus_var_95_usd", unit="currencyUSD",
                    ),
                    self._stat_panel(
                        title="CVaR (95%)", gridPos={"h": 4, "w": 4, "x": 4, "y": 0},
                        expr="nexus_cvar_95_usd", unit="currencyUSD",
                    ),
                    self._stat_panel(
                        title="Max Drawdown", gridPos={"h": 4, "w": 4, "x": 8, "y": 0},
                        expr="nexus_max_drawdown_pct", unit="percent",
                        thresholds=[{"color": "green", "value": None}, {"color": "yellow", "value": 3}, {"color": "red", "value": 5}],
                    ),
                    self._gauge_panel(
                        title="Liquidation Buffer", gridPos={"h": 4, "w": 4, "x": 12, "y": 0},
                        expr="nexus_liquidation_buffer_pct", min_val=0, max_val=100,
                        thresholds=[{"color": "red", "value": None}, {"color": "yellow", "value": 15}, {"color": "green", "value": 30}],
                    ),
                    self._stat_panel(
                        title="Portfolio Delta", gridPos={"h": 4, "w": 4, "x": 16, "y": 0},
                        expr="nexus_portfolio_delta_usd", unit="currencyUSD",
                    ),
                    self._stat_panel(
                        title="Tail Risk Score", gridPos={"h": 4, "w": 4, "x": 20, "y": 0},
                        expr="nexus_tail_risk_score",
                        thresholds=[{"color": "green", "value": None}, {"color": "yellow", "value": 0.3}, {"color": "red", "value": 0.6}],
                    ),
                    self._timeseries_panel(
                        title="Drawdown", gridPos={"h": 8, "w": 12, "x": 0, "y": 4},
                        targets=[
                            {"expr": "nexus_drawdown_pct", "legendFormat": "Drawdown %"},
                        ],
                    ),
                    self._timeseries_panel(
                        title="Correlation Stability", gridPos={"h": 8, "w": 12, "x": 12, "y": 4},
                        targets=[
                            {"expr": "nexus_pair_correlation", "legendFormat": "{{pair}}"},
                        ],
                    ),
                    self._timeseries_panel(
                        title="VaR Time Series", gridPos={"h": 6, "w": 12, "x": 0, "y": 12},
                        targets=[
                            {"expr": "nexus_var_95_usd", "legendFormat": "VaR 95%"},
                            {"expr": "nexus_var_99_usd", "legendFormat": "VaR 99%"},
                            {"expr": "nexus_daily_pnl_usd", "legendFormat": "Actual P&L"},
                        ],
                    ),
                    self._timeseries_panel(
                        title="Portfolio Greeks", gridPos={"h": 6, "w": 12, "x": 12, "y": 12},
                        targets=[
                            {"expr": "nexus_portfolio_delta_usd", "legendFormat": "Delta"},
                            {"expr": "nexus_portfolio_gamma_usd", "legendFormat": "Gamma"},
                            {"expr": "nexus_portfolio_theta_usd", "legendFormat": "Theta (Funding)"},
                        ],
                    ),
                ],
            },
        }

    def _build_strategy_dashboard(self) -> dict:
        """Strategy performance dashboard."""
        return {
            "dashboard": {
                "id": None,
                "uid": "nexus-strategies",
                "title": "NEXUS — Strategy Performance",
                "tags": ["nexus", "strategies"],
                "timezone": "utc",
                "refresh": "1m",
                "time": {"from": "now-30d", "to": "now"},
                "panels": [
                    self._timeseries_panel(
                        title="Cumulative P&L by Strategy", gridPos={"h": 8, "w": 24, "x": 0, "y": 0},
                        targets=[
                            {"expr": "nexus_strategy_cumulative_pnl_usd", "legendFormat": "{{strategy}}"},
                        ],
                    ),
                    self._barchart_panel(
                        title="Win Rate by Strategy", gridPos={"h": 6, "w": 8, "x": 0, "y": 8},
                        expr="nexus_strategy_win_rate",
                    ),
                    self._barchart_panel(
                        title="Sharpe by Strategy", gridPos={"h": 6, "w": 8, "x": 8, "y": 8},
                        expr="nexus_strategy_sharpe",
                    ),
                    self._barchart_panel(
                        title="Trade Count by Strategy", gridPos={"h": 6, "w": 8, "x": 16, "y": 8},
                        expr="nexus_strategy_trade_count",
                    ),
                    self._table_panel(
                        title="Pair Performance", gridPos={"h": 8, "w": 24, "x": 0, "y": 14},
                        expr="nexus_pair_pnl_usd",
                        columns=["pair", "strategy", "pnl_usd", "trades", "win_rate", "sharpe", "avg_hold_hours"],
                    ),
                    self._timeseries_panel(
                        title="Pair Rotation Scores", gridPos={"h": 6, "w": 12, "x": 0, "y": 22},
                        targets=[
                            {"expr": "nexus_pair_score", "legendFormat": "{{pair}}"},
                        ],
                    ),
                    self._timeseries_panel(
                        title="Grid P&L (MR Grid)", gridPos={"h": 6, "w": 12, "x": 12, "y": 22},
                        targets=[
                            {"expr": "nexus_grid_pnl_usd", "legendFormat": "{{pair}}"},
                            {"expr": "nexus_grid_roundtrips", "legendFormat": "{{pair}} roundtrips"},
                        ],
                    ),
                ],
            },
        }

    def _build_agent_dashboard(self) -> dict:
        """AI Agent monitoring dashboard."""
        return {
            "dashboard": {
                "id": None,
                "uid": "nexus-agents",
                "title": "NEXUS — AI Agent Swarm",
                "tags": ["nexus", "agents", "ai"],
                "timezone": "utc",
                "refresh": "30s",
                "time": {"from": "now-24h", "to": "now"},
                "panels": [
                    self._stat_panel(
                        title="Agent Runs Today", gridPos={"h": 4, "w": 4, "x": 0, "y": 0},
                        expr="nexus_agent_runs_total",
                    ),
                    self._stat_panel(
                        title="LLM Cost Today", gridPos={"h": 4, "w": 4, "x": 4, "y": 0},
                        expr="nexus_llm_cost_usd_today", unit="currencyUSD", decimals=4,
                    ),
                    self._stat_panel(
                        title="Consensus Rate", gridPos={"h": 4, "w": 4, "x": 8, "y": 0},
                        expr="nexus_consensus_rate", unit="percentunit",
                    ),
                    self._stat_panel(
                        title="Risk Vetoes", gridPos={"h": 4, "w": 4, "x": 12, "y": 0},
                        expr="nexus_risk_vetoes_total",
                    ),
                    self._stat_panel(
                        title="Avg Latency", gridPos={"h": 4, "w": 4, "x": 16, "y": 0},
                        expr="nexus_agent_avg_latency_ms", unit="ms",
                    ),
                    self._timeseries_panel(
                        title="Agent Accuracy Over Time", gridPos={"h": 8, "w": 12, "x": 0, "y": 4},
                        targets=[
                            {"expr": "nexus_agent_accuracy", "legendFormat": "{{agent}}"},
                        ],
                    ),
                    self._timeseries_panel(
                        title="LLM Token Usage", gridPos={"h": 8, "w": 12, "x": 12, "y": 4},
                        targets=[
                            {"expr": "rate(nexus_llm_tokens_total[5m])", "legendFormat": "{{model}}"},
                        ],
                    ),
                    self._barchart_panel(
                        title="Agent Verdict Distribution", gridPos={"h": 6, "w": 12, "x": 0, "y": 12},
                        expr='sum by (verdict) (nexus_agent_verdicts_total)',
                    ),
                    self._timeseries_panel(
                        title="Agent Calibration (Predicted vs Actual)", gridPos={"h": 6, "w": 12, "x": 12, "y": 12},
                        targets=[
                            {"expr": "nexus_agent_predicted_confidence", "legendFormat": "Predicted"},
                            {"expr": "nexus_agent_actual_outcome", "legendFormat": "Actual"},
                        ],
                    ),
                ],
            },
        }

    def _build_microstructure_dashboard(self) -> dict:
        """Market microstructure dashboard."""
        return {
            "dashboard": {
                "id": None,
                "uid": "nexus-microstructure",
                "title": "NEXUS — Market Microstructure",
                "tags": ["nexus", "microstructure"],
                "timezone": "utc",
                "refresh": "10s",
                "time": {"from": "now-6h", "to": "now"},
                "panels": [
                    self._timeseries_panel(
                        title="Effective Spread (bps)", gridPos={"h": 8, "w": 12, "x": 0, "y": 0},
                        targets=[
                            {"expr": "nexus_effective_spread_bps", "legendFormat": "{{instrument}}"},
                        ],
                    ),
                    self._timeseries_panel(
                        title="Book Imbalance", gridPos={"h": 8, "w": 12, "x": 12, "y": 0},
                        targets=[
                            {"expr": "nexus_book_imbalance", "legendFormat": "{{instrument}}"},
                        ],
                    ),
                    self._timeseries_panel(
                        title="VPIN (Toxicity)", gridPos={"h": 6, "w": 12, "x": 0, "y": 8},
                        targets=[
                            {"expr": "nexus_vpin", "legendFormat": "{{instrument}}"},
                        ],
                    ),
                    self._timeseries_panel(
                        title="Kyle's Lambda", gridPos={"h": 6, "w": 12, "x": 12, "y": 8},
                        targets=[
                            {"expr": "nexus_kyle_lambda", "legendFormat": "{{instrument}}"},
                        ],
                    ),
                    self._timeseries_panel(
                        title="Order Flow Imbalance", gridPos={"h": 6, "w": 12, "x": 0, "y": 14},
                        targets=[
                            {"expr": "nexus_order_flow_imbalance", "legendFormat": "{{instrument}}"},
                        ],
                    ),
                    self._timeseries_panel(
                        title="Market Quality Score", gridPos={"h": 6, "w": 12, "x": 12, "y": 14},
                        targets=[
                            {"expr": "nexus_market_quality_score", "legendFormat": "{{instrument}}"},
                        ],
                    ),
                ],
            },
        }

    # ── Panel Builders ───────────────────────────────────────────────────

    def _stat_panel(
        self, title: str, gridPos: dict, expr: str,
        unit: str = "", decimals: int = 0,
        thresholds: list[dict] | None = None,
    ) -> dict:
        """Build a stat panel."""
        panel = {
            "type": "stat",
            "title": title,
            "gridPos": gridPos,
            "datasource": self.datasource,
            "targets": [{"expr": expr, "refId": "A"}],
            "fieldConfig": {
                "defaults": {"unit": unit, "decimals": decimals},
            },
        }
        if thresholds:
            panel["fieldConfig"]["defaults"]["thresholds"] = {
                "mode": "absolute", "steps": thresholds,
            }
        return panel

    def _gauge_panel(
        self, title: str, gridPos: dict, expr: str,
        min_val: float = 0, max_val: float = 100,
        thresholds: list[dict] | None = None,
    ) -> dict:
        """Build a gauge panel."""
        return {
            "type": "gauge",
            "title": title,
            "gridPos": gridPos,
            "datasource": self.datasource,
            "targets": [{"expr": expr, "refId": "A"}],
            "fieldConfig": {
                "defaults": {
                    "min": min_val, "max": max_val,
                    "thresholds": {"mode": "absolute", "steps": thresholds or []},
                },
            },
        }

    def _timeseries_panel(
        self, title: str, gridPos: dict,
        targets: list[dict],
    ) -> dict:
        """Build a time series panel."""
        return {
            "type": "timeseries",
            "title": title,
            "gridPos": gridPos,
            "datasource": self.datasource,
            "targets": [
                {"expr": t["expr"], "legendFormat": t.get("legendFormat", ""), "refId": chr(65 + i)}
                for i, t in enumerate(targets)
            ],
            "options": {"tooltip": {"mode": "multi"}},
        }

    def _table_panel(
        self, title: str, gridPos: dict, expr: str,
        columns: list[str],
    ) -> dict:
        """Build a table panel."""
        return {
            "type": "table",
            "title": title,
            "gridPos": gridPos,
            "datasource": self.datasource,
            "targets": [{"expr": expr, "refId": "A", "format": "table"}],
            "transformations": [{"id": "organize", "options": {"indexByName": {c: i for i, c in enumerate(columns)}}}],
        }

    def _barchart_panel(
        self, title: str, gridPos: dict, expr: str,
    ) -> dict:
        """Build a bar chart panel."""
        return {
            "type": "barchart",
            "title": title,
            "gridPos": gridPos,
            "datasource": self.datasource,
            "targets": [{"expr": expr, "refId": "A", "format": "table"}],
        }


class PrometheusMetricsExporter:
    """
    Exports NEXUS metrics in Prometheus format.

    Provides an HTTP endpoint that Prometheus can scrape,
    or generates metric lines for push gateway.
    """

    def __init__(self) -> None:
        self._metrics: dict[str, tuple[str, float, dict[str, str]]] = {}
        self._histograms: dict[str, list[float]] = {}

    def set_gauge(self, name: str, value: float, labels: dict[str, str] | None = None) -> None:
        """Set a gauge metric value."""
        key = self._metric_key(name, labels)
        self._metrics[key] = (name, value, labels or {})

    def inc_counter(self, name: str, value: float = 1.0, labels: dict[str, str] | None = None) -> None:
        """Increment a counter metric."""
        key = self._metric_key(name, labels)
        if key in self._metrics:
            _, current, _ = self._metrics[key]
            self._metrics[key] = (name, current + value, labels or {})
        else:
            self._metrics[key] = (name, value, labels or {})

    def observe_histogram(self, name: str, value: float, labels: dict[str, str] | None = None) -> None:
        """Record a histogram observation."""
        key = self._metric_key(name, labels)
        if key not in self._histograms:
            self._histograms[key] = []
        self._histograms[key].append(value)
        # Keep last 1000 observations
        if len(self._histograms[key]) > 1000:
            self._histograms[key] = self._histograms[key][-1000:]

    def generate_metrics_text(self) -> str:
        """Generate Prometheus exposition format text."""
        lines = []

        for key, (name, value, labels) in sorted(self._metrics.items()):
            label_str = self._format_labels(labels)
            lines.append(f"{name}{label_str} {value}")

        # Histograms
        for key, observations in self._histograms.items():
            name = key.split("{")[0] if "{" in key else key
            import numpy as np
            arr = np.array(observations)
            buckets = [0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 5.0, 10.0]
            for bucket in buckets:
                count = int(np.sum(arr <= bucket))
                lines.append(f'{name}_bucket{{le="{bucket}"}} {count}')
            lines.append(f'{name}_bucket{{le="+Inf"}} {len(observations)}')
            lines.append(f"{name}_sum {float(np.sum(arr))}")
            lines.append(f"{name}_count {len(observations)}")

        return "\n".join(lines) + "\n"

    def _metric_key(self, name: str, labels: dict[str, str] | None) -> str:
        if not labels:
            return name
        label_parts = ",".join(f'{k}="{v}"' for k, v in sorted(labels.items()))
        return f"{name}{{{label_parts}}}"

    def _format_labels(self, labels: dict[str, str]) -> str:
        if not labels:
            return ""
        parts = ",".join(f'{k}="{v}"' for k, v in sorted(labels.items()))
        return f"{{{parts}}}"

    def update_from_runtime(self, snapshot: dict[str, Any]) -> None:
        """Update all metrics from a runtime state snapshot."""
        self.set_gauge("nexus_portfolio_equity_usd", snapshot.get("equity_usd", 0))
        self.set_gauge("nexus_daily_pnl_usd", snapshot.get("pnl_usd_day", 0))
        self.set_gauge("nexus_open_pairs_count", snapshot.get("open_pairs", 0))
        self.set_gauge("nexus_win_rate", snapshot.get("win_rate", 0))
        self.set_gauge("nexus_net_delta_usd", snapshot.get("net_delta_usd", 0))
        self.set_gauge("nexus_circuit_breaker_active", 1 if snapshot.get("circuit_breaker_active") else 0)
        self.set_gauge("nexus_margin_utilization_pct", snapshot.get("margin_utilization_pct", 0))
        self.set_gauge("nexus_drawdown_pct", snapshot.get("drawdown_pct", 0))
        self.set_gauge("nexus_equity_peak_usd", snapshot.get("equity_peak_usd", 0))
        self.set_gauge("nexus_agent_runs_total", snapshot.get("agent_run_count", 0))
        self.set_gauge("nexus_llm_cost_usd_today", snapshot.get("llm_cost_today_usd", 0))

        # Per-strategy metrics
        for strategy, pnl in snapshot.get("strategy_pnl", {}).items():
            self.set_gauge("nexus_strategy_pnl_usd", pnl, {"strategy": strategy})

    def stats(self) -> dict[str, Any]:
        return {
            "gauge_count": len(self._metrics),
            "histogram_count": len(self._histograms),
        }
