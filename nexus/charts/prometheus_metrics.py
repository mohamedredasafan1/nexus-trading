"""Prometheus metrics — Grafana-compatible instrumentation for NEXUS."""

from __future__ import annotations

import time
from typing import Any

import structlog

logger = structlog.get_logger(__name__)

# Singleton metrics instance
_metrics: NexusMetrics | None = None


class NexusMetrics:
    """
    Prometheus-compatible metrics exporter for infrastructure monitoring.
    Complements Langfuse (LLM-level) with system-level metrics:
      - Trading P&L, equity, drawdown
      - Agent latency, LLM costs
      - WebSocket health, order fill rates
      - Circuit breaker activations

    Exposes /metrics endpoint for Grafana scraping.

    Usage:
        metrics = get_metrics()
        metrics.record_trade_pnl(pair_id="ETH-BTC", pnl_usd=12.5)
        metrics.record_agent_latency("regime_detector", 1.23)
        metrics.observe_ws_latency("hyperliquid", 0.015)
    """

    def __init__(self, port: int = 9090, enabled: bool = True) -> None:
        self._enabled = enabled
        self._port = port
        self._prom_available = False
        self._counters: dict[str, Any] = {}
        self._gauges: dict[str, Any] = {}
        self._histograms: dict[str, Any] = {}

        if not enabled:
            return

        try:
            from prometheus_client import (
                Counter, Gauge, Histogram, Info,
                start_http_server, REGISTRY,
            )
            self._prom_available = True

            # ── System Info ──
            self.system_info = Info("nexus_system", "NEXUS system information")
            self.system_info.info({
                "version": "1.0.0",
                "engine": "nexus",
            })

            # ── Trading Metrics ──
            self.trades_total = Counter(
                "nexus_trades_total", "Total completed trades",
                ["pair_id", "direction", "result"],
            )
            self.trade_pnl_usd = Gauge(
                "nexus_trade_pnl_usd", "Last trade P&L in USD",
                ["pair_id"],
            )
            self.equity_usd = Gauge(
                "nexus_equity_usd", "Current equity in USD",
            )
            self.drawdown_pct = Gauge(
                "nexus_drawdown_pct", "Current drawdown percentage",
            )
            self.open_pairs = Gauge(
                "nexus_open_pairs", "Number of active pairs",
            )
            self.daily_pnl_usd = Gauge(
                "nexus_daily_pnl_usd", "Daily P&L in USD",
            )

            # ── Spread Metrics ──
            self.z_score = Gauge(
                "nexus_z_score", "Current z-score",
                ["pair_id"],
            )
            self.spread_value = Gauge(
                "nexus_spread_value", "Current spread value",
                ["pair_id"],
            )
            self.hedge_ratio = Gauge(
                "nexus_hedge_ratio", "Current hedge ratio",
                ["pair_id"],
            )

            # ── Agent Metrics ──
            self.agent_latency = Histogram(
                "nexus_agent_latency_seconds", "Agent execution latency",
                ["agent_name"],
                buckets=[0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0],
            )
            self.agent_errors_total = Counter(
                "nexus_agent_errors_total", "Agent error count",
                ["agent_name"],
            )
            self.swarm_runs_total = Counter(
                "nexus_swarm_runs_total", "Total swarm pipeline runs",
            )
            self.debate_rounds = Histogram(
                "nexus_debate_rounds", "Debate rounds per decision",
                buckets=[1, 2, 3, 4, 5],
            )

            # ── LLM Cost Metrics ──
            self.llm_calls_total = Counter(
                "nexus_llm_calls_total", "Total LLM API calls",
                ["provider", "model"],
            )
            self.llm_tokens_total = Counter(
                "nexus_llm_tokens_total", "Total tokens used",
                ["provider", "direction"],  # direction: input/output
            )
            self.llm_cost_usd = Counter(
                "nexus_llm_cost_usd_total", "Total LLM cost in USD",
                ["provider"],
            )

            # ── WebSocket Metrics ──
            self.ws_latency = Histogram(
                "nexus_ws_latency_seconds", "WebSocket message latency",
                ["venue"],
                buckets=[0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0],
            )
            self.ws_reconnects = Counter(
                "nexus_ws_reconnects_total", "WebSocket reconnection count",
                ["venue"],
            )
            self.ws_messages_total = Counter(
                "nexus_ws_messages_total", "Total WebSocket messages received",
                ["venue", "channel"],
            )

            # ── Risk Metrics ──
            self.circuit_breaker_activations = Counter(
                "nexus_circuit_breaker_total", "Circuit breaker activations",
                ["reason"],
            )
            self.risk_vetoes = Counter(
                "nexus_risk_vetoes_total", "Risk manager veto count",
            )

            # ── Order Metrics ──
            self.orders_submitted = Counter(
                "nexus_orders_submitted_total", "Orders submitted to exchange",
                ["side", "order_type"],
            )
            self.orders_filled = Counter(
                "nexus_orders_filled_total", "Orders filled",
                ["side"],
            )
            self.fill_latency = Histogram(
                "nexus_fill_latency_seconds", "Order fill latency",
                buckets=[0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0],
            )
            self.slippage_bps = Histogram(
                "nexus_slippage_bps", "Fill slippage in basis points",
                buckets=[0.1, 0.5, 1.0, 2.0, 5.0, 10.0],
            )

            logger.info("prometheus_metrics_initialized", port=port)

        except ImportError:
            logger.info("prometheus_not_installed", hint="pip install prometheus-client")
            self._prom_available = False

    def start_server(self) -> None:
        """Start the Prometheus HTTP metrics server for Grafana scraping."""
        if not self._prom_available:
            return
        try:
            from prometheus_client import start_http_server
            start_http_server(self._port)
            logger.info("prometheus_server_started", port=self._port)
        except Exception as e:
            logger.error("prometheus_server_error", error=str(e))

    # ── Recording Methods ────────────────────────────────────────────────────

    def record_trade_pnl(
        self, pair_id: str, pnl_usd: float, direction: str = "long_spread"
    ) -> None:
        if not self._prom_available:
            return
        result = "win" if pnl_usd > 0 else "loss"
        self.trades_total.labels(pair_id=pair_id, direction=direction, result=result).inc()
        self.trade_pnl_usd.labels(pair_id=pair_id).set(pnl_usd)

    def update_equity(self, equity_usd: float, drawdown_pct: float, pairs: int) -> None:
        if not self._prom_available:
            return
        self.equity_usd.set(equity_usd)
        self.drawdown_pct.set(drawdown_pct)
        self.open_pairs.set(pairs)

    def update_daily_pnl(self, pnl_usd: float) -> None:
        if not self._prom_available:
            return
        self.daily_pnl_usd.set(pnl_usd)

    def update_spread(self, pair_id: str, z: float, spread: float, hr: float) -> None:
        if not self._prom_available:
            return
        self.z_score.labels(pair_id=pair_id).set(z)
        self.spread_value.labels(pair_id=pair_id).set(spread)
        self.hedge_ratio.labels(pair_id=pair_id).set(hr)

    def record_agent_latency(self, agent_name: str, latency_s: float) -> None:
        if not self._prom_available:
            return
        self.agent_latency.labels(agent_name=agent_name).observe(latency_s)

    def record_agent_error(self, agent_name: str) -> None:
        if not self._prom_available:
            return
        self.agent_errors_total.labels(agent_name=agent_name).inc()

    def record_swarm_run(self) -> None:
        if not self._prom_available:
            return
        self.swarm_runs_total.inc()

    def record_llm_call(
        self, provider: str, model: str, input_tokens: int, output_tokens: int, cost_usd: float
    ) -> None:
        if not self._prom_available:
            return
        self.llm_calls_total.labels(provider=provider, model=model).inc()
        self.llm_tokens_total.labels(provider=provider, direction="input").inc(input_tokens)
        self.llm_tokens_total.labels(provider=provider, direction="output").inc(output_tokens)
        self.llm_cost_usd.labels(provider=provider).inc(cost_usd)

    def observe_ws_latency(self, venue: str, latency_s: float) -> None:
        if not self._prom_available:
            return
        self.ws_latency.labels(venue=venue).observe(latency_s)

    def record_ws_reconnect(self, venue: str) -> None:
        if not self._prom_available:
            return
        self.ws_reconnects.labels(venue=venue).inc()

    def record_ws_message(self, venue: str, channel: str) -> None:
        if not self._prom_available:
            return
        self.ws_messages_total.labels(venue=venue, channel=channel).inc()

    def record_circuit_breaker(self, reason: str) -> None:
        if not self._prom_available:
            return
        self.circuit_breaker_activations.labels(reason=reason).inc()

    def record_risk_veto(self) -> None:
        if not self._prom_available:
            return
        self.risk_vetoes.inc()

    def record_order_submitted(self, side: str, order_type: str) -> None:
        if not self._prom_available:
            return
        self.orders_submitted.labels(side=side, order_type=order_type).inc()

    def record_order_filled(self, side: str, latency_s: float, slippage: float) -> None:
        if not self._prom_available:
            return
        self.orders_filled.labels(side=side).inc()
        self.fill_latency.observe(latency_s)
        self.slippage_bps.observe(slippage)


def get_metrics(port: int = 9090) -> NexusMetrics:
    """Get or create the singleton metrics instance."""
    global _metrics
    if _metrics is None:
        _metrics = NexusMetrics(port=port)
    return _metrics
