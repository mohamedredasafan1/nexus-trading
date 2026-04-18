"""Metrics engine — Prometheus-style metrics collection for NEXUS.

Provides a lightweight, in-process metrics system without external dependencies:
  - Counter: monotonically increasing values (e.g., total orders)
  - Gauge: values that go up and down (e.g., current PnL)
  - Histogram: distribution tracking with configurable buckets
  - Summary: streaming quantile estimation (P50, P95, P99)
  - Timer: context-manager based latency measurement
  - MetricsRegistry: global registry with time-series storage and aggregation
  - AlertRule: threshold-based alerting on metric values
"""

from __future__ import annotations

import math
import time
import threading
from collections import defaultdict, deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple


# ── Metric Types ──────────────────────────────────────────────────────────


class MetricType(str, Enum):
    COUNTER = "counter"
    GAUGE = "gauge"
    HISTOGRAM = "histogram"
    SUMMARY = "summary"


@dataclass
class MetricSample:
    """A single metric observation."""

    name: str
    value: float
    timestamp: float
    labels: Dict[str, str] = field(default_factory=dict)
    metric_type: MetricType = MetricType.GAUGE


@dataclass
class TimeSeriesPoint:
    """A point in a metric time series."""

    timestamp: float
    value: float


class Counter:
    """Monotonically increasing counter.

    Use for: total orders placed, total trades filled, total errors, etc.
    """

    def __init__(self, name: str, description: str = "", labels: Optional[Dict[str, str]] = None):
        self.name = name
        self.description = description
        self.labels = labels or {}
        self._value: float = 0.0
        self._created: float = time.time()
        self._lock = threading.Lock()
        self._history: deque[TimeSeriesPoint] = deque(maxlen=10000)

    def inc(self, amount: float = 1.0) -> None:
        """Increment the counter."""
        if amount < 0:
            raise ValueError("Counter can only be incremented by non-negative amounts")
        with self._lock:
            self._value += amount
            self._history.append(TimeSeriesPoint(time.time(), self._value))

    @property
    def value(self) -> float:
        return self._value

    def rate(self, window_seconds: float = 60.0) -> float:
        """Calculate per-second rate over the window."""
        now = time.time()
        cutoff = now - window_seconds
        with self._lock:
            recent = [p for p in self._history if p.timestamp >= cutoff]
        if len(recent) < 2:
            return 0.0
        dt = recent[-1].timestamp - recent[0].timestamp
        dv = recent[-1].value - recent[0].value
        return dv / dt if dt > 0 else 0.0

    def reset(self) -> None:
        with self._lock:
            self._value = 0.0
            self._history.clear()

    def snapshot(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "type": "counter",
            "value": self._value,
            "labels": self.labels,
            "created": self._created,
        }


class Gauge:
    """Value that can go up and down.

    Use for: current PnL, current position size, open orders count, etc.
    """

    def __init__(self, name: str, description: str = "", labels: Optional[Dict[str, str]] = None):
        self.name = name
        self.description = description
        self.labels = labels or {}
        self._value: float = 0.0
        self._lock = threading.Lock()
        self._history: deque[TimeSeriesPoint] = deque(maxlen=10000)
        self._min: float = float("inf")
        self._max: float = float("-inf")

    def set(self, value: float) -> None:
        with self._lock:
            self._value = value
            self._min = min(self._min, value)
            self._max = max(self._max, value)
            self._history.append(TimeSeriesPoint(time.time(), value))

    def inc(self, amount: float = 1.0) -> None:
        with self._lock:
            self._value += amount
            self._min = min(self._min, self._value)
            self._max = max(self._max, self._value)
            self._history.append(TimeSeriesPoint(time.time(), self._value))

    def dec(self, amount: float = 1.0) -> None:
        self.inc(-amount)

    @property
    def value(self) -> float:
        return self._value

    def average(self, window_seconds: float = 60.0) -> float:
        """Average value over the window."""
        now = time.time()
        cutoff = now - window_seconds
        with self._lock:
            recent = [p for p in self._history if p.timestamp >= cutoff]
        if not recent:
            return self._value
        return sum(p.value for p in recent) / len(recent)

    def snapshot(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "type": "gauge",
            "value": self._value,
            "min": self._min if math.isfinite(self._min) else None,
            "max": self._max if math.isfinite(self._max) else None,
            "labels": self.labels,
        }


class Histogram:
    """Distribution tracking with configurable buckets.

    Use for: order fill times, slippage distribution, spread width distribution, etc.
    """

    DEFAULT_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)

    def __init__(
        self,
        name: str,
        description: str = "",
        buckets: Optional[Sequence[float]] = None,
        labels: Optional[Dict[str, str]] = None,
    ):
        self.name = name
        self.description = description
        self.labels = labels or {}
        self._buckets = sorted(buckets or self.DEFAULT_BUCKETS)
        self._counts: List[int] = [0] * (len(self._buckets) + 1)  # +1 for +Inf
        self._sum: float = 0.0
        self._count: int = 0
        self._min: float = float("inf")
        self._max: float = float("-inf")
        self._sum_of_squares: float = 0.0
        self._lock = threading.Lock()
        self._recent: deque[float] = deque(maxlen=10000)

    def observe(self, value: float) -> None:
        """Record an observation."""
        with self._lock:
            self._count += 1
            self._sum += value
            self._sum_of_squares += value * value
            self._min = min(self._min, value)
            self._max = max(self._max, value)
            self._recent.append(value)

            for i, boundary in enumerate(self._buckets):
                if value <= boundary:
                    self._counts[i] += 1
                    break
            else:
                self._counts[-1] += 1

    @property
    def count(self) -> int:
        return self._count

    @property
    def mean(self) -> float:
        return self._sum / self._count if self._count > 0 else 0.0

    @property
    def stddev(self) -> float:
        if self._count < 2:
            return 0.0
        variance = (self._sum_of_squares / self._count) - (self.mean ** 2)
        return math.sqrt(max(0.0, variance))

    def percentile(self, p: float) -> float:
        """Estimate percentile from recent observations."""
        with self._lock:
            if not self._recent:
                return 0.0
            sorted_vals = sorted(self._recent)
        idx = int(p / 100 * len(sorted_vals))
        idx = min(idx, len(sorted_vals) - 1)
        return sorted_vals[idx]

    def bucket_counts(self) -> List[Tuple[str, int]]:
        """Return bucket boundaries and cumulative counts."""
        result = []
        cumulative = 0
        for i, boundary in enumerate(self._buckets):
            cumulative += self._counts[i]
            result.append((f"le_{boundary}", cumulative))
        cumulative += self._counts[-1]
        result.append(("+Inf", cumulative))
        return result

    def snapshot(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "type": "histogram",
            "count": self._count,
            "sum": self._sum,
            "mean": self.mean,
            "stddev": self.stddev,
            "min": self._min if math.isfinite(self._min) else None,
            "max": self._max if math.isfinite(self._max) else None,
            "p50": self.percentile(50),
            "p95": self.percentile(95),
            "p99": self.percentile(99),
            "buckets": self.bucket_counts(),
            "labels": self.labels,
        }


class Summary:
    """Streaming quantile estimation using P-squared algorithm approximation.

    Tracks running quantiles without storing all observations.
    Use for: latency tracking, return distribution monitoring.
    """

    def __init__(
        self,
        name: str,
        description: str = "",
        quantiles: Optional[List[float]] = None,
        max_age_seconds: float = 600,
        labels: Optional[Dict[str, str]] = None,
    ):
        self.name = name
        self.description = description
        self.labels = labels or {}
        self._quantiles = quantiles or [0.5, 0.9, 0.95, 0.99]
        self._max_age = max_age_seconds
        self._samples: deque[Tuple[float, float]] = deque(maxlen=50000)
        self._count: int = 0
        self._sum: float = 0.0
        self._lock = threading.Lock()

    def observe(self, value: float) -> None:
        now = time.time()
        with self._lock:
            self._samples.append((now, value))
            self._count += 1
            self._sum += value

    def _active_samples(self) -> List[float]:
        cutoff = time.time() - self._max_age
        with self._lock:
            return [v for t, v in self._samples if t >= cutoff]

    def quantile(self, q: float) -> float:
        """Get quantile value from active window."""
        values = self._active_samples()
        if not values:
            return 0.0
        values.sort()
        idx = int(q * len(values))
        idx = min(idx, len(values) - 1)
        return values[idx]

    def snapshot(self) -> Dict[str, Any]:
        result: Dict[str, Any] = {
            "name": self.name,
            "type": "summary",
            "count": self._count,
            "sum": self._sum,
            "labels": self.labels,
            "quantiles": {},
        }
        for q in self._quantiles:
            result["quantiles"][f"p{int(q * 100)}"] = self.quantile(q)
        return result


# ── Timer ─────────────────────────────────────────────────────────────────


class Timer:
    """Context manager for timing operations, backed by a Histogram."""

    def __init__(self, histogram: Histogram):
        self._histogram = histogram
        self._start: float = 0.0

    def __enter__(self):
        self._start = time.time()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        elapsed = time.time() - self._start
        self._histogram.observe(elapsed)
        return False

    def time(self, func: Callable) -> Callable:
        """Decorator to time function calls."""
        def wrapper(*args, **kwargs):
            with self:
                return func(*args, **kwargs)
        wrapper.__name__ = func.__name__
        return wrapper


# ── Alert Rules ───────────────────────────────────────────────────────────


class AlertSeverity(str, Enum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


@dataclass
class AlertRule:
    """Threshold-based alert on a metric."""

    name: str
    metric_name: str
    condition: str  # "gt", "lt", "gte", "lte", "eq"
    threshold: float
    severity: AlertSeverity = AlertSeverity.WARNING
    cooldown_seconds: float = 300
    message_template: str = "{name}: {metric_name} {condition} {threshold} (current: {value})"
    labels_filter: Optional[Dict[str, str]] = None

    _last_fired: float = 0.0

    def evaluate(self, value: float) -> Optional[str]:
        """Check if alert should fire. Returns message or None."""
        now = time.time()
        if now - self._last_fired < self.cooldown_seconds:
            return None

        triggered = False
        if self.condition == "gt":
            triggered = value > self.threshold
        elif self.condition == "lt":
            triggered = value < self.threshold
        elif self.condition == "gte":
            triggered = value >= self.threshold
        elif self.condition == "lte":
            triggered = value <= self.threshold
        elif self.condition == "eq":
            triggered = abs(value - self.threshold) < 1e-9

        if triggered:
            self._last_fired = now
            return self.message_template.format(
                name=self.name,
                metric_name=self.metric_name,
                condition=self.condition,
                threshold=self.threshold,
                value=value,
            )
        return None


@dataclass
class Alert:
    """A fired alert."""

    rule_name: str
    message: str
    severity: AlertSeverity
    timestamp: float
    value: float
    metric_name: str


# ── Metrics Registry ─────────────────────────────────────────────────────


class MetricsRegistry:
    """Central registry for all metrics in NEXUS.

    Thread-safe singleton-style registry that stores, queries,
    and aggregates metrics across the system.
    """

    def __init__(self, retention_seconds: float = 3600):
        self._counters: Dict[str, Counter] = {}
        self._gauges: Dict[str, Gauge] = {}
        self._histograms: Dict[str, Histogram] = {}
        self._summaries: Dict[str, Summary] = {}
        self._alert_rules: List[AlertRule] = []
        self._fired_alerts: deque[Alert] = deque(maxlen=1000)
        self._retention = retention_seconds
        self._lock = threading.Lock()
        self._event_log: deque[MetricSample] = deque(maxlen=100000)

    # ── Counter operations ──

    def counter(self, name: str, description: str = "", labels: Optional[Dict[str, str]] = None) -> Counter:
        """Get or create a counter."""
        key = self._make_key(name, labels)
        with self._lock:
            if key not in self._counters:
                self._counters[key] = Counter(name, description, labels)
            return self._counters[key]

    def inc(self, name: str, amount: float = 1.0, labels: Optional[Dict[str, str]] = None) -> None:
        """Increment a counter (creates if not exists)."""
        self.counter(name, labels=labels).inc(amount)
        self._log_sample(name, amount, labels, MetricType.COUNTER)

    # ── Gauge operations ──

    def gauge(self, name: str, description: str = "", labels: Optional[Dict[str, str]] = None) -> Gauge:
        key = self._make_key(name, labels)
        with self._lock:
            if key not in self._gauges:
                self._gauges[key] = Gauge(name, description, labels)
            return self._gauges[key]

    def set_gauge(self, name: str, value: float, labels: Optional[Dict[str, str]] = None) -> None:
        self.gauge(name, labels=labels).set(value)
        self._log_sample(name, value, labels, MetricType.GAUGE)

    # ── Histogram operations ──

    def histogram(
        self, name: str, description: str = "",
        buckets: Optional[Sequence[float]] = None,
        labels: Optional[Dict[str, str]] = None,
    ) -> Histogram:
        key = self._make_key(name, labels)
        with self._lock:
            if key not in self._histograms:
                self._histograms[key] = Histogram(name, description, buckets, labels)
            return self._histograms[key]

    def observe(self, name: str, value: float, labels: Optional[Dict[str, str]] = None) -> None:
        self.histogram(name, labels=labels).observe(value)
        self._log_sample(name, value, labels, MetricType.HISTOGRAM)

    # ── Summary operations ──

    def summary(
        self, name: str, description: str = "",
        quantiles: Optional[List[float]] = None,
        labels: Optional[Dict[str, str]] = None,
    ) -> Summary:
        key = self._make_key(name, labels)
        with self._lock:
            if key not in self._summaries:
                self._summaries[key] = Summary(name, description, quantiles, labels=labels)
            return self._summaries[key]

    # ── Timer ──

    def timer(self, name: str, labels: Optional[Dict[str, str]] = None) -> Timer:
        """Get a Timer context manager backed by a histogram."""
        return Timer(self.histogram(name, labels=labels))

    # ── Alert management ──

    def add_alert_rule(self, rule: AlertRule) -> None:
        self._alert_rules.append(rule)

    def check_alerts(self) -> List[Alert]:
        """Evaluate all alert rules against current metric values."""
        fired: List[Alert] = []
        for rule in self._alert_rules:
            value = self._get_metric_value(rule.metric_name, rule.labels_filter)
            if value is None:
                continue
            msg = rule.evaluate(value)
            if msg:
                alert = Alert(
                    rule_name=rule.name,
                    message=msg,
                    severity=rule.severity,
                    timestamp=time.time(),
                    value=value,
                    metric_name=rule.metric_name,
                )
                fired.append(alert)
                self._fired_alerts.append(alert)
        return fired

    def recent_alerts(self, limit: int = 50) -> List[Alert]:
        return list(self._fired_alerts)[-limit:]

    # ── Query ──

    def _get_metric_value(self, name: str, labels: Optional[Dict[str, str]] = None) -> Optional[float]:
        key = self._make_key(name, labels)
        if key in self._counters:
            return self._counters[key].value
        if key in self._gauges:
            return self._gauges[key].value
        if key in self._histograms:
            return self._histograms[key].mean
        return None

    def snapshot_all(self) -> Dict[str, Any]:
        """Full snapshot of all metrics."""
        result: Dict[str, Any] = {
            "counters": {k: c.snapshot() for k, c in self._counters.items()},
            "gauges": {k: g.snapshot() for k, g in self._gauges.items()},
            "histograms": {k: h.snapshot() for k, h in self._histograms.items()},
            "summaries": {k: s.snapshot() for k, s in self._summaries.items()},
            "alert_rules": len(self._alert_rules),
            "fired_alerts": len(self._fired_alerts),
        }
        return result

    def prometheus_export(self) -> str:
        """Export metrics in Prometheus text exposition format."""
        lines: list[str] = []

        for key, counter in self._counters.items():
            labels_str = self._format_labels(counter.labels)
            lines.append(f"# HELP {counter.name} {counter.description}")
            lines.append(f"# TYPE {counter.name} counter")
            lines.append(f"{counter.name}{labels_str} {counter.value}")

        for key, gauge in self._gauges.items():
            labels_str = self._format_labels(gauge.labels)
            lines.append(f"# HELP {gauge.name} {gauge.description}")
            lines.append(f"# TYPE {gauge.name} gauge")
            lines.append(f"{gauge.name}{labels_str} {gauge.value}")

        for key, hist in self._histograms.items():
            labels_str = self._format_labels(hist.labels)
            lines.append(f"# HELP {hist.name} {hist.description}")
            lines.append(f"# TYPE {hist.name} histogram")
            for bucket_label, cumulative_count in hist.bucket_counts():
                le = bucket_label.replace("le_", "")
                lines.append(f'{hist.name}_bucket{{le="{le}"{labels_str.replace("{", ",").replace("}", "")}}} {cumulative_count}')
            lines.append(f"{hist.name}_sum{labels_str} {hist._sum}")
            lines.append(f"{hist.name}_count{labels_str} {hist._count}")

        return "\n".join(lines) + "\n"

    def _format_labels(self, labels: Dict[str, str]) -> str:
        if not labels:
            return ""
        pairs = [f'{k}="{v}"' for k, v in sorted(labels.items())]
        return "{" + ",".join(pairs) + "}"

    def _make_key(self, name: str, labels: Optional[Dict[str, str]] = None) -> str:
        if not labels:
            return name
        label_str = ",".join(f"{k}={v}" for k, v in sorted(labels.items()))
        return f"{name}{{{label_str}}}"

    def _log_sample(self, name: str, value: float, labels: Optional[Dict[str, str]], mt: MetricType) -> None:
        self._event_log.append(MetricSample(
            name=name, value=value, timestamp=time.time(),
            labels=labels or {}, metric_type=mt,
        ))

    # ── Aggregation ──

    def aggregate(self, name: str, window_seconds: float = 60.0) -> Dict[str, float]:
        """Aggregate recent samples for a metric."""
        cutoff = time.time() - window_seconds
        samples = [s for s in self._event_log if s.name == name and s.timestamp >= cutoff]

        if not samples:
            return {"count": 0}

        values = [s.value for s in samples]
        return {
            "count": len(values),
            "sum": sum(values),
            "mean": sum(values) / len(values),
            "min": min(values),
            "max": max(values),
            "stddev": (sum((v - sum(values) / len(values))**2 for v in values) / len(values))**0.5 if len(values) > 1 else 0.0,
        }


# ── Trading-Specific Metrics ─────────────────────────────────────────────


class TradingMetrics:
    """Pre-configured metrics for a delta-neutral trading system."""

    def __init__(self, registry: Optional[MetricsRegistry] = None):
        self.registry = registry or MetricsRegistry()
        self._setup_metrics()
        self._setup_alerts()

    def _setup_metrics(self) -> None:
        # Counters
        self.orders_total = self.registry.counter("nexus_orders_total", "Total orders submitted")
        self.fills_total = self.registry.counter("nexus_fills_total", "Total order fills")
        self.rejects_total = self.registry.counter("nexus_rejects_total", "Total order rejections")
        self.signals_total = self.registry.counter("nexus_signals_total", "Total signals generated")
        self.errors_total = self.registry.counter("nexus_errors_total", "Total system errors")
        self.websocket_messages = self.registry.counter("nexus_ws_messages_total", "WebSocket messages received")

        # Gauges
        self.unrealized_pnl = self.registry.gauge("nexus_unrealized_pnl", "Current unrealized PnL")
        self.realized_pnl = self.registry.gauge("nexus_realized_pnl", "Cumulative realized PnL")
        self.net_exposure = self.registry.gauge("nexus_net_exposure", "Current net market exposure")
        self.gross_exposure = self.registry.gauge("nexus_gross_exposure", "Current gross market exposure")
        self.open_positions = self.registry.gauge("nexus_open_positions", "Number of open positions")
        self.drawdown_pct = self.registry.gauge("nexus_drawdown_pct", "Current drawdown percentage")
        self.margin_usage = self.registry.gauge("nexus_margin_usage", "Margin utilization percentage")
        self.spread_z_score = self.registry.gauge("nexus_spread_zscore", "Current spread z-score")
        self.funding_rate = self.registry.gauge("nexus_funding_rate", "Current funding rate")

        # Histograms
        latency_buckets = (0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5)
        self.order_latency = self.registry.histogram("nexus_order_latency_seconds", "Order placement latency", latency_buckets)
        self.signal_latency = self.registry.histogram("nexus_signal_latency_seconds", "Signal computation latency", latency_buckets)
        self.fill_slippage = self.registry.histogram("nexus_fill_slippage_bps", "Fill slippage in basis points",
                                                      (0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0))
        self.trade_pnl = self.registry.histogram("nexus_trade_pnl", "Per-trade PnL",
                                                  (-100, -50, -25, -10, -5, 0, 5, 10, 25, 50, 100))

        # Summaries
        self.cycle_time = self.registry.summary("nexus_cycle_time_seconds", "Full trading cycle time")

    def _setup_alerts(self) -> None:
        self.registry.add_alert_rule(AlertRule(
            name="high_drawdown",
            metric_name="nexus_drawdown_pct",
            condition="gt",
            threshold=5.0,
            severity=AlertSeverity.WARNING,
            message_template="Drawdown at {value:.2f}% exceeds {threshold}% threshold",
        ))
        self.registry.add_alert_rule(AlertRule(
            name="critical_drawdown",
            metric_name="nexus_drawdown_pct",
            condition="gt",
            threshold=10.0,
            severity=AlertSeverity.CRITICAL,
            message_template="CRITICAL: Drawdown at {value:.2f}% exceeds {threshold}%",
        ))
        self.registry.add_alert_rule(AlertRule(
            name="high_net_exposure",
            metric_name="nexus_net_exposure",
            condition="gt",
            threshold=0.1,
            severity=AlertSeverity.WARNING,
            message_template="Net exposure {value:.4f} exceeds delta-neutral threshold {threshold}",
        ))
        self.registry.add_alert_rule(AlertRule(
            name="high_margin",
            metric_name="nexus_margin_usage",
            condition="gt",
            threshold=80.0,
            severity=AlertSeverity.CRITICAL,
            message_template="Margin usage at {value:.1f}% — liquidation risk",
        ))
        self.registry.add_alert_rule(AlertRule(
            name="high_order_latency",
            metric_name="nexus_order_latency_seconds",
            condition="gt",
            threshold=1.0,
            severity=AlertSeverity.WARNING,
            message_template="Order latency {value:.3f}s exceeds {threshold}s",
        ))

    def record_order(self, side: str, instrument: str, latency_s: float) -> None:
        """Record an order submission."""
        self.orders_total.inc()
        self.order_latency.observe(latency_s)
        self.registry.inc("nexus_orders_by_side", labels={"side": side})
        self.registry.inc("nexus_orders_by_instrument", labels={"instrument": instrument})

    def record_fill(self, slippage_bps: float, pnl: float) -> None:
        """Record an order fill."""
        self.fills_total.inc()
        self.fill_slippage.observe(slippage_bps)
        self.trade_pnl.observe(pnl)

    def record_rejection(self, reason: str) -> None:
        self.rejects_total.inc()
        self.registry.inc("nexus_rejects_by_reason", labels={"reason": reason})

    def update_portfolio(
        self,
        unrealized: float,
        realized: float,
        net_exp: float,
        gross_exp: float,
        positions: int,
        drawdown: float,
        margin: float,
    ) -> None:
        """Update portfolio-level gauges."""
        self.unrealized_pnl.set(unrealized)
        self.realized_pnl.set(realized)
        self.net_exposure.set(net_exp)
        self.gross_exposure.set(gross_exp)
        self.open_positions.set(positions)
        self.drawdown_pct.set(drawdown)
        self.margin_usage.set(margin)

    def check_alerts(self) -> List[Alert]:
        return self.registry.check_alerts()

    def dashboard(self) -> Dict[str, Any]:
        """Generate a dashboard-ready snapshot."""
        return {
            "orders": {
                "total": self.orders_total.value,
                "fills": self.fills_total.value,
                "rejects": self.rejects_total.value,
                "fill_rate": self.fills_total.value / max(1, self.orders_total.value) * 100,
            },
            "pnl": {
                "unrealized": self.unrealized_pnl.value,
                "realized": self.realized_pnl.value,
                "total": self.unrealized_pnl.value + self.realized_pnl.value,
            },
            "exposure": {
                "net": self.net_exposure.value,
                "gross": self.gross_exposure.value,
                "positions": self.open_positions.value,
            },
            "risk": {
                "drawdown_pct": self.drawdown_pct.value,
                "margin_usage": self.margin_usage.value,
            },
            "latency": {
                "order_p50": self.order_latency.percentile(50),
                "order_p95": self.order_latency.percentile(95),
                "order_p99": self.order_latency.percentile(99),
                "signal_p50": self.signal_latency.percentile(50),
                "signal_p95": self.signal_latency.percentile(95),
            },
            "slippage": {
                "mean_bps": self.fill_slippage.mean,
                "p95_bps": self.fill_slippage.percentile(95),
            },
            "signals_total": self.signals_total.value,
            "errors_total": self.errors_total.value,
            "recent_alerts": [
                {"rule": a.rule_name, "message": a.message, "severity": a.severity.value}
                for a in self.registry.recent_alerts(10)
            ],
        }
