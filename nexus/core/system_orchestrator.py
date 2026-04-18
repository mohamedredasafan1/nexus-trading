"""System orchestrator — top-level coordinator for the NEXUS trading system.

Wires together all subsystems: data feeds, ML pipeline, agent swarm,
risk management, execution, and observability into a unified runtime.

Features:
- Lifecycle management (startup, warm-up, running, shutdown)
- Component health monitoring and circuit breaking
- Configuration validation and hot-reload
- System-wide metrics collection
- Graceful degradation on component failure
- Event-driven architecture with system event bus
- Performance budgeting (latency targets per subsystem)
- State snapshots and recovery
"""

from __future__ import annotations

import asyncio
import time
from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable

import numpy as np
import structlog

logger = structlog.get_logger(__name__)


class SystemState(str, Enum):
    INITIALIZING = "initializing"
    WARMING_UP = "warming_up"
    RUNNING = "running"
    PAUSED = "paused"
    DEGRADED = "degraded"
    SHUTTING_DOWN = "shutting_down"
    STOPPED = "stopped"


class ComponentStatus(str, Enum):
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    FAILED = "failed"
    DISABLED = "disabled"
    NOT_INITIALIZED = "not_initialized"


@dataclass(slots=True)
class ComponentHealth:
    """Health status of a system component."""
    component_id: str
    component_type: str      # "data", "ml", "agent", "risk", "execution", "observability"
    status: ComponentStatus = ComponentStatus.NOT_INITIALIZED
    last_heartbeat: float = 0.0
    error_count: int = 0
    last_error: str = ""
    latency_ms: float = 0.0
    uptime_s: float = 0.0
    metrics: dict[str, float] = field(default_factory=dict)

    @property
    def is_healthy(self) -> bool:
        return self.status == ComponentStatus.HEALTHY

    @property
    def time_since_heartbeat(self) -> float:
        return time.time() - self.last_heartbeat if self.last_heartbeat > 0 else float("inf")

    def to_dict(self) -> dict[str, Any]:
        return {
            "component": self.component_id,
            "type": self.component_type,
            "status": self.status.value,
            "errors": self.error_count,
            "latency_ms": round(self.latency_ms, 1),
            "heartbeat_age_s": round(self.time_since_heartbeat, 1),
        }


@dataclass
class LatencyBudget:
    """Per-component latency targets."""
    data_feed_ms: float = 50.0
    feature_engine_ms: float = 20.0
    ml_inference_ms: float = 100.0
    agent_swarm_ms: float = 5000.0
    risk_check_ms: float = 10.0
    order_routing_ms: float = 50.0
    total_cycle_ms: float = 6000.0


@dataclass
class SystemMetrics:
    """System-wide performance metrics."""
    cycles_completed: int = 0
    avg_cycle_ms: float = 0.0
    max_cycle_ms: float = 0.0
    signals_generated: int = 0
    orders_submitted: int = 0
    orders_filled: int = 0
    total_pnl: float = 0.0
    active_positions: int = 0
    data_points_processed: int = 0
    ml_predictions: int = 0
    agent_decisions: int = 0
    errors_total: int = 0
    uptime_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "cycles": self.cycles_completed,
            "avg_cycle_ms": round(self.avg_cycle_ms, 1),
            "max_cycle_ms": round(self.max_cycle_ms, 1),
            "signals": self.signals_generated,
            "orders": self.orders_submitted,
            "fills": self.orders_filled,
            "pnl": round(self.total_pnl, 4),
            "positions": self.active_positions,
            "data_points": self.data_points_processed,
            "ml_predictions": self.ml_predictions,
            "agent_decisions": self.agent_decisions,
            "errors": self.errors_total,
            "uptime_s": round(self.uptime_s, 1),
        }


class SystemEventBus:
    """Publish-subscribe event bus for system-wide events."""

    def __init__(self) -> None:
        self._subscribers: dict[str, list[Callable]] = defaultdict(list)
        self._event_count: int = 0
        self._event_history: list[dict[str, Any]] = []

    def subscribe(self, event_type: str, callback: Callable) -> None:
        self._subscribers[event_type].append(callback)

    def publish(self, event_type: str, data: dict[str, Any] | None = None) -> None:
        self._event_count += 1
        event = {
            "type": event_type,
            "data": data or {},
            "timestamp": time.time(),
            "sequence": self._event_count,
        }
        self._event_history.append(event)
        if len(self._event_history) > 1000:
            self._event_history = self._event_history[-500:]

        for callback in self._subscribers.get(event_type, []):
            try:
                callback(event)
            except Exception as e:
                logger.error("event_handler_error", event=event_type, error=str(e))

    async def publish_async(self, event_type: str, data: dict[str, Any] | None = None) -> None:
        self._event_count += 1
        event = {
            "type": event_type,
            "data": data or {},
            "timestamp": time.time(),
            "sequence": self._event_count,
        }
        self._event_history.append(event)

        for callback in self._subscribers.get(event_type, []):
            try:
                if asyncio.iscoroutinefunction(callback):
                    await callback(event)
                else:
                    callback(event)
            except Exception as e:
                logger.error("async_event_error", event=event_type, error=str(e))

    def recent_events(self, n: int = 20) -> list[dict[str, Any]]:
        return self._event_history[-n:]


class ComponentRegistry:
    """Registry of all system components with health tracking."""

    def __init__(self, heartbeat_timeout: float = 60.0) -> None:
        self.heartbeat_timeout = heartbeat_timeout
        self._components: dict[str, ComponentHealth] = {}
        self._dependencies: dict[str, list[str]] = {}
        self._start_times: dict[str, float] = {}

    def register(
        self,
        component_id: str,
        component_type: str,
        dependencies: list[str] | None = None,
    ) -> None:
        self._components[component_id] = ComponentHealth(
            component_id=component_id,
            component_type=component_type,
        )
        if dependencies:
            self._dependencies[component_id] = dependencies

    def update_health(
        self,
        component_id: str,
        status: ComponentStatus = ComponentStatus.HEALTHY,
        latency_ms: float = 0.0,
        error: str = "",
        metrics: dict[str, float] | None = None,
    ) -> None:
        comp = self._components.get(component_id)
        if not comp:
            return

        comp.status = status
        comp.last_heartbeat = time.time()
        comp.latency_ms = latency_ms

        if error:
            comp.error_count += 1
            comp.last_error = error

        if metrics:
            comp.metrics.update(metrics)

        if component_id in self._start_times:
            comp.uptime_s = time.time() - self._start_times[component_id]

    def mark_started(self, component_id: str) -> None:
        self._start_times[component_id] = time.time()
        self.update_health(component_id, ComponentStatus.HEALTHY)

    def mark_failed(self, component_id: str, error: str) -> None:
        self.update_health(component_id, ComponentStatus.FAILED, error=error)

    def check_health(self) -> dict[str, ComponentHealth]:
        """Check all components, marking stale heartbeats as degraded."""
        for comp in self._components.values():
            if comp.status == ComponentStatus.DISABLED:
                continue
            if comp.time_since_heartbeat > self.heartbeat_timeout:
                comp.status = ComponentStatus.DEGRADED

        return dict(self._components)

    def all_healthy(self) -> bool:
        return all(
            c.is_healthy or c.status == ComponentStatus.DISABLED
            for c in self._components.values()
        )

    def failed_components(self) -> list[str]:
        return [
            cid for cid, c in self._components.items()
            if c.status == ComponentStatus.FAILED
        ]

    def can_start(self, component_id: str) -> bool:
        """Check if all dependencies are healthy."""
        deps = self._dependencies.get(component_id, [])
        for dep in deps:
            comp = self._components.get(dep)
            if not comp or not comp.is_healthy:
                return False
        return True

    def status_summary(self) -> dict[str, Any]:
        return {
            "total_components": len(self._components),
            "healthy": sum(1 for c in self._components.values() if c.is_healthy),
            "degraded": sum(1 for c in self._components.values() if c.status == ComponentStatus.DEGRADED),
            "failed": sum(1 for c in self._components.values() if c.status == ComponentStatus.FAILED),
            "components": {
                cid: c.to_dict() for cid, c in self._components.items()
            },
        }


class PerformanceMonitor:
    """Monitors system performance and detects bottlenecks."""

    def __init__(self, budget: LatencyBudget | None = None) -> None:
        self.budget = budget or LatencyBudget()
        self._cycle_times: list[float] = []
        self._component_latencies: dict[str, list[float]] = defaultdict(list)
        self._violations: list[dict[str, Any]] = []
        self._max_history = 1000

    def record_cycle(self, total_ms: float, component_latencies: dict[str, float]) -> None:
        """Record a complete processing cycle."""
        self._cycle_times.append(total_ms)
        if len(self._cycle_times) > self._max_history:
            self._cycle_times = self._cycle_times[-500:]

        for comp, lat in component_latencies.items():
            self._component_latencies[comp].append(lat)
            if len(self._component_latencies[comp]) > self._max_history:
                self._component_latencies[comp] = self._component_latencies[comp][-500:]

        # Check budget violations
        if total_ms > self.budget.total_cycle_ms:
            self._violations.append({
                "type": "total_cycle",
                "actual_ms": round(total_ms, 1),
                "budget_ms": self.budget.total_cycle_ms,
                "timestamp": time.time(),
            })

        budget_map = {
            "data_feed": self.budget.data_feed_ms,
            "feature_engine": self.budget.feature_engine_ms,
            "ml_inference": self.budget.ml_inference_ms,
            "agent_swarm": self.budget.agent_swarm_ms,
            "risk_check": self.budget.risk_check_ms,
            "order_routing": self.budget.order_routing_ms,
        }

        for comp, lat in component_latencies.items():
            target = budget_map.get(comp, float("inf"))
            if lat > target:
                self._violations.append({
                    "type": f"component_{comp}",
                    "actual_ms": round(lat, 1),
                    "budget_ms": target,
                    "timestamp": time.time(),
                })

        if len(self._violations) > 500:
            self._violations = self._violations[-250:]

    def bottleneck_analysis(self) -> dict[str, Any]:
        """Identify performance bottlenecks."""
        if not self._component_latencies:
            return {}

        analysis: dict[str, dict[str, float]] = {}
        for comp, latencies in self._component_latencies.items():
            arr = np.array(latencies[-100:])
            analysis[comp] = {
                "avg_ms": round(float(np.mean(arr)), 1),
                "p50_ms": round(float(np.percentile(arr, 50)), 1),
                "p95_ms": round(float(np.percentile(arr, 95)), 1),
                "p99_ms": round(float(np.percentile(arr, 99)), 1),
                "max_ms": round(float(np.max(arr)), 1),
            }

        # Sort by avg latency to find bottleneck
        sorted_comps = sorted(analysis.items(), key=lambda x: x[1]["avg_ms"], reverse=True)
        bottleneck = sorted_comps[0][0] if sorted_comps else "unknown"

        return {
            "bottleneck": bottleneck,
            "components": analysis,
            "recent_violations": self._violations[-10:],
            "total_violations": len(self._violations),
        }

    def performance_summary(self) -> dict[str, Any]:
        if not self._cycle_times:
            return {}

        arr = np.array(self._cycle_times[-100:])
        return {
            "avg_cycle_ms": round(float(np.mean(arr)), 1),
            "p95_cycle_ms": round(float(np.percentile(arr, 95)), 1),
            "max_cycle_ms": round(float(np.max(arr)), 1),
            "cycles_recorded": len(self._cycle_times),
            "budget_ms": self.budget.total_cycle_ms,
            "within_budget_pct": round(
                sum(1 for t in self._cycle_times if t <= self.budget.total_cycle_ms) /
                max(len(self._cycle_times), 1) * 100,
                1,
            ),
        }


class StateSnapshot:
    """Captures and restores system state for crash recovery."""

    def __init__(self, snapshot_dir: str = "") -> None:
        self.snapshot_dir = snapshot_dir
        self._snapshots: list[dict[str, Any]] = []

    def capture(
        self,
        positions: dict[str, Any],
        portfolio: dict[str, Any],
        pending_orders: list[dict[str, Any]],
        system_metrics: dict[str, Any],
    ) -> dict[str, Any]:
        """Capture current system state."""
        snapshot = {
            "timestamp": time.time(),
            "positions": positions,
            "portfolio": portfolio,
            "pending_orders": pending_orders,
            "metrics": system_metrics,
        }
        self._snapshots.append(snapshot)
        if len(self._snapshots) > 100:
            self._snapshots = self._snapshots[-50:]
        return snapshot

    def latest(self) -> dict[str, Any] | None:
        return self._snapshots[-1] if self._snapshots else None


class SystemOrchestrator:
    """
    Top-level system orchestrator for NEXUS.

    Coordinates all subsystems, manages lifecycle, monitors health,
    and provides unified system status.

    Parameters:
        system_id: Unique system identifier
        latency_budget: Performance budget for each subsystem
        heartbeat_timeout: Seconds before a component is marked degraded
        enable_snapshots: Whether to capture state snapshots
    """

    def __init__(
        self,
        system_id: str = "nexus-main",
        latency_budget: LatencyBudget | None = None,
        heartbeat_timeout: float = 60.0,
        enable_snapshots: bool = True,
    ) -> None:
        self.system_id = system_id
        self.state = SystemState.INITIALIZING
        self.start_time = time.time()

        # Core systems
        self.event_bus = SystemEventBus()
        self.registry = ComponentRegistry(heartbeat_timeout)
        self.performance = PerformanceMonitor(latency_budget)
        self.metrics = SystemMetrics()
        self.snapshots = StateSnapshot() if enable_snapshots else None

        # Component references
        self._components: dict[str, Any] = {}
        self._shutdown_hooks: list[Callable] = []

        # Register default components
        self._register_default_components()

    def _register_default_components(self) -> None:
        """Register expected system components."""
        components = [
            ("data_feeds", "data", []),
            ("data_pipeline", "data", ["data_feeds"]),
            ("feature_engine", "ml", ["data_pipeline"]),
            ("signal_model", "ml", ["feature_engine"]),
            ("regime_classifier", "ml", ["feature_engine"]),
            ("signal_combiner", "ml", ["signal_model", "regime_classifier"]),
            ("agent_swarm", "agent", ["signal_combiner"]),
            ("ensemble_coordinator", "agent", ["agent_swarm"]),
            ("risk_engine", "risk", []),
            ("position_manager", "execution", ["risk_engine"]),
            ("order_manager", "execution", ["position_manager"]),
            ("trade_journal", "observability", []),
            ("performance_attribution", "observability", ["trade_journal"]),
            ("metrics_exporter", "observability", []),
        ]

        for comp_id, comp_type, deps in components:
            self.registry.register(comp_id, comp_type, deps)

    def register_component(
        self,
        component_id: str,
        component: Any,
        component_type: str = "custom",
        dependencies: list[str] | None = None,
    ) -> None:
        """Register a component with the orchestrator."""
        self._components[component_id] = component
        self.registry.register(component_id, component_type, dependencies)
        self.event_bus.publish("component_registered", {"component": component_id})

    def add_shutdown_hook(self, hook: Callable) -> None:
        self._shutdown_hooks.append(hook)

    async def start(self) -> dict[str, Any]:
        """Start the system through initialization sequence."""
        self.state = SystemState.INITIALIZING
        self.event_bus.publish("system_starting", {"system_id": self.system_id})

        logger.info("system_starting", system_id=self.system_id)

        # Initialize components in dependency order
        init_order = self._resolve_init_order()
        init_results: dict[str, str] = {}

        for comp_id in init_order:
            comp = self._components.get(comp_id)
            if not comp:
                init_results[comp_id] = "skipped_no_instance"
                continue

            if not self.registry.can_start(comp_id):
                init_results[comp_id] = "skipped_dependencies"
                continue

            try:
                if hasattr(comp, "initialize"):
                    if asyncio.iscoroutinefunction(comp.initialize):
                        await comp.initialize()
                    else:
                        comp.initialize()

                self.registry.mark_started(comp_id)
                init_results[comp_id] = "started"

            except Exception as e:
                self.registry.mark_failed(comp_id, str(e))
                init_results[comp_id] = f"failed: {e}"
                logger.error("component_init_failed", component=comp_id, error=str(e))

        # Determine system state
        failed = self.registry.failed_components()
        if not failed:
            self.state = SystemState.RUNNING
        elif len(failed) < len(init_order) / 2:
            self.state = SystemState.DEGRADED
        else:
            self.state = SystemState.STOPPED

        self.event_bus.publish("system_started", {
            "state": self.state.value,
            "init_results": init_results,
        })

        logger.info("system_started", state=self.state.value, failed=failed)

        return {
            "state": self.state.value,
            "init_results": init_results,
            "failed": failed,
        }

    async def shutdown(self) -> None:
        """Graceful shutdown sequence."""
        self.state = SystemState.SHUTTING_DOWN
        self.event_bus.publish("system_shutting_down")

        logger.info("system_shutting_down")

        # Take final snapshot
        if self.snapshots:
            self.snapshots.capture(
                positions={},
                portfolio={},
                pending_orders=[],
                system_metrics=self.metrics.to_dict(),
            )

        # Run shutdown hooks
        for hook in reversed(self._shutdown_hooks):
            try:
                if asyncio.iscoroutinefunction(hook):
                    await hook()
                else:
                    hook()
            except Exception as e:
                logger.error("shutdown_hook_error", error=str(e))

        # Shutdown components in reverse order
        init_order = self._resolve_init_order()
        for comp_id in reversed(init_order):
            comp = self._components.get(comp_id)
            if comp and hasattr(comp, "shutdown"):
                try:
                    if asyncio.iscoroutinefunction(comp.shutdown):
                        await comp.shutdown()
                    else:
                        comp.shutdown()
                except Exception as e:
                    logger.error("component_shutdown_error", component=comp_id, error=str(e))

        self.state = SystemState.STOPPED
        self.event_bus.publish("system_stopped")
        logger.info("system_stopped")

    def record_cycle(
        self,
        component_latencies: dict[str, float],
        signals: int = 0,
        orders: int = 0,
        fills: int = 0,
    ) -> None:
        """Record a complete processing cycle."""
        total_ms = sum(component_latencies.values())
        self.performance.record_cycle(total_ms, component_latencies)

        self.metrics.cycles_completed += 1
        self.metrics.signals_generated += signals
        self.metrics.orders_submitted += orders
        self.metrics.orders_filled += fills
        self.metrics.uptime_s = time.time() - self.start_time

        # Update rolling average
        alpha = 2 / (min(self.metrics.cycles_completed, 100) + 1)
        self.metrics.avg_cycle_ms = alpha * total_ms + (1 - alpha) * self.metrics.avg_cycle_ms
        self.metrics.max_cycle_ms = max(self.metrics.max_cycle_ms, total_ms)

        # Update component health
        for comp, lat in component_latencies.items():
            self.registry.update_health(comp, latency_ms=lat)

    def _resolve_init_order(self) -> list[str]:
        """Resolve component initialization order via topological sort."""
        # Simple topological sort
        visited: set[str] = set()
        order: list[str] = []

        def visit(node: str) -> None:
            if node in visited:
                return
            visited.add(node)
            for dep in self.registry._dependencies.get(node, []):
                visit(dep)
            order.append(node)

        for comp_id in self.registry._components:
            visit(comp_id)

        return order

    def system_status(self) -> dict[str, Any]:
        """Comprehensive system status."""
        self.metrics.uptime_s = time.time() - self.start_time

        return {
            "system_id": self.system_id,
            "state": self.state.value,
            "uptime_s": round(self.metrics.uptime_s, 1),
            "metrics": self.metrics.to_dict(),
            "components": self.registry.status_summary(),
            "performance": self.performance.performance_summary(),
            "bottlenecks": self.performance.bottleneck_analysis(),
            "recent_events": self.event_bus.recent_events(10),
        }

    def health_check(self) -> dict[str, Any]:
        """Quick health check for monitoring."""
        health = self.registry.check_health()
        all_ok = self.registry.all_healthy()

        return {
            "healthy": all_ok,
            "state": self.state.value,
            "failed": self.registry.failed_components(),
            "uptime_s": round(time.time() - self.start_time, 1),
        }
