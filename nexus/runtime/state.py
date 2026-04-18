"""Runtime state — process-wide state shared by all NEXUS components."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import Any

from nexus.models.portfolio import RiskMetrics, StrategyMode, LeverageProfile
from nexus.models.signals import RegimeState, SpreadSignal, AgentDecision


@dataclass
class SpreadStateEntry:
    """Per-pair spread tracking in runtime state."""
    pair_id: str
    pair: tuple[str, str]
    z_score: float = 0.0
    spread_value: float = 0.0
    spread_mean: float = 0.0
    spread_std: float = 0.0
    hedge_ratio: float = 1.0
    price_a: float = 0.0
    price_b: float = 0.0
    is_active_trade: bool = False
    strategy_mode: str = "stat_arb"
    ts_last_update: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "pair_id": self.pair_id,
            "pair": list(self.pair),
            "z_score": round(self.z_score, 4),
            "spread_value": round(self.spread_value, 6),
            "hedge_ratio": round(self.hedge_ratio, 6),
            "price_a": self.price_a,
            "price_b": self.price_b,
            "is_active_trade": self.is_active_trade,
            "strategy_mode": self.strategy_mode,
            "ts_last_update": self.ts_last_update,
        }


@dataclass
class NexusRuntimeState:
    """
    Process-wide state shared by Telegram Condor, workers, API, and agents.
    Thread-safe via Lock. Provides crash recovery via JSON persistence.
    """

    lock: Lock = field(default_factory=Lock, repr=False)

    # ── Trading Control ──────────────────────────────────────────────────────
    trading_paused: bool = False
    system_running: bool = False
    env: str = "dev"

    # ── Positions & Pairs ────────────────────────────────────────────────────
    positions: list[dict] = field(default_factory=list)
    open_pairs: int = 0
    active_pair_ids: list[str] = field(default_factory=list)
    spread_states: dict[str, SpreadStateEntry] = field(default_factory=dict)

    # ── P&L ──────────────────────────────────────────────────────────────────
    pnl_usd_day: float = 0.0
    pnl_usd_total: float = 0.0
    daily_pnl_pct: float = 0.0
    equity_usd: float = 1000.0
    equity_peak_usd: float = 1000.0
    drawdown_pct: float = 0.0

    # ── Circuit Breaker ──────────────────────────────────────────────────────
    circuit_breaker_active: bool = False
    circuit_breaker_reason: str = ""
    circuit_breaker_until: float = 0.0
    daily_loss_halt: bool = False

    # ── Regime ───────────────────────────────────────────────────────────────
    current_regime: str = "unknown"
    regime_confidence: float = 0.0

    # ── Agent State ──────────────────────────────────────────────────────────
    last_agent_decision: dict | None = None
    agent_run_count: int = 0
    last_agent_run_ts: float = 0.0
    last_research_brief: str = ""
    last_research_ts: float = 0.0

    # ── Costs ────────────────────────────────────────────────────────────────
    llm_calls_today: int = 0
    llm_cost_today_usd: float = 0.0
    total_commission_usd: float = 0.0

    # ── Trade Log ────────────────────────────────────────────────────────────
    recent_trades: list[dict] = field(default_factory=list)
    total_trades: int = 0
    total_wins: int = 0

    # ── Timestamps ───────────────────────────────────────────────────────────
    ts_started: float = 0.0
    ts_last_trade: float = 0.0
    ts_last_rebalance: float = 0.0

    # ── Persistence ──────────────────────────────────────────────────────────
    _state_file: str = field(default="", repr=False)

    def set_paused(self, v: bool) -> None:
        with self.lock:
            self.trading_paused = v

    def set_running(self, v: bool) -> None:
        with self.lock:
            self.system_running = v
            if v:
                self.ts_started = time.time()

    def update_pnl(self, daily_usd: float, total_usd: float, equity: float) -> None:
        with self.lock:
            self.pnl_usd_day = daily_usd
            self.pnl_usd_total = total_usd
            self.equity_usd = equity
            if equity > self.equity_peak_usd:
                self.equity_peak_usd = equity
            if self.equity_peak_usd > 0:
                self.drawdown_pct = (self.equity_peak_usd - equity) / self.equity_peak_usd
            if self.equity_usd > 0:
                self.daily_pnl_pct = daily_usd / self.equity_usd

    def update_spread(self, pair_id: str, pair: tuple[str, str] | None = None, **kwargs: Any) -> None:
        with self.lock:
            if pair_id not in self.spread_states:
                # Infer pair from pair_id if not provided
                if pair is None:
                    parts = pair_id.split("-")
                    pair = (parts[0], parts[1]) if len(parts) >= 2 else (pair_id, "")
                self.spread_states[pair_id] = SpreadStateEntry(pair_id=pair_id, pair=pair)
            entry = self.spread_states[pair_id]
            # Map 'spread' kwarg to 'spread_value'
            if "spread" in kwargs:
                kwargs["spread_value"] = kwargs.pop("spread")
            for k, v in kwargs.items():
                if hasattr(entry, k):
                    setattr(entry, k, v)
            entry.ts_last_update = time.time()

    def persist(self, path: str | Path | None = None) -> Path:
        """Alias for save() — used by trading worker."""
        return self.save(path)

    def add_position(self, pos_dict: dict) -> None:
        with self.lock:
            self.positions.append(pos_dict)
            self.open_pairs = len(self.positions)

    def remove_position(self, instrument_id: str) -> None:
        with self.lock:
            self.positions = [p for p in self.positions if p.get("instrument_id") != instrument_id]
            self.open_pairs = len(self.positions)

    def trigger_circuit_breaker(self, reason: str, cooldown_seconds: float = 3600.0) -> None:
        with self.lock:
            self.circuit_breaker_active = True
            self.circuit_breaker_reason = reason
            self.circuit_breaker_until = time.time() + cooldown_seconds
            if reason == "daily_loss":
                self.daily_loss_halt = True

    def check_circuit_breaker(self) -> bool:
        """Returns True if circuit breaker should be active."""
        with self.lock:
            if self.circuit_breaker_active:
                if time.time() >= self.circuit_breaker_until:
                    self.circuit_breaker_active = False
                    self.circuit_breaker_reason = ""
                    self.daily_loss_halt = False
                    return False
                return True
            return False

    def record_trade(self, trade_dict: dict) -> None:
        with self.lock:
            self.recent_trades.append(trade_dict)
            if len(self.recent_trades) > 200:
                self.recent_trades = self.recent_trades[-100:]
            self.total_trades += 1
            if trade_dict.get("pnl", 0) > 0:
                self.total_wins += 1
            self.ts_last_trade = time.time()

    def record_agent_run(self, decision_dict: dict | None = None) -> None:
        with self.lock:
            self.agent_run_count += 1
            self.last_agent_run_ts = time.time()
            if decision_dict:
                self.last_agent_decision = decision_dict

    def record_llm_call(self, cost_usd: float = 0.0) -> None:
        with self.lock:
            self.llm_calls_today += 1
            self.llm_cost_today_usd += cost_usd

    def reset_daily_counters(self) -> None:
        with self.lock:
            self.pnl_usd_day = 0.0
            self.daily_pnl_pct = 0.0
            self.llm_calls_today = 0
            self.llm_cost_today_usd = 0.0
            self.daily_loss_halt = False

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return {
                "trading_paused": self.trading_paused,
                "system_running": self.system_running,
                "env": self.env,
                "positions": list(self.positions),
                "open_pairs": self.open_pairs,
                "active_pair_ids": list(self.active_pair_ids),
                "spread_states": {k: v.to_dict() for k, v in self.spread_states.items()},
                "pnl_usd_day": round(self.pnl_usd_day, 2),
                "pnl_usd_total": round(self.pnl_usd_total, 2),
                "daily_pnl_pct": round(self.daily_pnl_pct, 4),
                "equity_usd": round(self.equity_usd, 2),
                "equity_peak_usd": round(self.equity_peak_usd, 2),
                "drawdown_pct": round(self.drawdown_pct, 4),
                "circuit_breaker_active": self.circuit_breaker_active,
                "circuit_breaker_reason": self.circuit_breaker_reason,
                "daily_loss_halt": self.daily_loss_halt,
                "current_regime": self.current_regime,
                "regime_confidence": round(self.regime_confidence, 3),
                "agent_run_count": self.agent_run_count,
                "last_agent_run_ts": self.last_agent_run_ts,
                "llm_calls_today": self.llm_calls_today,
                "llm_cost_today_usd": round(self.llm_cost_today_usd, 2),
                "total_trades": self.total_trades,
                "total_wins": self.total_wins,
                "win_rate": round(self.total_wins / max(1, self.total_trades), 3),
                "total_commission_usd": round(self.total_commission_usd, 2),
                "ts_started": self.ts_started,
                "ts_last_trade": self.ts_last_trade,
            }

    def to_risk_metrics(self) -> RiskMetrics:
        with self.lock:
            return RiskMetrics(
                total_capital_usd=self.equity_usd,
                daily_pnl_usd=self.pnl_usd_day,
                daily_pnl_pct=self.daily_pnl_pct,
                total_pnl_usd=self.pnl_usd_total,
                max_drawdown_pct=self.drawdown_pct,
                current_drawdown_pct=self.drawdown_pct,
                equity_peak_usd=self.equity_peak_usd,
                open_pairs=self.open_pairs,
                circuit_breaker_active=self.circuit_breaker_active,
                circuit_breaker_reason=self.circuit_breaker_reason,
                daily_loss_halt=self.daily_loss_halt,
                llm_cost_daily_usd=self.llm_cost_today_usd,
                total_commission_usd=self.total_commission_usd,
            )

    # ── Persistence ──────────────────────────────────────────────────────────

    def save(self, path: str | Path | None = None) -> Path:
        """Save state to disk for crash recovery."""
        p = Path(path) if path else Path(self._state_file or "nexus_state.json")
        p.parent.mkdir(parents=True, exist_ok=True)
        data = self.snapshot()
        data["_version"] = 1
        p.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> NexusRuntimeState:
        """Load state from disk."""
        p = Path(path)
        if not p.exists():
            return cls(_state_file=str(p))
        data = json.loads(p.read_text(encoding="utf-8"))
        state = cls(_state_file=str(p))
        for k, v in data.items():
            if k.startswith("_") or k == "spread_states":
                continue
            if hasattr(state, k):
                try:
                    setattr(state, k, v)
                except (TypeError, AttributeError):
                    pass
        return state


# Singleton runtime state
runtime_state = NexusRuntimeState()
