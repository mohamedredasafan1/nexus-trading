"""Trade journal — comprehensive trade logging, tagging, and retrospective analysis.

Records every trade with full context (signals, regime, agent decisions,
market conditions) for post-trade analysis and strategy improvement.

Features:
- Full trade lifecycle capture (signal → entry → management → exit)
- Contextual tagging (regime, strategy, agent, signal source)
- Entry/exit quality scoring
- Trade clustering and pattern detection
- Retrospective analysis with "what if" scenarios
- Export to CSV/JSON for external analysis
- Statistical trade review (streaks, time-of-day, day-of-week)
"""

from __future__ import annotations

import csv
import json
import math
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import structlog

logger = structlog.get_logger(__name__)


@dataclass
class TradeContext:
    """Full context captured at trade time."""
    regime: str = "unknown"
    regime_confidence: float = 0.0
    z_score: float = 0.0
    spread_mean: float = 0.0
    spread_std: float = 0.0
    half_life: float = 0.0
    correlation: float = 0.0
    volatility: float = 0.0
    funding_rate_a: float = 0.0
    funding_rate_b: float = 0.0
    bid_ask_spread_bps: float = 0.0
    book_imbalance: float = 0.0
    agent_signals: dict[str, Any] = field(default_factory=dict)
    agent_consensus: str = ""
    momentum_score: float = 0.0
    vpin: float = 0.0
    kelly_fraction: float = 0.0
    position_size_usd: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {k: round(v, 6) if isinstance(v, float) else v
                for k, v in self.__dict__.items()}


@dataclass
class TradeJournalEntry:
    """A single trade journal entry with full lifecycle."""
    trade_id: str
    pair_id: str
    strategy: str
    side: str                    # "long_spread" or "short_spread"
    instrument_a: str
    instrument_b: str

    # Entry
    entry_time: float = 0.0
    entry_price_a: float = 0.0
    entry_price_b: float = 0.0
    entry_spread: float = 0.0
    entry_reason: str = ""
    entry_context: TradeContext = field(default_factory=TradeContext)

    # Exit
    exit_time: float = 0.0
    exit_price_a: float = 0.0
    exit_price_b: float = 0.0
    exit_spread: float = 0.0
    exit_reason: str = ""
    exit_context: TradeContext = field(default_factory=TradeContext)

    # Results
    pnl_usd: float = 0.0
    pnl_bps: float = 0.0
    commission_usd: float = 0.0
    funding_pnl_usd: float = 0.0
    slippage_bps: float = 0.0
    hold_duration_hours: float = 0.0

    # Quality scores (0-100)
    entry_quality_score: float = 0.0
    exit_quality_score: float = 0.0
    overall_quality_score: float = 0.0

    # Tags
    tags: list[str] = field(default_factory=list)
    notes: str = ""

    # Status
    status: str = "open"         # open, closed, cancelled

    def close(
        self,
        exit_price_a: float,
        exit_price_b: float,
        pnl_usd: float,
        exit_reason: str = "",
        commission: float = 0.0,
        exit_context: TradeContext | None = None,
    ) -> None:
        """Close the trade with exit information."""
        self.exit_time = time.time()
        self.exit_price_a = exit_price_a
        self.exit_price_b = exit_price_b
        self.exit_spread = exit_price_a - exit_price_b
        self.pnl_usd = pnl_usd
        self.commission_usd = commission
        self.exit_reason = exit_reason
        self.status = "closed"

        if exit_context:
            self.exit_context = exit_context

        if self.entry_time > 0:
            self.hold_duration_hours = (self.exit_time - self.entry_time) / 3600

        # Compute quality scores
        self._compute_quality_scores()

    def _compute_quality_scores(self) -> None:
        """Score entry and exit quality."""
        # Entry quality: how well timed was the entry?
        entry_score = 50.0
        ctx = self.entry_context

        # Z-score extremity at entry (higher = better for MR)
        if abs(ctx.z_score) > 2.5:
            entry_score += 20
        elif abs(ctx.z_score) > 2.0:
            entry_score += 10
        elif abs(ctx.z_score) < 1.5:
            entry_score -= 15

        # Regime confirmation
        if ctx.regime in ("mean_reverting", "choppy"):
            entry_score += 10
        elif ctx.regime == "trending":
            entry_score -= 20

        # Agent consensus
        if ctx.agent_consensus == "strong_consensus":
            entry_score += 15
        elif ctx.agent_consensus == "no_consensus":
            entry_score -= 10

        # Book conditions at entry
        if ctx.bid_ask_spread_bps < 3:
            entry_score += 5
        if abs(ctx.book_imbalance) < 0.2:
            entry_score += 5

        self.entry_quality_score = max(0, min(100, entry_score))

        # Exit quality: did we exit at the right time?
        exit_score = 50.0

        # PnL contribution
        if self.pnl_usd > 0:
            exit_score += 20
        elif self.pnl_usd < -self.commission_usd * 2:
            exit_score -= 20

        # Hold duration
        if 0.5 < self.hold_duration_hours < 48:
            exit_score += 10
        elif self.hold_duration_hours > 168:  # >1 week
            exit_score -= 15

        # Exit z-score (should be near 0 for MR)
        exit_z = abs(self.exit_context.z_score)
        if exit_z < 0.5:
            exit_score += 15  # Exited near mean
        elif exit_z > 2.0:
            exit_score -= 10  # Exited too far from mean

        self.exit_quality_score = max(0, min(100, exit_score))

        # Overall
        self.overall_quality_score = (
            self.entry_quality_score * 0.4 +
            self.exit_quality_score * 0.4 +
            (50 + min(50, self.pnl_bps * 5)) * 0.2
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "trade_id": self.trade_id,
            "pair_id": self.pair_id,
            "strategy": self.strategy,
            "side": self.side,
            "instrument_a": self.instrument_a,
            "instrument_b": self.instrument_b,
            "entry_time": self.entry_time,
            "exit_time": self.exit_time,
            "pnl_usd": round(self.pnl_usd, 4),
            "pnl_bps": round(self.pnl_bps, 2),
            "commission_usd": round(self.commission_usd, 4),
            "hold_hours": round(self.hold_duration_hours, 2),
            "entry_reason": self.entry_reason,
            "exit_reason": self.exit_reason,
            "entry_quality": round(self.entry_quality_score, 1),
            "exit_quality": round(self.exit_quality_score, 1),
            "overall_quality": round(self.overall_quality_score, 1),
            "regime_at_entry": self.entry_context.regime,
            "z_score_at_entry": round(self.entry_context.z_score, 4),
            "tags": self.tags,
            "status": self.status,
        }


class TradeJournal:
    """
    Comprehensive trade journal for analysis and improvement.

    Records full trade context, computes quality scores,
    and provides retrospective analysis tools.

    Parameters:
        max_entries: Maximum journal entries to keep in memory
        persist_path: Optional path for persistent storage
    """

    def __init__(
        self,
        max_entries: int = 10000,
        persist_path: str | Path | None = None,
    ) -> None:
        self.max_entries = max_entries
        self.persist_path = Path(persist_path) if persist_path else None

        self._entries: list[TradeJournalEntry] = []
        self._open_trades: dict[str, TradeJournalEntry] = {}
        self._tag_index: dict[str, list[str]] = defaultdict(list)
        self._strategy_index: dict[str, list[str]] = defaultdict(list)
        self._pair_index: dict[str, list[str]] = defaultdict(list)

    def open_trade(
        self,
        trade_id: str,
        pair_id: str,
        strategy: str,
        side: str,
        instrument_a: str,
        instrument_b: str,
        entry_price_a: float,
        entry_price_b: float,
        entry_reason: str = "",
        context: TradeContext | None = None,
        tags: list[str] | None = None,
    ) -> TradeJournalEntry:
        """Record a new trade entry."""
        entry = TradeJournalEntry(
            trade_id=trade_id,
            pair_id=pair_id,
            strategy=strategy,
            side=side,
            instrument_a=instrument_a,
            instrument_b=instrument_b,
            entry_time=time.time(),
            entry_price_a=entry_price_a,
            entry_price_b=entry_price_b,
            entry_spread=entry_price_a - entry_price_b,
            entry_reason=entry_reason,
            entry_context=context or TradeContext(),
            tags=tags or [],
        )

        self._open_trades[trade_id] = entry
        self._entries.append(entry)

        # Index
        for tag in entry.tags:
            self._tag_index[tag].append(trade_id)
        self._strategy_index[strategy].append(trade_id)
        self._pair_index[pair_id].append(trade_id)

        # Trim if needed
        if len(self._entries) > self.max_entries:
            self._entries = self._entries[-self.max_entries:]

        logger.info(
            "trade_opened",
            trade_id=trade_id, pair=pair_id, side=side,
            z_score=round(entry.entry_context.z_score, 4),
        )

        return entry

    def close_trade(
        self,
        trade_id: str,
        exit_price_a: float,
        exit_price_b: float,
        pnl_usd: float,
        exit_reason: str = "",
        commission: float = 0.0,
        exit_context: TradeContext | None = None,
    ) -> TradeJournalEntry | None:
        """Close an open trade."""
        entry = self._open_trades.pop(trade_id, None)
        if not entry:
            return None

        entry.close(
            exit_price_a=exit_price_a,
            exit_price_b=exit_price_b,
            pnl_usd=pnl_usd,
            exit_reason=exit_reason,
            commission=commission,
            exit_context=exit_context,
        )

        logger.info(
            "trade_closed",
            trade_id=trade_id,
            pnl=round(pnl_usd, 4),
            quality=round(entry.overall_quality_score, 1),
            hold_hours=round(entry.hold_duration_hours, 2),
        )

        return entry

    def add_note(self, trade_id: str, note: str) -> None:
        """Add a note to a trade."""
        for entry in reversed(self._entries):
            if entry.trade_id == trade_id:
                entry.notes += f"\n{note}" if entry.notes else note
                break

    def add_tag(self, trade_id: str, tag: str) -> None:
        """Add a tag to a trade."""
        for entry in reversed(self._entries):
            if entry.trade_id == trade_id:
                if tag not in entry.tags:
                    entry.tags.append(tag)
                    self._tag_index[tag].append(trade_id)
                break

    # ── Analysis ─────────────────────────────────────────────────────────

    def closed_trades(self) -> list[TradeJournalEntry]:
        """Get all closed trades."""
        return [e for e in self._entries if e.status == "closed"]

    def trades_by_strategy(self, strategy: str) -> list[TradeJournalEntry]:
        """Get trades by strategy."""
        trade_ids = self._strategy_index.get(strategy, [])
        return [e for e in self._entries if e.trade_id in trade_ids]

    def trades_by_pair(self, pair_id: str) -> list[TradeJournalEntry]:
        """Get trades for a specific pair."""
        trade_ids = self._pair_index.get(pair_id, [])
        return [e for e in self._entries if e.trade_id in trade_ids]

    def trades_by_tag(self, tag: str) -> list[TradeJournalEntry]:
        """Get trades with a specific tag."""
        trade_ids = self._tag_index.get(tag, [])
        return [e for e in self._entries if e.trade_id in trade_ids]

    def performance_by_strategy(self) -> dict[str, dict[str, Any]]:
        """Break down performance by strategy."""
        result: dict[str, dict[str, Any]] = {}

        for strategy, trade_ids in self._strategy_index.items():
            trades = [e for e in self._entries
                      if e.trade_id in trade_ids and e.status == "closed"]
            if not trades:
                continue

            pnls = [t.pnl_usd for t in trades]
            wins = [p for p in pnls if p > 0]
            losses = [p for p in pnls if p <= 0]

            result[strategy] = {
                "total_trades": len(trades),
                "total_pnl": round(sum(pnls), 4),
                "avg_pnl": round(float(np.mean(pnls)), 4),
                "win_rate": round(len(wins) / len(pnls), 4) if pnls else 0,
                "avg_win": round(float(np.mean(wins)), 4) if wins else 0,
                "avg_loss": round(float(np.mean(losses)), 4) if losses else 0,
                "profit_factor": round(sum(wins) / abs(sum(losses)), 2) if losses else float("inf"),
                "avg_quality": round(float(np.mean([t.overall_quality_score for t in trades])), 1),
                "avg_hold_hours": round(float(np.mean([t.hold_duration_hours for t in trades])), 2),
            }

        return result

    def performance_by_regime(self) -> dict[str, dict[str, Any]]:
        """Break down performance by market regime at entry."""
        regime_trades: dict[str, list[TradeJournalEntry]] = defaultdict(list)

        for entry in self._entries:
            if entry.status == "closed":
                regime_trades[entry.entry_context.regime].append(entry)

        result = {}
        for regime, trades in regime_trades.items():
            pnls = [t.pnl_usd for t in trades]
            result[regime] = {
                "trade_count": len(trades),
                "total_pnl": round(sum(pnls), 4),
                "avg_pnl": round(float(np.mean(pnls)), 4),
                "win_rate": round(sum(1 for p in pnls if p > 0) / len(pnls), 4),
                "avg_quality": round(float(np.mean([t.overall_quality_score for t in trades])), 1),
            }

        return result

    def performance_by_hour(self) -> dict[int, dict[str, Any]]:
        """Performance by hour of day (UTC)."""
        hourly: dict[int, list[float]] = defaultdict(list)

        for entry in self._entries:
            if entry.status == "closed" and entry.entry_time > 0:
                hour = datetime.fromtimestamp(entry.entry_time, tz=timezone.utc).hour
                hourly[hour].append(entry.pnl_usd)

        return {
            hour: {
                "trades": len(pnls),
                "total_pnl": round(sum(pnls), 4),
                "avg_pnl": round(float(np.mean(pnls)), 4),
                "win_rate": round(sum(1 for p in pnls if p > 0) / len(pnls), 4),
            }
            for hour, pnls in sorted(hourly.items())
        }

    def performance_by_weekday(self) -> dict[str, dict[str, Any]]:
        """Performance by day of week."""
        days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        daily: dict[int, list[float]] = defaultdict(list)

        for entry in self._entries:
            if entry.status == "closed" and entry.entry_time > 0:
                weekday = datetime.fromtimestamp(entry.entry_time, tz=timezone.utc).weekday()
                daily[weekday].append(entry.pnl_usd)

        return {
            days[wd]: {
                "trades": len(pnls),
                "total_pnl": round(sum(pnls), 4),
                "win_rate": round(sum(1 for p in pnls if p > 0) / len(pnls), 4),
            }
            for wd, pnls in sorted(daily.items())
        }

    def streak_analysis(self) -> dict[str, Any]:
        """Analyze win/loss streaks."""
        closed = self.closed_trades()
        if not closed:
            return {}

        # Sort by exit time
        sorted_trades = sorted(closed, key=lambda t: t.exit_time)
        pnls = [t.pnl_usd for t in sorted_trades]

        # Find streaks
        current_streak = 0
        max_win_streak = 0
        max_loss_streak = 0
        current_type = "none"

        for pnl in pnls:
            if pnl > 0:
                if current_type == "win":
                    current_streak += 1
                else:
                    current_streak = 1
                    current_type = "win"
                max_win_streak = max(max_win_streak, current_streak)
            else:
                if current_type == "loss":
                    current_streak += 1
                else:
                    current_streak = 1
                    current_type = "loss"
                max_loss_streak = max(max_loss_streak, current_streak)

        return {
            "max_win_streak": max_win_streak,
            "max_loss_streak": max_loss_streak,
            "current_streak": current_streak,
            "current_streak_type": current_type,
        }

    def quality_distribution(self) -> dict[str, Any]:
        """Distribution of trade quality scores."""
        closed = self.closed_trades()
        if not closed:
            return {}

        scores = [t.overall_quality_score for t in closed]
        entry_scores = [t.entry_quality_score for t in closed]
        exit_scores = [t.exit_quality_score for t in closed]

        return {
            "overall": {
                "mean": round(float(np.mean(scores)), 1),
                "median": round(float(np.median(scores)), 1),
                "std": round(float(np.std(scores)), 1),
                "min": round(float(np.min(scores)), 1),
                "max": round(float(np.max(scores)), 1),
            },
            "entry": {
                "mean": round(float(np.mean(entry_scores)), 1),
                "std": round(float(np.std(entry_scores)), 1),
            },
            "exit": {
                "mean": round(float(np.mean(exit_scores)), 1),
                "std": round(float(np.std(exit_scores)), 1),
            },
            "buckets": {
                "excellent_80_100": sum(1 for s in scores if s >= 80),
                "good_60_80": sum(1 for s in scores if 60 <= s < 80),
                "average_40_60": sum(1 for s in scores if 40 <= s < 60),
                "poor_0_40": sum(1 for s in scores if s < 40),
            },
        }

    # ── Export ────────────────────────────────────────────────────────────

    def export_csv(self, filepath: str | Path) -> Path:
        """Export journal to CSV."""
        filepath = Path(filepath)
        closed = self.closed_trades()

        with open(filepath, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=[
                "trade_id", "pair_id", "strategy", "side",
                "entry_time", "exit_time", "hold_hours",
                "pnl_usd", "commission_usd", "slippage_bps",
                "entry_z_score", "exit_z_score", "regime_at_entry",
                "entry_quality", "exit_quality", "overall_quality",
                "entry_reason", "exit_reason", "tags",
            ])
            writer.writeheader()
            for trade in closed:
                writer.writerow({
                    "trade_id": trade.trade_id,
                    "pair_id": trade.pair_id,
                    "strategy": trade.strategy,
                    "side": trade.side,
                    "entry_time": trade.entry_time,
                    "exit_time": trade.exit_time,
                    "hold_hours": round(trade.hold_duration_hours, 2),
                    "pnl_usd": round(trade.pnl_usd, 4),
                    "commission_usd": round(trade.commission_usd, 4),
                    "slippage_bps": round(trade.slippage_bps, 2),
                    "entry_z_score": round(trade.entry_context.z_score, 4),
                    "exit_z_score": round(trade.exit_context.z_score, 4),
                    "regime_at_entry": trade.entry_context.regime,
                    "entry_quality": round(trade.entry_quality_score, 1),
                    "exit_quality": round(trade.exit_quality_score, 1),
                    "overall_quality": round(trade.overall_quality_score, 1),
                    "entry_reason": trade.entry_reason,
                    "exit_reason": trade.exit_reason,
                    "tags": ",".join(trade.tags),
                })

        logger.info("journal_exported", path=str(filepath), trades=len(closed))
        return filepath

    def export_json(self, filepath: str | Path) -> Path:
        """Export journal to JSON."""
        filepath = Path(filepath)
        data = [e.to_dict() for e in self._entries]
        with open(filepath, "w") as f:
            json.dump(data, f, indent=2, default=str)
        return filepath

    # ── Summary ──────────────────────────────────────────────────────────

    def summary(self) -> dict[str, Any]:
        """Overall journal summary."""
        closed = self.closed_trades()
        if not closed:
            return {
                "total_entries": len(self._entries),
                "open_trades": len(self._open_trades),
                "closed_trades": 0,
            }

        pnls = [t.pnl_usd for t in closed]
        wins = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p <= 0]

        return {
            "total_entries": len(self._entries),
            "open_trades": len(self._open_trades),
            "closed_trades": len(closed),
            "total_pnl": round(sum(pnls), 4),
            "avg_pnl": round(float(np.mean(pnls)), 4),
            "win_rate": round(len(wins) / len(pnls), 4),
            "profit_factor": round(sum(wins) / abs(sum(losses)), 2) if losses else 0,
            "avg_quality_score": round(float(np.mean([t.overall_quality_score for t in closed])), 1),
            "avg_hold_hours": round(float(np.mean([t.hold_duration_hours for t in closed])), 2),
            "strategies_used": list(self._strategy_index.keys()),
            "pairs_traded": list(self._pair_index.keys()),
            "unique_tags": list(self._tag_index.keys()),
        }
