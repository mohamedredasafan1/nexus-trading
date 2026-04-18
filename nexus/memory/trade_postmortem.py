"""Trade post-mortem — structured learning from every closed trade.

Every closed trade writes a record: signal_source, entry_z_score, debate_outcome,
risk_manager_confidence, actual_pnl, market_conditions, what_worked, what_failed.
Before similar signals fire again, agents load the most similar historical post-mortems.

Reference: mem0ai/mem0 (self-editing), HKUDS/AI-Trader (diary pattern)
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import structlog

from nexus.config import get_settings

logger = structlog.get_logger(__name__)


@dataclass(slots=True)
class TradePostMortem:
    """Structured post-mortem record for a single closed trade."""

    # Identification
    postmortem_id: str = ""
    pair: tuple[str, str] = ("", "")
    pair_id: str = ""
    direction: str = ""  # "long_spread" or "short_spread"
    strategy_id: str = "stat_arb"

    # Entry conditions
    entry_z_score: float = 0.0
    entry_spread: float = 0.0
    entry_hedge_ratio: float = 0.0
    entry_ts: float = 0.0
    entry_regime: str = ""
    entry_price_a: float = 0.0
    entry_price_b: float = 0.0

    # Exit conditions
    exit_z_score: float = 0.0
    exit_spread: float = 0.0
    exit_hedge_ratio: float = 0.0
    exit_ts: float = 0.0
    exit_regime: str = ""
    exit_reason: str = ""  # z_score_reversal, stop_loss, regime_chaotic, etc.

    # Agent decision context
    debate_outcome: str = ""  # "trade", "hold", "close"
    bull_confidence: float = 0.0
    bear_confidence: float = 0.0
    risk_manager_confidence: float = 0.0
    risk_vetoed: bool = False
    agent_votes: dict[str, str] = field(default_factory=dict)
    debate_rounds: int = 0

    # Performance
    realized_pnl: float = 0.0
    carry_pnl: float = 0.0
    total_pnl: float = 0.0
    return_pct: float = 0.0
    hold_hours: float = 0.0
    max_unrealized_pnl: float = 0.0
    max_adverse_excursion: float = 0.0  # worst drawdown during trade

    # Market conditions at entry
    market_conditions: dict[str, Any] = field(default_factory=dict)
    correlation_at_entry: float = 0.0
    half_life_at_entry: float = 0.0
    funding_rate_a: float = 0.0
    funding_rate_b: float = 0.0
    book_imbalance_a: float = 0.0
    book_imbalance_b: float = 0.0

    # Analysis
    what_worked: str = ""
    what_failed: str = ""
    lessons_learned: str = ""
    is_profitable: bool = False
    is_significant: bool = False  # |pnl| > 0.5% of capital

    def __post_init__(self) -> None:
        if not self.postmortem_id:
            raw = f"{self.pair_id}_{self.entry_ts}_{self.exit_ts}"
            self.postmortem_id = hashlib.sha256(raw.encode()).hexdigest()[:16]
        if not self.pair_id and self.pair:
            self.pair_id = f"{self.pair[0]}-{self.pair[1]}"
        self.total_pnl = self.realized_pnl + self.carry_pnl
        self.is_profitable = self.total_pnl > 0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["pair"] = list(self.pair)
        return d

    def to_memory_string(self) -> str:
        """Format as a memory-friendly string for Mem0 / Supermemory."""
        outcome = "PROFIT" if self.is_profitable else "LOSS"
        return (
            f"Trade {self.pair_id} ({self.direction}): {outcome} "
            f"PnL=${self.total_pnl:+.4f} ({self.return_pct:+.2%}). "
            f"Entry z={self.entry_z_score:.2f} in {self.entry_regime} regime. "
            f"Exit z={self.exit_z_score:.2f} reason={self.exit_reason}. "
            f"Hold={self.hold_hours:.1f}h. "
            f"Debate: {self.debate_outcome} (bull={self.bull_confidence:.2f}, "
            f"bear={self.bear_confidence:.2f}). "
            f"What worked: {self.what_worked}. "
            f"What failed: {self.what_failed}."
        )

    def similarity_key(self) -> tuple[str, str, float, str]:
        """Key for finding similar past trades."""
        z_bucket = round(self.entry_z_score * 2) / 2  # 0.5 increments
        return (self.pair_id, self.direction, z_bucket, self.entry_regime)


class TradePostMortemAnalyzer:
    """Analyze completed trades and generate structured post-mortems."""

    def __init__(self, llm_client: Any = None) -> None:
        self._llm = llm_client
        self._settings = get_settings()

    async def analyze_trade(
        self,
        *,
        pair: tuple[str, str],
        direction: str,
        entry_z: float,
        exit_z: float,
        entry_regime: str,
        exit_regime: str,
        exit_reason: str,
        realized_pnl: float,
        carry_pnl: float,
        hold_hours: float,
        entry_price_a: float,
        entry_price_b: float,
        entry_hedge_ratio: float,
        correlation: float,
        half_life: float,
        debate_outcome: str = "",
        bull_confidence: float = 0.0,
        bear_confidence: float = 0.0,
        risk_confidence: float = 0.0,
        agent_votes: dict[str, str] | None = None,
        debate_rounds: int = 0,
        funding_rate_a: float = 0.0,
        funding_rate_b: float = 0.0,
        max_unrealized: float = 0.0,
        max_adverse: float = 0.0,
        additional_context: dict[str, Any] | None = None,
    ) -> TradePostMortem:
        """Analyze a completed trade and produce a structured post-mortem."""
        total_pnl = realized_pnl + carry_pnl
        is_profit = total_pnl > 0
        capital = self._settings.initial_capital_usd
        return_pct = total_pnl / capital if capital > 0 else 0.0
        is_significant = abs(total_pnl) > capital * 0.005  # > 0.5% of capital

        # Determine what worked / failed using rule-based analysis
        what_worked = self._analyze_success(
            is_profit=is_profit,
            entry_z=entry_z,
            exit_z=exit_z,
            exit_reason=exit_reason,
            entry_regime=entry_regime,
            hold_hours=hold_hours,
            carry_pnl=carry_pnl,
            debate_outcome=debate_outcome,
        )

        what_failed = self._analyze_failure(
            is_profit=is_profit,
            entry_z=entry_z,
            exit_z=exit_z,
            exit_reason=exit_reason,
            entry_regime=entry_regime,
            exit_regime=exit_regime,
            hold_hours=hold_hours,
            max_adverse=max_adverse,
            debate_outcome=debate_outcome,
        )

        lessons = self._derive_lessons(
            is_profit=is_profit,
            what_worked=what_worked,
            what_failed=what_failed,
            entry_regime=entry_regime,
            exit_reason=exit_reason,
            hold_hours=hold_hours,
            return_pct=return_pct,
        )

        # If LLM is available and trade is significant, get LLM analysis
        if self._llm and is_significant:
            llm_analysis = await self._llm_analyze(
                pair=pair,
                direction=direction,
                entry_z=entry_z,
                exit_z=exit_z,
                entry_regime=entry_regime,
                exit_regime=exit_regime,
                exit_reason=exit_reason,
                total_pnl=total_pnl,
                hold_hours=hold_hours,
                what_worked=what_worked,
                what_failed=what_failed,
            )
            if llm_analysis.get("what_worked"):
                what_worked = llm_analysis["what_worked"]
            if llm_analysis.get("what_failed"):
                what_failed = llm_analysis["what_failed"]
            if llm_analysis.get("lessons"):
                lessons = llm_analysis["lessons"]

        pm = TradePostMortem(
            pair=pair,
            direction=direction,
            entry_z_score=entry_z,
            exit_z_score=exit_z,
            entry_hedge_ratio=entry_hedge_ratio,
            entry_ts=time.time() - hold_hours * 3600,
            entry_regime=entry_regime,
            entry_price_a=entry_price_a,
            entry_price_b=entry_price_b,
            exit_ts=time.time(),
            exit_regime=exit_regime,
            exit_reason=exit_reason,
            debate_outcome=debate_outcome,
            bull_confidence=bull_confidence,
            bear_confidence=bear_confidence,
            risk_manager_confidence=risk_confidence,
            agent_votes=agent_votes or {},
            debate_rounds=debate_rounds,
            realized_pnl=realized_pnl,
            carry_pnl=carry_pnl,
            return_pct=return_pct,
            hold_hours=hold_hours,
            max_unrealized_pnl=max_unrealized,
            max_adverse_excursion=max_adverse,
            correlation_at_entry=correlation,
            half_life_at_entry=half_life,
            funding_rate_a=funding_rate_a,
            funding_rate_b=funding_rate_b,
            what_worked=what_worked,
            what_failed=what_failed,
            lessons_learned=lessons,
            is_significant=is_significant,
            market_conditions=additional_context or {},
        )

        logger.info(
            "trade_postmortem_complete",
            pair=pm.pair_id,
            pnl=round(pm.total_pnl, 4),
            profitable=pm.is_profitable,
            significant=pm.is_significant,
        )

        return pm

    def _analyze_success(
        self,
        *,
        is_profit: bool,
        entry_z: float,
        exit_z: float,
        exit_reason: str,
        entry_regime: str,
        hold_hours: float,
        carry_pnl: float,
        debate_outcome: str,
    ) -> str:
        """Rule-based analysis of what worked in this trade."""
        points: list[str] = []

        if is_profit:
            if exit_reason == "z_score_reversal":
                points.append("Spread reverted to mean as expected")
            if entry_regime == "mean_reverting":
                points.append("Correct regime identification (mean-reverting)")
            if abs(entry_z) > 2.0:
                points.append(f"Strong entry signal (z={entry_z:.2f})")
            if hold_hours < 48:
                points.append(f"Fast mean reversion ({hold_hours:.1f}h)")
            if carry_pnl > 0:
                points.append(f"Positive carry contribution (${carry_pnl:.4f})")
            if debate_outcome == "trade":
                points.append("Agent debate correctly identified opportunity")
        else:
            # Even in losing trades, something may have worked
            if exit_reason == "stop_loss":
                points.append("Stop loss limited the damage")
            if exit_reason == "regime_chaotic":
                points.append("Regime detector correctly identified environment change")

        return "; ".join(points) if points else "No clear positive factors identified"

    def _analyze_failure(
        self,
        *,
        is_profit: bool,
        entry_z: float,
        exit_z: float,
        exit_reason: str,
        entry_regime: str,
        exit_regime: str,
        hold_hours: float,
        max_adverse: float,
        debate_outcome: str,
    ) -> str:
        """Rule-based analysis of what failed."""
        points: list[str] = []

        if not is_profit:
            if exit_reason == "stop_loss":
                points.append(f"Spread diverged further instead of reverting (exit z={exit_z:.2f})")
            if entry_regime != exit_regime:
                points.append(
                    f"Regime changed during trade ({entry_regime} → {exit_regime})"
                )
            if exit_reason == "cointegration_break":
                points.append("Cointegration relationship broke down")
            if hold_hours > 72:
                points.append(f"Position held too long ({hold_hours:.1f}h)")
            if max_adverse < -0.01:
                points.append(f"Significant adverse move (MAE={max_adverse:.4f})")
        else:
            # Even profitable trades can have failure points
            if hold_hours > 96:
                points.append(f"Slow mean reversion ({hold_hours:.1f}h) — capital was tied up")
            if max_adverse < -0.005:
                points.append("Significant unrealized loss before recovery")

        return "; ".join(points) if points else "No clear failure factors"

    def _derive_lessons(
        self,
        *,
        is_profit: bool,
        what_worked: str,
        what_failed: str,
        entry_regime: str,
        exit_reason: str,
        hold_hours: float,
        return_pct: float,
    ) -> str:
        """Derive actionable lessons from the trade."""
        lessons: list[str] = []

        if not is_profit and entry_regime != "mean_reverting":
            lessons.append(
                f"Avoid entries in {entry_regime} regime — this trade confirms it"
            )
        if exit_reason == "stop_loss":
            lessons.append("Consider tightening entry threshold or reducing size")
        if hold_hours > 96 and is_profit:
            lessons.append("Profitable but slow — consider wider exit threshold")
        if abs(return_pct) > 0.02:
            lessons.append(
                f"Significant trade ({return_pct:+.2%}) — review for pattern"
            )

        return "; ".join(lessons) if lessons else "Standard trade within expectations"

    async def _llm_analyze(
        self,
        *,
        pair: tuple[str, str],
        direction: str,
        entry_z: float,
        exit_z: float,
        entry_regime: str,
        exit_regime: str,
        exit_reason: str,
        total_pnl: float,
        hold_hours: float,
        what_worked: str,
        what_failed: str,
    ) -> dict[str, str]:
        """Use LLM for deeper analysis of significant trades."""
        prompt = (
            f"Analyze this stat-arb trade post-mortem:\n"
            f"Pair: {pair[0]}/{pair[1]}, Direction: {direction}\n"
            f"Entry z={entry_z:.2f} ({entry_regime}), Exit z={exit_z:.2f} ({exit_regime})\n"
            f"Exit reason: {exit_reason}, PnL: ${total_pnl:+.4f}, Hold: {hold_hours:.1f}h\n"
            f"Initial analysis - Worked: {what_worked}\n"
            f"Initial analysis - Failed: {what_failed}\n\n"
            f"Provide concise JSON: what_worked, what_failed, lessons (each <100 words)"
        )
        try:
            response = await self._llm(prompt)
            if isinstance(response, str):
                # Try to parse JSON from response
                start = response.find("{")
                end = response.rfind("}") + 1
                if start >= 0 and end > start:
                    return json.loads(response[start:end])
        except Exception as e:
            logger.debug("llm_postmortem_failed", error=str(e))
        return {}


class PostMortemStore:
    """Persistent store for trade post-mortems with similarity search."""

    def __init__(self) -> None:
        self._store: list[TradePostMortem] = []
        self._index: dict[tuple, list[int]] = {}  # similarity_key -> indices

    def add(self, pm: TradePostMortem) -> None:
        """Add a post-mortem to the store."""
        idx = len(self._store)
        self._store.append(pm)
        key = pm.similarity_key()
        if key not in self._index:
            self._index[key] = []
        self._index[key].append(idx)

    def find_similar(
        self,
        pair_id: str,
        direction: str,
        z_score: float,
        regime: str,
        limit: int = 5,
    ) -> list[TradePostMortem]:
        """Find the most similar past post-mortems."""
        z_bucket = round(z_score * 2) / 2
        key = (pair_id, direction, z_bucket, regime)

        # Exact match
        if key in self._index:
            indices = self._index[key][-limit:]
            return [self._store[i] for i in indices]

        # Fuzzy match: same pair, similar z-score
        matches: list[tuple[float, TradePostMortem]] = []
        for pm in self._store:
            if pm.pair_id != pair_id:
                continue
            score = 0.0
            score += 1.0 if pm.direction == direction else 0.0
            score += max(0, 1.0 - abs(pm.entry_z_score - z_score) / 2.0)
            score += 0.5 if pm.entry_regime == regime else 0.0
            matches.append((score, pm))

        matches.sort(key=lambda x: x[0], reverse=True)
        return [pm for _, pm in matches[:limit]]

    def get_pair_stats(self, pair_id: str) -> dict[str, Any]:
        """Get aggregate statistics for a pair."""
        pair_trades = [pm for pm in self._store if pm.pair_id == pair_id]
        if not pair_trades:
            return {"pair_id": pair_id, "total_trades": 0}

        pnls = [pm.total_pnl for pm in pair_trades]
        wins = sum(1 for p in pnls if p > 0)
        hold_times = [pm.hold_hours for pm in pair_trades]

        return {
            "pair_id": pair_id,
            "total_trades": len(pair_trades),
            "wins": wins,
            "losses": len(pair_trades) - wins,
            "win_rate": wins / len(pair_trades),
            "total_pnl": round(sum(pnls), 4),
            "avg_pnl": round(np.mean(pnls), 4),
            "best_trade": round(max(pnls), 4),
            "worst_trade": round(min(pnls), 4),
            "avg_hold_hours": round(np.mean(hold_times), 1),
            "avg_winning_hold": round(
                np.mean([h for h, p in zip(hold_times, pnls) if p > 0]) if wins > 0 else 0,
                1,
            ),
        }

    def get_regime_performance(self) -> dict[str, dict[str, Any]]:
        """Break down performance by entry regime."""
        regimes: dict[str, list[float]] = {}
        for pm in self._store:
            if pm.entry_regime not in regimes:
                regimes[pm.entry_regime] = []
            regimes[pm.entry_regime].append(pm.total_pnl)

        result: dict[str, dict[str, Any]] = {}
        for regime, pnls in regimes.items():
            wins = sum(1 for p in pnls if p > 0)
            result[regime] = {
                "trades": len(pnls),
                "win_rate": wins / len(pnls) if pnls else 0,
                "total_pnl": round(sum(pnls), 4),
                "avg_pnl": round(np.mean(pnls), 4),
            }
        return result

    def common_failure_patterns(self, limit: int = 5) -> list[str]:
        """Extract the most common failure patterns from losing trades."""
        pattern_counts: dict[str, int] = {}
        for pm in self._store:
            if pm.is_profitable:
                continue
            for pattern in pm.what_failed.split("; "):
                pattern = pattern.strip()
                if pattern and pattern != "No clear failure factors":
                    pattern_counts[pattern] = pattern_counts.get(pattern, 0) + 1

        sorted_patterns = sorted(pattern_counts.items(), key=lambda x: x[1], reverse=True)
        return [p for p, _ in sorted_patterns[:limit]]

    @property
    def total_trades(self) -> int:
        return len(self._store)

    def summary(self) -> dict[str, Any]:
        if not self._store:
            return {"total_trades": 0}
        pnls = [pm.total_pnl for pm in self._store]
        wins = sum(1 for p in pnls if p > 0)
        return {
            "total_trades": len(self._store),
            "wins": wins,
            "win_rate": round(wins / len(self._store), 3),
            "total_pnl": round(sum(pnls), 4),
            "avg_pnl": round(np.mean(pnls), 4),
            "significant_trades": sum(1 for pm in self._store if pm.is_significant),
            "unique_pairs": len(set(pm.pair_id for pm in self._store)),
            "common_failures": self.common_failure_patterns(3),
        }


async def persist_postmortem(pm: TradePostMortem, mem: Any | None = None) -> None:
    """Write structured post-mortem to memory layer + Supabase."""
    # Store in Mem0 memory
    if mem is not None:
        memory_string = pm.to_memory_string()
        if hasattr(mem, "add"):
            await mem.add(
                memory_string,
                category="trade_postmortem",
                pair=pm.pair_id,
                metadata={
                    "postmortem_id": pm.postmortem_id,
                    "pnl": pm.total_pnl,
                    "profitable": pm.is_profitable,
                    "regime": pm.entry_regime,
                    "direction": pm.direction,
                },
            )
        elif hasattr(mem, "remember"):
            await mem.remember(
                memory_string,
                category="trade_postmortem",
                pair=pm.pair_id,
            )

    # Store in Supabase if configured
    settings = get_settings()
    if settings.has_supabase:
        try:
            from nexus.data.supabase_store import SupabaseStore

            store = SupabaseStore()
            await store.insert_trade_postmortem(pm.to_dict())
        except Exception as e:
            logger.debug("supabase_postmortem_save_failed", error=str(e))

    logger.info(
        "postmortem_persisted",
        pair=pm.pair_id,
        id=pm.postmortem_id,
        pnl=round(pm.total_pnl, 4),
    )
