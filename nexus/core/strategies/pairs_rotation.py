"""Pairs rotation strategy — dynamic pair selection and rotation.

Continuously evaluates the cointegration universe and rotates into
the highest-quality pairs while exiting deteriorating ones.

Features:
- Pair scoring based on cointegration strength, half-life, and spread behavior
- Dynamic pair universe with scheduled re-evaluation
- Entry/exit rules based on pair quality decay
- Cross-pair correlation-aware selection
- Pair capacity management (max concurrent pairs)
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import structlog

logger = structlog.get_logger(__name__)


@dataclass(slots=True)
class PairScore:
    """Quality score for a candidate pair."""
    pair_id: str
    instrument_a: str
    instrument_b: str
    cointegration_pvalue: float  # ADF p-value (lower = better)
    half_life: float             # Mean reversion half-life in periods
    hurst_exponent: float        # <0.5 = mean-reverting
    spread_std: float            # Spread volatility
    correlation: float           # Rolling correlation
    mean_reversion_score: float  # Composite MR score 0-100
    liquidity_score: float       # Combined liquidity of both legs
    composite_score: float       # Final ranking score
    last_evaluated: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {k: round(v, 4) if isinstance(v, float) else v
                for k, v in self.__dict__.items()}


@dataclass(slots=True)
class PairAllocation:
    """Allocated pair with sizing."""
    pair_id: str
    instrument_a: str
    instrument_b: str
    allocation_pct: float   # % of portfolio allocated
    hedge_ratio: float
    entry_z: float
    exit_z: float
    status: str = "candidate"  # "candidate", "active", "exiting", "retired"
    entry_ts: float = 0.0
    score_at_entry: float = 0.0
    current_score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {k: round(v, 4) if isinstance(v, float) else v
                for k, v in self.__dict__.items()}


class PairsRotationStrategy:
    """
    Dynamic pair selection and rotation strategy.

    Periodically evaluates the universe of potential pairs and selects
    the top candidates based on cointegration quality, mean-reversion
    speed, and liquidity.

    Parameters:
        max_pairs: Maximum concurrent active pairs
        evaluation_interval_hours: How often to re-evaluate pairs
        min_score: Minimum composite score to enter a pair
        decay_threshold: Score below which to exit a pair
        lookback_periods: Periods of data for evaluation
    """

    def __init__(
        self,
        max_pairs: int = 5,
        evaluation_interval_hours: float = 4.0,
        min_score: float = 60.0,
        decay_threshold: float = 40.0,
        lookback_periods: int = 500,
        max_allocation_per_pair: float = 0.25,
    ) -> None:
        self.max_pairs = max_pairs
        self.evaluation_interval = evaluation_interval_hours * 3600
        self.min_score = min_score
        self.decay_threshold = decay_threshold
        self.lookback_periods = lookback_periods
        self.max_allocation_per_pair = max_allocation_per_pair

        self._pair_scores: dict[str, PairScore] = {}
        self._active_pairs: dict[str, PairAllocation] = {}
        self._retired_pairs: list[str] = []
        self._last_evaluation: float = 0.0
        self._rotation_history: list[dict[str, Any]] = []

    def evaluate_pair(
        self,
        pair_id: str,
        instrument_a: str,
        instrument_b: str,
        prices_a: np.ndarray,
        prices_b: np.ndarray,
        volume_a: float = 0.0,
        volume_b: float = 0.0,
    ) -> PairScore:
        """Evaluate a pair and compute its quality score."""
        from nexus.quant.cointegration import adf_test, half_life

        n = min(len(prices_a), len(prices_b))
        pa = prices_a[-n:]
        pb = prices_b[-n:]

        # Hedge ratio via OLS
        if np.std(pb) > 0:
            beta = np.polyfit(pb, pa, 1)
            hedge_ratio = float(beta[0])
        else:
            hedge_ratio = 1.0

        spread = pa - hedge_ratio * pb

        # Cointegration test
        try:
            adf_stat, adf_pvalue = adf_test(spread)
        except Exception:
            adf_pvalue = 1.0

        # Half-life
        try:
            hl = half_life(spread)
        except Exception:
            hl = 999.0

        # Hurst exponent
        hurst = self._estimate_hurst(spread)

        # Spread standard deviation
        spread_std = float(np.std(spread))

        # Correlation
        corr = float(np.corrcoef(pa, pb)[0, 1]) if n > 2 else 0.0

        # Liquidity score
        liquidity = min(100, (volume_a + volume_b) / 10_000)

        # Mean reversion score (0-100)
        mr_score = 0.0
        if adf_pvalue < 0.05:
            mr_score += 40
        elif adf_pvalue < 0.10:
            mr_score += 20

        if hl > 0 and hl < 100:
            mr_score += max(0, 30 - hl * 0.3)

        if hurst < 0.5:
            mr_score += (0.5 - hurst) * 60

        # Composite score
        composite = (
            mr_score * 0.50
            + corr * 30
            + liquidity * 0.20
        )

        score = PairScore(
            pair_id=pair_id,
            instrument_a=instrument_a,
            instrument_b=instrument_b,
            cointegration_pvalue=adf_pvalue,
            half_life=hl,
            hurst_exponent=hurst,
            spread_std=spread_std,
            correlation=corr,
            mean_reversion_score=mr_score,
            liquidity_score=liquidity,
            composite_score=composite,
            last_evaluated=time.time(),
        )

        self._pair_scores[pair_id] = score
        return score

    def select_pairs(self) -> list[PairAllocation]:
        """Select top pairs for trading based on scores."""
        # Sort by composite score
        candidates = sorted(
            self._pair_scores.values(),
            key=lambda s: s.composite_score,
            reverse=True,
        )

        # Filter by minimum score
        qualified = [c for c in candidates if c.composite_score >= self.min_score]

        # Select top pairs
        selected = []
        for candidate in qualified[:self.max_pairs]:
            if candidate.pair_id not in self._retired_pairs:
                allocation = self._compute_allocation(candidate, len(qualified))
                selected.append(allocation)

        return selected

    def check_rotations(self) -> dict[str, Any]:
        """
        Check for pairs to rotate in/out.

        Returns dict of entries, exits, and adjustments.
        """
        entries = []
        exits = []

        # Check active pairs for decay
        for pair_id, alloc in list(self._active_pairs.items()):
            score = self._pair_scores.get(pair_id)
            if score:
                alloc.current_score = score.composite_score
                if score.composite_score < self.decay_threshold:
                    exits.append(pair_id)
                    self._rotation_history.append({
                        "action": "exit",
                        "pair_id": pair_id,
                        "score": score.composite_score,
                        "reason": "score_decay",
                        "ts": time.time(),
                    })

        # Remove exiting pairs
        for pair_id in exits:
            self._active_pairs[pair_id].status = "exiting"
            self._retired_pairs.append(pair_id)

        # Check for new entries
        available_slots = self.max_pairs - len([
            p for p in self._active_pairs.values() if p.status == "active"
        ])

        if available_slots > 0:
            new_pairs = self.select_pairs()
            for alloc in new_pairs[:available_slots]:
                if alloc.pair_id not in self._active_pairs:
                    alloc.status = "active"
                    alloc.entry_ts = time.time()
                    self._active_pairs[alloc.pair_id] = alloc
                    entries.append(alloc.pair_id)
                    self._rotation_history.append({
                        "action": "entry",
                        "pair_id": alloc.pair_id,
                        "score": alloc.score_at_entry,
                        "ts": time.time(),
                    })

        if len(self._rotation_history) > 200:
            self._rotation_history = self._rotation_history[-100:]

        return {
            "entries": entries,
            "exits": exits,
            "active_pairs": len(self._active_pairs),
            "available_slots": available_slots,
        }

    def _compute_allocation(self, score: PairScore, total_qualified: int) -> PairAllocation:
        """Compute allocation for a pair based on its score."""
        # Score-weighted allocation
        base_alloc = min(
            self.max_allocation_per_pair,
            1.0 / max(1, total_qualified),
        )

        # Adjust by score quality
        quality_mult = score.composite_score / 100.0
        allocation = base_alloc * quality_mult

        # Compute adaptive entry/exit z-scores based on half-life
        if score.half_life > 0 and score.half_life < 50:
            entry_z = 2.0
            exit_z = 0.5
        elif score.half_life >= 50:
            entry_z = 2.5  # Wider entry for slow MR
            exit_z = 0.3
        else:
            entry_z = 2.0
            exit_z = 0.5

        return PairAllocation(
            pair_id=score.pair_id,
            instrument_a=score.instrument_a,
            instrument_b=score.instrument_b,
            allocation_pct=allocation,
            hedge_ratio=0.0,  # Computed dynamically by Kalman filter
            entry_z=entry_z,
            exit_z=exit_z,
            score_at_entry=score.composite_score,
            current_score=score.composite_score,
        )

    def _estimate_hurst(self, series: np.ndarray) -> float:
        """Estimate Hurst exponent via R/S method."""
        n = len(series)
        if n < 20:
            return 0.5

        max_k = min(n // 4, 100)
        rs_values = []
        ns = []

        for k in range(10, max_k, max(1, max_k // 10)):
            sub_len = n // k
            if sub_len < 4:
                break
            rs_list = []
            for i in range(k):
                sub = series[i * sub_len:(i + 1) * sub_len]
                mean = np.mean(sub)
                cumdev = np.cumsum(sub - mean)
                r = np.max(cumdev) - np.min(cumdev)
                s = np.std(sub, ddof=1)
                if s > 0:
                    rs_list.append(r / s)
            if rs_list:
                rs_values.append(np.mean(rs_list))
                ns.append(sub_len)

        if len(ns) < 3:
            return 0.5

        log_n = np.log(ns)
        log_rs = np.log(rs_values)
        hurst = float(np.polyfit(log_n, log_rs, 1)[0])
        return max(0.0, min(1.0, hurst))

    def active_pairs_list(self) -> list[dict[str, Any]]:
        return [a.to_dict() for a in self._active_pairs.values()]

    def pair_rankings(self, n: int = 20) -> list[dict[str, Any]]:
        ranked = sorted(
            self._pair_scores.values(),
            key=lambda s: s.composite_score,
            reverse=True,
        )
        return [s.to_dict() for s in ranked[:n]]

    def status(self) -> dict[str, Any]:
        return {
            "evaluated_pairs": len(self._pair_scores),
            "active_pairs": len([p for p in self._active_pairs.values() if p.status == "active"]),
            "max_pairs": self.max_pairs,
            "retired_pairs": len(self._retired_pairs),
            "rotation_events": len(self._rotation_history),
        }
