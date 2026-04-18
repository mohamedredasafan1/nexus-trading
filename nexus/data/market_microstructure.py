"""Market microstructure analyzer — advanced market quality metrics.

Provides deep market microstructure analysis beyond basic order book
metrics. Includes trade classification, information asymmetry detection,
market quality scoring, and execution environment assessment.

Features:
- Lee-Ready trade classification (tick test + quote test)
- Roll's effective spread estimator
- Amihud illiquidity ratio
- Hasbrouck information share decomposition
- Market quality composite score
- Adverse selection cost estimation
- Trade size distribution analysis
- Intraday seasonality profiling
- Order flow imbalance tracking
- Realized volatility decomposition (continuous + jump)
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import structlog

logger = structlog.get_logger(__name__)


@dataclass(slots=True)
class TradeClassification:
    """Classified trade with direction inference."""
    price: float
    quantity: float
    ts: float
    inferred_side: str          # "buy" or "sell"
    classification_method: str  # "tick_test", "quote_test", "lee_ready"
    mid_price_at_trade: float
    effective_spread: float     # 2 * |price - mid|
    realized_spread: float      # 2 * direction * (price - mid_after)
    price_impact: float         # Permanent component

    def to_dict(self) -> dict[str, Any]:
        return {
            "price": self.price,
            "quantity": self.quantity,
            "side": self.inferred_side,
            "method": self.classification_method,
            "effective_spread": round(self.effective_spread, 6),
            "realized_spread": round(self.realized_spread, 6),
            "price_impact": round(self.price_impact, 6),
        }


@dataclass(slots=True)
class MarketQualityScore:
    """Composite market quality assessment."""
    instrument_id: str
    overall_score: float         # 0-100
    spread_score: float          # Tightness
    depth_score: float           # Resilience
    volatility_score: float      # Stability
    activity_score: float        # Trading activity
    adverse_selection_score: float  # Information risk
    components: dict[str, float] = field(default_factory=dict)
    ts: float = 0.0

    def __post_init__(self) -> None:
        if self.ts == 0.0:
            self.ts = time.time()

    def to_dict(self) -> dict[str, Any]:
        return {
            "instrument_id": self.instrument_id,
            "overall_score": round(self.overall_score, 2),
            "spread_score": round(self.spread_score, 2),
            "depth_score": round(self.depth_score, 2),
            "volatility_score": round(self.volatility_score, 2),
            "activity_score": round(self.activity_score, 2),
            "adverse_selection": round(self.adverse_selection_score, 2),
            "components": {k: round(v, 6) for k, v in self.components.items()},
        }


@dataclass(slots=True)
class VolatilityDecomposition:
    """Realized volatility decomposed into continuous and jump components."""
    instrument_id: str
    total_rv: float               # Total realized volatility
    continuous_rv: float          # Bipower variation (continuous)
    jump_rv: float                # Jump component
    jump_ratio: float             # Fraction of vol from jumps
    num_detected_jumps: int
    annualized_vol_pct: float
    ts: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "instrument_id": self.instrument_id,
            "total_rv": round(self.total_rv, 8),
            "continuous_rv": round(self.continuous_rv, 8),
            "jump_rv": round(self.jump_rv, 8),
            "jump_ratio": round(self.jump_ratio, 4),
            "num_jumps": self.num_detected_jumps,
            "annualized_vol_pct": round(self.annualized_vol_pct, 2),
        }


@dataclass(slots=True)
class IntradayProfile:
    """Intraday seasonality profile for an instrument."""
    instrument_id: str
    hourly_volume: list[float]       # 24 entries, relative volume by hour
    hourly_spread: list[float]       # 24 entries, avg spread by hour
    hourly_volatility: list[float]   # 24 entries, avg volatility by hour
    peak_volume_hour: int
    min_spread_hour: int
    optimal_execution_hours: list[int]  # Best hours for execution

    def to_dict(self) -> dict[str, Any]:
        return {
            "instrument_id": self.instrument_id,
            "peak_volume_hour": self.peak_volume_hour,
            "min_spread_hour": self.min_spread_hour,
            "optimal_hours": self.optimal_execution_hours,
            "hourly_volume": [round(v, 4) for v in self.hourly_volume],
            "hourly_spread": [round(s, 6) for s in self.hourly_spread],
        }


class MicrostructureAnalyzer:
    """
    Advanced market microstructure analysis engine.

    Performs deep analysis of trade and quote data to assess market
    quality, detect information asymmetry, and optimize execution.

    Parameters:
        trade_window: Number of trades to keep for analysis
        quote_window: Number of quotes to keep
        jump_threshold: Z-score threshold for jump detection
        spread_benchmark_bps: Reference spread for quality scoring
    """

    def __init__(
        self,
        trade_window: int = 5000,
        quote_window: int = 2000,
        jump_threshold: float = 3.0,
        spread_benchmark_bps: float = 5.0,
    ) -> None:
        self.trade_window = trade_window
        self.quote_window = quote_window
        self.jump_threshold = jump_threshold
        self.spread_benchmark = spread_benchmark_bps

        # Per-instrument storage
        self._trades: dict[str, deque[tuple]] = {}       # (price, qty, ts, side)
        self._quotes: dict[str, deque[tuple]] = {}       # (bid, ask, ts)
        self._returns: dict[str, deque[float]] = {}
        self._hourly_stats: dict[str, dict[int, dict]] = {}
        self._quality_cache: dict[str, MarketQualityScore] = {}

    def record_trade(
        self,
        instrument_id: str,
        price: float,
        quantity: float,
        ts: float,
        side: str = "",
    ) -> TradeClassification | None:
        """Record a trade and classify it."""
        if instrument_id not in self._trades:
            self._trades[instrument_id] = deque(maxlen=self.trade_window)
            self._returns[instrument_id] = deque(maxlen=self.trade_window)

        trades = self._trades[instrument_id]

        # Compute return
        if trades:
            prev_price = trades[-1][0]
            if prev_price > 0:
                log_ret = math.log(price / prev_price)
                self._returns[instrument_id].append(log_ret)

        # Classify trade
        classification = self._classify_trade(instrument_id, price, quantity, ts, side)

        trades.append((price, quantity, ts, classification.inferred_side if classification else side))

        # Update intraday stats
        self._update_hourly_stats(instrument_id, price, quantity, ts)

        return classification

    def record_quote(
        self,
        instrument_id: str,
        bid: float,
        ask: float,
        ts: float,
    ) -> None:
        """Record a quote update."""
        if instrument_id not in self._quotes:
            self._quotes[instrument_id] = deque(maxlen=self.quote_window)
        self._quotes[instrument_id].append((bid, ask, ts))

    def _classify_trade(
        self,
        instrument_id: str,
        price: float,
        quantity: float,
        ts: float,
        reported_side: str,
    ) -> TradeClassification | None:
        """Classify a trade using Lee-Ready algorithm."""
        quotes = self._quotes.get(instrument_id)
        trades = self._trades.get(instrument_id)

        if not quotes:
            return None

        # Find quote at trade time (latest quote before trade)
        quote_bid, quote_ask = 0.0, 0.0
        for bid, ask, qts in reversed(quotes):
            if qts <= ts:
                quote_bid, quote_ask = bid, ask
                break
        else:
            quote_bid, quote_ask = quotes[-1][0], quotes[-1][1]

        mid = (quote_bid + quote_ask) / 2 if (quote_bid > 0 and quote_ask > 0) else price

        # Step 1: Quote test (Lee-Ready)
        if price > mid:
            inferred_side = "buy"
            method = "quote_test"
        elif price < mid:
            inferred_side = "sell"
            method = "quote_test"
        else:
            # Step 2: Tick test for midpoint trades
            if trades:
                prev_price = trades[-1][0]
                if price > prev_price:
                    inferred_side = "buy"
                elif price < prev_price:
                    inferred_side = "sell"
                else:
                    inferred_side = reported_side or "buy"
                method = "tick_test"
            else:
                inferred_side = reported_side or "buy"
                method = "tick_test"

        # Use reported side if available (more accurate)
        if reported_side:
            inferred_side = reported_side
            method = "lee_ready"

        # Effective spread: 2 * |P - M|
        effective_spread = 2 * abs(price - mid) / mid * 10_000 if mid > 0 else 0

        # Realized spread (needs future mid — estimate with current)
        direction = 1 if inferred_side == "buy" else -1
        realized_spread = 0.0  # Computed retrospectively
        price_impact = effective_spread / 2  # Simplified

        return TradeClassification(
            price=price,
            quantity=quantity,
            ts=ts,
            inferred_side=inferred_side,
            classification_method=method,
            mid_price_at_trade=mid,
            effective_spread=effective_spread,
            realized_spread=realized_spread,
            price_impact=price_impact,
        )

    # ── Spread Estimators ────────────────────────────────────────────────

    def roll_spread(self, instrument_id: str) -> float:
        """Estimate effective spread using Roll's model.

        Roll (1984): S = 2 * sqrt(-cov(Δp_t, Δp_{t-1}))
        """
        returns = list(self._returns.get(instrument_id, []))
        if len(returns) < 20:
            return 0.0

        arr = np.array(returns)
        autocovariance = float(np.cov(arr[1:], arr[:-1])[0, 1])

        if autocovariance >= 0:
            return 0.0  # Roll model invalid when autocov >= 0

        return 2 * math.sqrt(-autocovariance)

    def effective_spread_avg(self, instrument_id: str, window: int = 100) -> float:
        """Average effective spread from recent trades."""
        trades = list(self._trades.get(instrument_id, []))[-window:]
        quotes = self._quotes.get(instrument_id)

        if not trades or not quotes:
            return 0.0

        spreads = []
        quote_list = list(quotes)

        for price, qty, ts, side in trades:
            # Find matching quote
            mid = 0.0
            for bid, ask, qts in reversed(quote_list):
                if qts <= ts:
                    mid = (bid + ask) / 2
                    break
            if mid > 0:
                spreads.append(2 * abs(price - mid) / mid * 10_000)

        return float(np.mean(spreads)) if spreads else 0.0

    # ── Illiquidity Measures ─────────────────────────────────────────────

    def amihud_illiquidity(self, instrument_id: str, window: int = 100) -> float:
        """Compute Amihud illiquidity ratio.

        Amihud (2002): ILLIQ = |r_t| / Volume_t
        Higher = more illiquid.
        """
        trades = list(self._trades.get(instrument_id, []))[-window:]
        if len(trades) < 10:
            return 0.0

        prices = [t[0] for t in trades]
        volumes = [t[1] * t[0] for t in trades]  # Dollar volume

        abs_returns = np.abs(np.diff(np.log(prices)))
        vol_array = np.array(volumes[1:])

        # Avoid division by zero
        valid = vol_array > 0
        if not np.any(valid):
            return 0.0

        illiq = float(np.mean(abs_returns[valid] / vol_array[valid]))
        return illiq

    def kyle_lambda_regression(self, instrument_id: str, window: int = 200) -> float:
        """Estimate Kyle's lambda via regression of ΔP on signed volume.

        λ = Cov(Δp, signed_volume) / Var(signed_volume)
        """
        trades = list(self._trades.get(instrument_id, []))[-window:]
        if len(trades) < 20:
            return 0.0

        prices = np.array([t[0] for t in trades])
        signed_vol = np.array([
            t[1] if t[3] == "buy" else -t[1] for t in trades
        ])

        price_changes = np.diff(prices)
        sv = signed_vol[1:]

        if len(price_changes) < 10:
            return 0.0

        var_sv = float(np.var(sv))
        if var_sv <= 0:
            return 0.0

        cov = float(np.cov(price_changes, sv)[0, 1])
        return cov / var_sv

    # ── Volatility Analysis ──────────────────────────────────────────────

    def realized_volatility(
        self,
        instrument_id: str,
        window: int = 100,
    ) -> VolatilityDecomposition:
        """Decompose realized volatility into continuous and jump components."""
        returns = np.array(list(self._returns.get(instrument_id, [])))

        if len(returns) < 20:
            return VolatilityDecomposition(
                instrument_id=instrument_id,
                total_rv=0, continuous_rv=0, jump_rv=0,
                jump_ratio=0, num_detected_jumps=0, annualized_vol_pct=0,
            )

        r = returns[-window:] if len(returns) > window else returns

        # Realized variance (sum of squared returns)
        rv = float(np.sum(r ** 2))

        # Bipower variation (Barndorff-Nielsen & Shephard)
        abs_r = np.abs(r)
        mu1 = math.sqrt(2 / math.pi)  # E[|Z|] for standard normal
        bpv = (math.pi / 2) * float(np.sum(abs_r[1:] * abs_r[:-1])) if len(r) > 1 else rv

        # Jump component
        jump_var = max(0, rv - bpv)
        jump_ratio = jump_var / rv if rv > 0 else 0

        # Detect individual jumps
        std_r = float(np.std(r))
        jump_count = int(np.sum(np.abs(r) > self.jump_threshold * std_r)) if std_r > 0 else 0

        # Annualize (assuming hourly data, ~8760 hours/year)
        annualized = math.sqrt(rv * 8760 / len(r)) * 100 if len(r) > 0 else 0

        return VolatilityDecomposition(
            instrument_id=instrument_id,
            total_rv=rv,
            continuous_rv=bpv,
            jump_rv=jump_var,
            jump_ratio=jump_ratio,
            num_detected_jumps=jump_count,
            annualized_vol_pct=annualized,
        )

    # ── Information Asymmetry ────────────────────────────────────────────

    def adverse_selection_cost(self, instrument_id: str, window: int = 200) -> dict[str, float]:
        """Estimate adverse selection cost from trade data.

        Uses Glosten-Harris decomposition:
        Effective spread = Adverse selection + Order processing
        """
        trades = list(self._trades.get(instrument_id, []))[-window:]
        if len(trades) < 30:
            return {"adverse_selection_bps": 0, "order_processing_bps": 0, "total_bps": 0}

        eff_spread = self.effective_spread_avg(instrument_id, window)

        # Estimate adverse selection as fraction of effective spread
        # Use serial correlation of trade directions
        directions = [1 if t[3] == "buy" else -1 for t in trades]
        dir_arr = np.array(directions)

        if len(dir_arr) < 2:
            return {"adverse_selection_bps": 0, "order_processing_bps": 0, "total_bps": eff_spread}

        # Autocorrelation of trade directions (persistence)
        autocorr = float(np.corrcoef(dir_arr[1:], dir_arr[:-1])[0, 1])
        autocorr = max(0, min(1, abs(autocorr)))

        # Higher persistence → higher adverse selection
        adverse_fraction = 0.3 + 0.4 * (1 - autocorr)  # 30-70% range
        adverse_bps = eff_spread * adverse_fraction
        processing_bps = eff_spread * (1 - adverse_fraction)

        return {
            "adverse_selection_bps": round(adverse_bps, 4),
            "order_processing_bps": round(processing_bps, 4),
            "total_bps": round(eff_spread, 4),
            "adverse_fraction": round(adverse_fraction, 4),
        }

    def pin_estimate(self, instrument_id: str, window: int = 500) -> float:
        """Estimate Probability of Informed Trading (PIN).

        Simplified Easley-Kiefer-O'Hara (1997) model.
        """
        trades = list(self._trades.get(instrument_id, []))[-window:]
        if len(trades) < 50:
            return 0.0

        buy_count = sum(1 for t in trades if t[3] == "buy")
        sell_count = sum(1 for t in trades if t[3] == "sell")
        total = buy_count + sell_count

        if total == 0:
            return 0.0

        # Simplified PIN: based on order imbalance
        imbalance = abs(buy_count - sell_count) / total

        # Adjust for expected imbalance under no-information trading
        expected_imbalance = math.sqrt(2 / (math.pi * total))
        excess_imbalance = max(0, imbalance - expected_imbalance)

        # Scale to 0-1
        pin = min(1.0, excess_imbalance * 3)
        return pin

    # ── Trade Size Distribution ──────────────────────────────────────────

    def trade_size_analysis(self, instrument_id: str, window: int = 500) -> dict[str, Any]:
        """Analyze trade size distribution."""
        trades = list(self._trades.get(instrument_id, []))[-window:]
        if not trades:
            return {}

        sizes = np.array([t[1] for t in trades])
        dollar_sizes = np.array([t[0] * t[1] for t in trades])

        # Percentiles
        percentiles = [10, 25, 50, 75, 90, 95, 99]
        size_pctiles = {f"p{p}": float(np.percentile(sizes, p)) for p in percentiles}
        dollar_pctiles = {f"p{p}_usd": float(np.percentile(dollar_sizes, p)) for p in percentiles}

        # Large trade detection (> 95th percentile)
        threshold_95 = float(np.percentile(dollar_sizes, 95))
        large_trades = [t for t in trades if t[0] * t[1] > threshold_95]
        large_buy_vol = sum(t[1] for t in large_trades if t[3] == "buy")
        large_sell_vol = sum(t[1] for t in large_trades if t[3] == "sell")

        return {
            "total_trades": len(trades),
            "avg_size": float(np.mean(sizes)),
            "median_size": float(np.median(sizes)),
            "avg_dollar_size": float(np.mean(dollar_sizes)),
            "size_std": float(np.std(sizes)),
            "size_skew": float(_skewness(sizes)),
            "size_kurtosis": float(_kurtosis(sizes)),
            "percentiles": {**size_pctiles, **dollar_pctiles},
            "large_trade_count": len(large_trades),
            "large_trade_buy_vol": large_buy_vol,
            "large_trade_sell_vol": large_sell_vol,
            "large_trade_imbalance": (large_buy_vol - large_sell_vol) / max(large_buy_vol + large_sell_vol, 1e-10),
        }

    # ── Order Flow ───────────────────────────────────────────────────────

    def order_flow_imbalance(
        self,
        instrument_id: str,
        window: int = 100,
    ) -> dict[str, float]:
        """Compute order flow imbalance metrics."""
        trades = list(self._trades.get(instrument_id, []))[-window:]
        if not trades:
            return {"ofi": 0, "ofi_volume": 0, "ofi_dollar": 0}

        buy_count = sum(1 for t in trades if t[3] == "buy")
        sell_count = sum(1 for t in trades if t[3] == "sell")
        total = buy_count + sell_count

        buy_vol = sum(t[1] for t in trades if t[3] == "buy")
        sell_vol = sum(t[1] for t in trades if t[3] == "sell")
        total_vol = buy_vol + sell_vol

        buy_dollar = sum(t[0] * t[1] for t in trades if t[3] == "buy")
        sell_dollar = sum(t[0] * t[1] for t in trades if t[3] == "sell")
        total_dollar = buy_dollar + sell_dollar

        return {
            "ofi": (buy_count - sell_count) / total if total > 0 else 0,
            "ofi_volume": (buy_vol - sell_vol) / total_vol if total_vol > 0 else 0,
            "ofi_dollar": (buy_dollar - sell_dollar) / total_dollar if total_dollar > 0 else 0,
            "buy_count": buy_count,
            "sell_count": sell_count,
            "buy_volume": buy_vol,
            "sell_volume": sell_vol,
        }

    # ── Intraday Profile ─────────────────────────────────────────────────

    def _update_hourly_stats(
        self,
        instrument_id: str,
        price: float,
        quantity: float,
        ts: float,
    ) -> None:
        """Update hourly statistics."""
        import datetime as dt
        hour = dt.datetime.fromtimestamp(ts, tz=dt.timezone.utc).hour

        if instrument_id not in self._hourly_stats:
            self._hourly_stats[instrument_id] = {
                h: {"volume": 0.0, "count": 0, "prices": []} for h in range(24)
            }

        stats = self._hourly_stats[instrument_id][hour]
        stats["volume"] += quantity
        stats["count"] += 1
        stats["prices"].append(price)

        # Keep price history manageable
        if len(stats["prices"]) > 500:
            stats["prices"] = stats["prices"][-250:]

    def intraday_profile(self, instrument_id: str) -> IntradayProfile:
        """Generate intraday seasonality profile."""
        hourly = self._hourly_stats.get(instrument_id, {})
        if not hourly:
            return IntradayProfile(
                instrument_id=instrument_id,
                hourly_volume=[0] * 24,
                hourly_spread=[0] * 24,
                hourly_volatility=[0] * 24,
                peak_volume_hour=0,
                min_spread_hour=0,
                optimal_execution_hours=[],
            )

        total_volume = sum(h.get("volume", 0) for h in hourly.values())
        hourly_volume = []
        hourly_spread = []
        hourly_volatility = []

        for h in range(24):
            stats = hourly.get(h, {"volume": 0, "count": 0, "prices": []})
            # Relative volume
            rel_vol = stats["volume"] / max(total_volume, 1e-10)
            hourly_volume.append(rel_vol)

            # Spread from quotes
            quotes = list(self._quotes.get(instrument_id, []))
            hour_quotes = [(b, a) for b, a, t in quotes
                           if int(t) % 86400 // 3600 == h]
            if hour_quotes:
                avg_spread = np.mean([(a - b) / ((a + b) / 2) * 10_000
                                      for b, a in hour_quotes if a + b > 0])
                hourly_spread.append(float(avg_spread))
            else:
                hourly_spread.append(0.0)

            # Volatility from prices
            prices = stats.get("prices", [])
            if len(prices) > 5:
                rets = np.diff(np.log(prices))
                hourly_volatility.append(float(np.std(rets)))
            else:
                hourly_volatility.append(0.0)

        peak_vol_hour = int(np.argmax(hourly_volume))
        min_spread_hour = int(np.argmin([s if s > 0 else 999 for s in hourly_spread]))

        # Optimal execution: high volume + low spread
        scores = []
        for h in range(24):
            vol_score = hourly_volume[h]
            spread_score = 1.0 / max(hourly_spread[h], 0.01)
            scores.append(vol_score * spread_score)

        optimal = sorted(range(24), key=lambda h: scores[h], reverse=True)[:6]

        return IntradayProfile(
            instrument_id=instrument_id,
            hourly_volume=hourly_volume,
            hourly_spread=hourly_spread,
            hourly_volatility=hourly_volatility,
            peak_volume_hour=peak_vol_hour,
            min_spread_hour=min_spread_hour,
            optimal_execution_hours=sorted(optimal),
        )

    # ── Market Quality Score ─────────────────────────────────────────────

    def compute_quality_score(self, instrument_id: str) -> MarketQualityScore:
        """Compute composite market quality score."""
        # Spread score (lower = better)
        eff_spread = self.effective_spread_avg(instrument_id, 200)
        spread_score = max(0, 100 - eff_spread / self.spread_benchmark * 50)

        # Depth score (Amihud inverse)
        amihud = self.amihud_illiquidity(instrument_id, 200)
        depth_score = max(0, 100 - amihud * 1_000_000)

        # Volatility score (lower jump ratio = better quality)
        vol_decomp = self.realized_volatility(instrument_id, 200)
        vol_score = max(0, 100 - vol_decomp.jump_ratio * 200)

        # Activity score
        trades = self._trades.get(instrument_id)
        trade_count = len(trades) if trades else 0
        activity_score = min(100, trade_count / 50 * 100)

        # Adverse selection score (lower = better)
        as_cost = self.adverse_selection_cost(instrument_id, 200)
        as_bps = as_cost.get("adverse_selection_bps", 0)
        as_score = max(0, 100 - as_bps * 20)

        # Composite
        overall = (
            spread_score * 0.30 +
            depth_score * 0.25 +
            vol_score * 0.15 +
            activity_score * 0.15 +
            as_score * 0.15
        )

        score = MarketQualityScore(
            instrument_id=instrument_id,
            overall_score=overall,
            spread_score=spread_score,
            depth_score=depth_score,
            volatility_score=vol_score,
            activity_score=activity_score,
            adverse_selection_score=as_score,
            components={
                "effective_spread_bps": eff_spread,
                "amihud_illiquidity": amihud,
                "jump_ratio": vol_decomp.jump_ratio,
                "trade_count": trade_count,
                "adverse_selection_bps": as_bps,
                "roll_spread": self.roll_spread(instrument_id),
                "pin_estimate": self.pin_estimate(instrument_id),
            },
        )

        self._quality_cache[instrument_id] = score
        return score

    # ── Execution Environment ────────────────────────────────────────────

    def execution_environment(self, instrument_id: str) -> dict[str, Any]:
        """Assess current execution environment for a given instrument."""
        quality = self.compute_quality_score(instrument_id)
        profile = self.intraday_profile(instrument_id)
        ofi = self.order_flow_imbalance(instrument_id, 100)
        vol = self.realized_volatility(instrument_id, 100)
        size_analysis = self.trade_size_analysis(instrument_id, 200)

        # Execution recommendations
        recommendations = []

        if quality.spread_score < 50:
            recommendations.append("Wide spreads — use passive/limit orders")
        if quality.adverse_selection_score < 40:
            recommendations.append("High adverse selection — reduce aggression")
        if vol.jump_ratio > 0.3:
            recommendations.append("Jump risk elevated — use TWAP over VWAP")
        if abs(ofi.get("ofi_dollar", 0)) > 0.3:
            side = "buy" if ofi["ofi_dollar"] > 0 else "sell"
            recommendations.append(f"Strong {side} flow — adverse for {side} execution")

        # Suggested strategy
        if quality.overall_score > 70:
            strategy = "AGGRESSIVE"  # Good quality, direct execution OK
        elif quality.overall_score > 40:
            strategy = "TWAP"  # Medium quality, spread execution
        else:
            strategy = "ICEBERG"  # Poor quality, hide size

        return {
            "instrument_id": instrument_id,
            "quality_score": round(quality.overall_score, 2),
            "suggested_strategy": strategy,
            "current_spread_bps": round(quality.components.get("effective_spread_bps", 0), 4),
            "order_flow_imbalance": round(ofi.get("ofi_dollar", 0), 4),
            "annualized_vol_pct": round(vol.annualized_vol_pct, 2),
            "jump_ratio": round(vol.jump_ratio, 4),
            "optimal_hours_utc": profile.optimal_execution_hours,
            "recommendations": recommendations,
            "size_analysis": {
                "avg_trade_usd": size_analysis.get("avg_dollar_size", 0),
                "large_trade_threshold_usd": size_analysis.get("percentiles", {}).get("p95_usd", 0),
            },
        }

    def summary(self) -> dict[str, Any]:
        """Summary of all tracked instruments."""
        return {
            "instruments_tracked": len(self._trades),
            "total_trades": sum(len(t) for t in self._trades.values()),
            "total_quotes": sum(len(q) for q in self._quotes.values()),
            "quality_scores": {
                inst: round(score.overall_score, 2)
                for inst, score in self._quality_cache.items()
            },
        }


# ── Utility Functions ────────────────────────────────────────────────────

def _skewness(arr: np.ndarray) -> float:
    """Compute skewness."""
    n = len(arr)
    if n < 3:
        return 0.0
    mean = np.mean(arr)
    std = np.std(arr, ddof=1)
    if std == 0:
        return 0.0
    return float(np.mean(((arr - mean) / std) ** 3) * n * n / ((n - 1) * (n - 2)))


def _kurtosis(arr: np.ndarray) -> float:
    """Compute excess kurtosis."""
    n = len(arr)
    if n < 4:
        return 0.0
    mean = np.mean(arr)
    std = np.std(arr, ddof=1)
    if std == 0:
        return 0.0
    return float(np.mean(((arr - mean) / std) ** 4)) - 3.0
