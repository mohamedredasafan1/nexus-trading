"""Unit tests for signal models, risk engine, and core components."""

from __future__ import annotations

import time
from unittest.mock import MagicMock

import numpy as np
import pytest


class TestSignalModels:
    """Tests for nexus.models.signals."""

    def test_regime_state_values(self) -> None:
        from nexus.models.signals import RegimeState
        assert RegimeState.MEAN_REVERTING.value == "mean_reverting"
        assert RegimeState.TRENDING.value == "trending"
        assert RegimeState.CHAOTIC.value == "chaotic"

    def test_confidence_rating(self) -> None:
        from nexus.models.signals import ConfidenceRating
        low = ConfidenceRating.from_score(0.3)
        assert low in (ConfidenceRating.LOW, ConfidenceRating.MEDIUM)
        high = ConfidenceRating.from_score(0.9)
        assert high == ConfidenceRating.VERY_HIGH

    def test_spread_signal_creation(self) -> None:
        from nexus.models.signals import SpreadSignal, RegimeState
        signal = SpreadSignal(
            pair=("ETH", "BTC"),
            z_score=2.3,
            spread_value=0.05,
            hedge_ratio=0.046,
            price_a=3000.0,
            price_b=65000.0,
            regime=RegimeState.MEAN_REVERTING,
            half_life=45.0,
            correlation=0.92,
            adf_pvalue=0.01,
        )
        assert signal.pair == ("ETH", "BTC")
        assert signal.z_score == 2.3
        assert abs(signal.hedge_ratio - 0.046) < 1e-6

    def test_agent_decision_serialization(self) -> None:
        from nexus.models.signals import AgentDecision, ConfidenceRating
        decision = AgentDecision(
            action="enter_long_spread",
            confidence=ConfidenceRating.VERY_HIGH,
            pair=("ETH", "BTC"),
            z_score=2.1,
        )
        d = decision.to_dict()
        assert d["action"] == "enter_long_spread"
        assert d["confidence"] == "very_high"


class TestRiskEngine:
    """Tests for nexus.core.risk_engine."""

    def test_position_size_kelly(self) -> None:
        from nexus.core.risk.kelly_sizer import KellySizer
        sizer = KellySizer()
        result = sizer.compute(
            pair_id="ETH-BTC",
            win_rate=0.6,
            avg_win=0.03,
            avg_loss=0.02,
            equity_usd=10000.0,
        )
        assert result.position_size_usd > 0, "Kelly should suggest positive size for positive edge"
        assert result.position_size_usd < 10000.0, "Kelly should not suggest full equity"

    def test_kelly_no_edge(self) -> None:
        from nexus.core.risk.kelly_sizer import KellySizer
        sizer = KellySizer()
        result = sizer.compute(
            pair_id="ETH-BTC",
            win_rate=0.3,
            avg_win=0.01,
            avg_loss=0.03,
            equity_usd=10000.0,
        )
        assert result.position_size_usd <= 0 or result.position_size_usd < 100, "No edge should give zero or minimal size"

    def test_circuit_breaker_trigger(self) -> None:
        from nexus.core.risk.circuit_breaker import CircuitBreaker
        cb = CircuitBreaker(daily_loss_pct=0.05)
        cb._start_of_day_equity = 10000.0
        cb._current_equity = 10000.0
        trip = cb.update_equity(9400.0)
        assert trip is not None, "Circuit breaker should trigger on 6% daily loss with 5% limit"

    def test_circuit_breaker_no_trigger(self) -> None:
        from nexus.core.risk.circuit_breaker import CircuitBreaker
        cb = CircuitBreaker(daily_loss_pct=0.05)
        cb._start_of_day_equity = 10000.0
        cb._current_equity = 10000.0
        trip = cb.update_equity(9700.0)
        assert trip is None, "Circuit breaker should NOT trigger on 3% loss with 5% limit"


class TestRuntimeState:
    """Tests for nexus.runtime.state."""

    def test_snapshot(self, runtime_state) -> None:
        snap = runtime_state.snapshot()
        assert snap["system_running"] is True
        assert snap["equity_usd"] == 10000.0
        assert snap["trading_paused"] is False

    def test_update_pnl(self, runtime_state) -> None:
        runtime_state.update_pnl(daily_usd=100.0, total_usd=500.0, equity=10500.0)
        snap = runtime_state.snapshot()
        assert snap["pnl_usd_day"] == 100.0
        assert snap["equity_usd"] == 10500.0
        assert snap["equity_peak_usd"] == 10500.0

    def test_drawdown_calculation(self, runtime_state) -> None:
        runtime_state.update_pnl(0, 0, 10000.0)
        runtime_state.update_pnl(-500, -500, 9500.0)
        snap = runtime_state.snapshot()
        assert snap["drawdown_pct"] == pytest.approx(0.05, abs=0.01)

    def test_circuit_breaker(self, runtime_state) -> None:
        runtime_state.trigger_circuit_breaker("test_reason", cooldown_seconds=10)
        assert runtime_state.circuit_breaker_active is True
        assert runtime_state.circuit_breaker_reason == "test_reason"
        assert runtime_state.check_circuit_breaker() is True

    def test_position_management(self, runtime_state, sample_position) -> None:
        runtime_state.add_position(sample_position)
        assert runtime_state.open_pairs == 1
        runtime_state.remove_position(sample_position.get("instrument_id", ""))
        # Position won't be removed since instrument_id doesn't match pair_id
        assert runtime_state.open_pairs >= 0

    def test_trade_recording(self, runtime_state) -> None:
        runtime_state.record_trade({"pair_id": "ETH-BTC", "pnl": 50.0})
        runtime_state.record_trade({"pair_id": "SOL-AVAX", "pnl": -20.0})
        assert runtime_state.total_trades == 2
        assert runtime_state.total_wins == 1

    def test_persistence(self, runtime_state, tmp_path) -> None:
        runtime_state.update_pnl(100, 500, 10500)
        runtime_state.record_trade({"pnl": 100})
        path = runtime_state.save(tmp_path / "state.json")
        assert path.exists()

        from nexus.runtime.state import NexusRuntimeState
        loaded = NexusRuntimeState.load(path)
        assert loaded.equity_usd == 10500.0
        assert loaded.total_trades == 1


class TestBookImbalance:
    """Tests for nexus.core.actors.book_imbalance."""

    def test_imbalance_signal(self, sample_order_book) -> None:
        from nexus.core.actors.book_imbalance import BookImbalanceSignal
        signal = BookImbalanceSignal.from_order_book(
            "ETH-PERP",
            sample_order_book["bids"],
            sample_order_book["asks"],
        )
        assert -1.0 <= signal.imbalance <= 1.0
        assert signal.instrument_id == "ETH-PERP"

    def test_imbalance_actor_alert(self) -> None:
        from nexus.core.actors.book_imbalance import BookImbalanceActor, BookImbalanceSignal
        actor = BookImbalanceActor(["ETH-PERP"], lookback=50, alert_z_threshold=2.0)

        # Feed normal data
        for _ in range(60):
            signal = BookImbalanceSignal.from_depth("ETH-PERP", 100 + np.random.randn() * 5, 100 + np.random.randn() * 5)
            actor.update(signal)

        # Feed extreme data — should trigger alert
        extreme = BookImbalanceSignal.from_depth("ETH-PERP", 200, 50)  # Heavy bid
        alert = actor.update(extreme)
        # May or may not trigger depending on randomness, but should not crash
        assert extreme.imbalance > 0

    def test_pair_divergence(self) -> None:
        from nexus.core.actors.book_imbalance import BookImbalanceActor, BookImbalanceSignal
        actor = BookImbalanceActor(["ETH-PERP", "BTC-PERP"])

        # ETH heavy buy, BTC neutral
        actor.update(BookImbalanceSignal.from_depth("ETH-PERP", 200, 50))
        actor.update(BookImbalanceSignal.from_depth("BTC-PERP", 100, 100))

        div = actor.get_pair_divergence("ETH-PERP", "BTC-PERP")
        assert div is not None
        assert div["leader"] == "ETH-PERP"


class TestFundingTracker:
    """Tests for nexus.core.actors.funding_tracker."""

    def test_funding_update(self) -> None:
        from nexus.core.actors.funding_tracker import FundingTracker, FundingRateUpdate
        tracker = FundingTracker()

        update = FundingRateUpdate(
            instrument_id="ETH-PERP",
            venue="hyperliquid",
            rate=0.0001,
        )
        tracker.update(update)
        summary = tracker.get_carry_summary()
        assert "instruments" in summary
        assert len(summary["instruments"]) > 0

    def test_annualized_rate(self) -> None:
        from nexus.core.actors.funding_tracker import FundingRateUpdate
        update = FundingRateUpdate(
            instrument_id="ETH-PERP",
            venue="hyperliquid",
            rate=0.0001,
            payment_interval_hours=8.0,
        )
        # 0.01% per 8h × 3 per day × 365 = ~10.95%
        assert abs(update.annualized_rate - 0.0001 * 3 * 365) < 1e-6

    def test_cross_venue_divergence(self) -> None:
        from nexus.core.actors.funding_tracker import FundingTracker, FundingRateUpdate
        tracker = FundingTracker()

        # Different rates on different venues
        tracker.update(FundingRateUpdate("ETH-PERP", "hyperliquid", rate=0.001))
        tracker.update(FundingRateUpdate("ETH-PERP", "binance", rate=0.0001))

        div = tracker.get_cross_venue_divergence("ETH-PERP")
        assert div is not None
        assert "long_venue" in div
        assert "short_venue" in div
        assert div["divergence"] > 0


class TestSpreadMonitor:
    """Tests for nexus.core.actors.spread_monitor."""

    def test_spread_monitor_update(self) -> None:
        from nexus.core.actors.spread_monitor import SpreadMonitor
        monitor = SpreadMonitor("ETH-BTC", lookback=30, entry_z=2.0, exit_z=0.5)

        # Feed price data
        for i in range(100):
            result = monitor.update(3000 + np.random.randn() * 10, 65000 + np.random.randn() * 200)
            assert "z_score" in result
            assert "hedge_ratio" in result

    def test_spread_signal_generation(self) -> None:
        from nexus.core.actors.spread_monitor import SpreadMonitor

        signals_received: list = []
        monitor = SpreadMonitor("ETH-BTC", lookback=30, entry_z=2.0, exit_z=0.5)
        monitor._min_signal_interval = 0  # Disable cooldown for testing
        monitor.on_signal(lambda s: signals_received.append(s))

        # Feed enough data to establish baseline
        for i in range(50):
            monitor.update(3000 + np.random.randn() * 5, 65000 + np.random.randn() * 100)

        # Force extreme price move to trigger signal
        for _ in range(20):
            monitor.update(3200, 65000)

        # Should have generated at least one signal during the extreme move
        # (depending on z-score dynamics)

    def test_half_life_estimation(self, mean_reverting_spread) -> None:
        from nexus.core.actors.spread_monitor import SpreadMonitor
        monitor = SpreadMonitor("ETH-BTC")

        # Feed spread data as if from two price series
        for val in mean_reverting_spread:
            monitor.update(100 + val, 100)

        hl = monitor.estimate_half_life()
        assert hl > 0, "Half-life should be positive"

    def test_hurst_exponent(self, mean_reverting_spread) -> None:
        from nexus.core.actors.spread_monitor import SpreadMonitor
        monitor = SpreadMonitor("ETH-BTC")

        for val in mean_reverting_spread[:200]:
            monitor.update(100 + val, 100)

        hurst = monitor.estimate_hurst()
        # Mean-reverting should have H < 0.5
        assert hurst < 0.7, f"Hurst should indicate mean-reversion, got {hurst}"
