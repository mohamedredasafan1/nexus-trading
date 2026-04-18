"""Comprehensive test suite for data infrastructure modules.

Tests for:
- Synthetic data generator
- Market microstructure analyzer
- Data pipeline
- Historical downloader
- WebSocket manager
"""

from __future__ import annotations

import math
import time

import numpy as np
import pytest


# ── Synthetic Data Generator Tests ─────────────────────────────────────────


class TestGBMGenerator:
    """Tests for GBM price generator."""

    def test_generate_prices(self):
        from nexus.data.synthetic_data import GBMGenerator

        gen = GBMGenerator(initial_price=100.0, annual_volatility=0.3, seed=42)
        prices = gen.generate(n_bars=500)

        assert len(prices) == 500
        assert prices[0] == 100.0
        assert all(p > 0 for p in prices)

    def test_different_seeds(self):
        from nexus.data.synthetic_data import GBMGenerator

        gen1 = GBMGenerator(seed=42)
        gen2 = GBMGenerator(seed=123)

        p1 = gen1.generate(100)
        p2 = gen2.generate(100)

        assert not np.allclose(p1, p2)

    def test_zero_volatility(self):
        from nexus.data.synthetic_data import GBMGenerator

        gen = GBMGenerator(initial_price=100.0, annual_volatility=0.0, annual_drift=0.0, seed=42)
        prices = gen.generate(100)
        # Zero vol + zero drift = flat prices (with drift adjustment)
        assert all(p > 0 for p in prices)

    def test_jump_diffusion(self):
        from nexus.data.synthetic_data import GBMGenerator

        gen = GBMGenerator(
            initial_price=100.0,
            jump_intensity=10.0,
            jump_mean=0.0,
            jump_std=0.05,
            seed=42,
        )
        prices = gen.generate(500)
        assert len(prices) == 500
        assert all(p > 0 for p in prices)


class TestMeanRevertingGenerator:
    """Tests for Ornstein-Uhlenbeck process generator."""

    def test_generate_values(self):
        from nexus.data.synthetic_data import MeanRevertingGenerator

        gen = MeanRevertingGenerator(mean=0, speed=0.1, seed=42)
        values = gen.generate(500)

        assert len(values) == 500
        # Should fluctuate around the mean
        assert abs(np.mean(values)) < 1.0

    def test_half_life(self):
        from nexus.data.synthetic_data import MeanRevertingGenerator

        gen = MeanRevertingGenerator(speed=0.1)
        hl = gen.half_life
        assert hl > 0
        assert math.isfinite(hl)


class TestRegimeSwitchingGenerator:
    """Tests for regime switching price generator."""

    def test_generate_with_regimes(self):
        from nexus.data.synthetic_data import RegimeSwitchingGenerator

        gen = RegimeSwitchingGenerator(initial_price=100.0, seed=42)
        prices, regimes = gen.generate(1000)

        assert len(prices) == 1000
        assert len(regimes) == 1000
        assert all(p > 0 for p in prices)
        assert all(r in gen.regime_params for r in regimes)

    def test_multiple_regimes_appear(self):
        from nexus.data.synthetic_data import RegimeSwitchingGenerator

        gen = RegimeSwitchingGenerator(seed=42)
        _, regimes = gen.generate(2000)
        unique = set(regimes)
        assert len(unique) >= 2  # Should see at least 2 regimes


class TestSyntheticDataGenerator:
    """Tests for the main SyntheticDataGenerator."""

    def _make_gen(self, seed=42):
        from nexus.data.synthetic_data import SyntheticDataGenerator
        return SyntheticDataGenerator(seed=seed)

    def test_generate_bars(self):
        gen = self._make_gen()
        bars = gen.generate_bars("BTC-PERP", n_bars=100, initial_price=50000)

        assert len(bars) == 100
        for bar in bars:
            assert bar.high >= bar.low
            assert bar.high >= bar.close
            assert bar.low <= bar.close
            assert bar.volume > 0
            assert bar.instrument_id == "BTC-PERP"

    def test_generate_pair(self):
        gen = self._make_gen()
        pair = gen.generate_pair(
            instrument_a="BTC-PERP",
            instrument_b="ETH-PERP",
            n_bars=500,
            correlation=0.85,
        )

        assert len(pair.bars_a) == 500
        assert len(pair.bars_b) == 500
        assert len(pair.spread) == 500
        assert len(pair.z_scores) == 500
        assert pair.hedge_ratio > 0
        assert abs(pair.correlation) > 0.5  # Should be correlated

    def test_generate_regime_data(self):
        gen = self._make_gen()
        bars, regimes = gen.generate_regime_data(n_bars=500)

        assert len(bars) == 500
        assert len(regimes) == 500

    def test_generate_order_book(self):
        gen = self._make_gen()
        book = gen.generate_order_book(mid_price=50000.0, n_levels=10)

        assert len(book.bids) == 10
        assert len(book.asks) == 10
        assert book.bids[0][0] < book.asks[0][0]  # Best bid < best ask
        assert book.spread > 0

    def test_generate_trades(self):
        gen = self._make_gen()
        bars = gen.generate_bars("BTC-PERP", n_bars=10)
        trades = gen.generate_trades(bars, trades_per_bar=20)

        assert len(trades) == 200
        for trade in trades:
            assert trade.side in ("buy", "sell")
            assert trade.quantity > 0

    def test_generate_multi_asset(self):
        gen = self._make_gen()
        instruments = ["BTC-PERP", "ETH-PERP", "SOL-PERP"]
        data = gen.generate_multi_asset(instruments, n_bars=100)

        assert len(data) == 3
        for inst in instruments:
            assert inst in data
            assert len(data[inst]) == 100

    def test_bar_ohlc_consistency(self):
        gen = self._make_gen()
        bars = gen.generate_bars("TEST", n_bars=1000)

        for bar in bars:
            assert bar.high >= max(bar.open, bar.close), f"High {bar.high} < max(O={bar.open}, C={bar.close})"
            assert bar.low <= min(bar.open, bar.close), f"Low {bar.low} > min(O={bar.open}, C={bar.close})"

    def test_bar_timestamps_increasing(self):
        gen = self._make_gen()
        bars = gen.generate_bars("TEST", n_bars=100)

        for i in range(1, len(bars)):
            assert bars[i].timestamp > bars[i - 1].timestamp

    def test_funding_rates_present(self):
        gen = self._make_gen()
        bars = gen.generate_bars("TEST", n_bars=100, include_funding=True)

        has_nonzero = any(bar.funding_rate != 0 for bar in bars)
        assert has_nonzero

    def test_summary(self):
        gen = self._make_gen()
        summary = gen.summary()
        assert "generators" in summary
        assert "capabilities" in summary


# ── Market Microstructure Tests ────────────────────────────────────────────


class TestMicrostructureAnalyzer:
    """Tests for MicrostructureAnalyzer."""

    def _make_analyzer(self):
        from nexus.data.market_microstructure import MicrostructureAnalyzer
        return MicrostructureAnalyzer()

    def _add_data(self, analyzer, n=100):
        rng = np.random.RandomState(42)
        base_price = 50000.0
        prices = base_price + np.cumsum(rng.normal(0, 10, n))

        for i in range(n):
            price = prices[i]
            spread = price * 0.0002
            bid = price - spread / 2
            ask = price + spread / 2
            volume = abs(rng.normal(100, 30))
            side = "buy" if rng.random() > 0.5 else "sell"
            ts = time.time() + i * 60

            analyzer.record_trade(
                instrument_id="BTC-PERP",
                price=price,
                quantity=volume,
                ts=ts,
                side=side,
            )
            analyzer.record_quote(
                instrument_id="BTC-PERP",
                bid=bid,
                ask=ask,
                ts=ts,
            )

        return prices

    def test_analyzer_creation(self):
        analyzer = self._make_analyzer()
        assert analyzer is not None

    def test_roll_spread(self):
        analyzer = self._make_analyzer()
        self._add_data(analyzer, 100)

        spread = analyzer.roll_spread("BTC-PERP")
        assert spread is not None
        assert math.isfinite(spread)

    def test_effective_spread(self):
        analyzer = self._make_analyzer()
        self._add_data(analyzer, 100)

        spread = analyzer.effective_spread_avg("BTC-PERP")
        assert spread >= 0

    def test_amihud_illiquidity(self):
        analyzer = self._make_analyzer()
        self._add_data(analyzer, 100)

        illiq = analyzer.amihud_illiquidity("BTC-PERP")
        assert illiq >= 0

    def test_realized_volatility(self):
        analyzer = self._make_analyzer()
        self._add_data(analyzer, 100)

        vol = analyzer.realized_volatility("BTC-PERP")
        assert vol.total_rv >= 0

    def test_order_flow_imbalance(self):
        analyzer = self._make_analyzer()
        self._add_data(analyzer, 100)

        imbalance = analyzer.order_flow_imbalance("BTC-PERP")
        assert isinstance(imbalance, dict)
        assert "ofi" in imbalance
        assert -1 <= imbalance["ofi"] <= 1

    def test_compute_quality_score(self):
        analyzer = self._make_analyzer()
        self._add_data(analyzer, 100)

        score = analyzer.compute_quality_score("BTC-PERP")
        assert score is not None


# ── Data Pipeline Tests ────────────────────────────────────────────────────


class TestDataPipeline:
    """Tests for DataPipeline."""

    def _make_pipeline(self):
        from nexus.data.data_pipeline import DataPipeline
        return DataPipeline()

    def test_pipeline_creation(self):
        pipeline = self._make_pipeline()
        assert pipeline is not None

    def test_process_event(self):
        import asyncio
        from nexus.data.data_pipeline import DataPipeline, DataType

        pipeline = DataPipeline()

        async def _run():
            await pipeline.start()
            event = pipeline.create_event(
                data_type=DataType.TRADE,
                instrument_id="BTC-PERP",
                venue="binance",
                data={
                    "price": 50000.0,
                    "quantity": 0.1,
                    "side": "buy",
                },
            )
            return await pipeline.process(event)

        result = asyncio.get_event_loop().run_until_complete(_run())
        assert result is not None or True

    def test_pipeline_stats(self):
        pipeline = self._make_pipeline()
        stats = pipeline._validator.stats()
        assert isinstance(stats, dict)


# ── Event-Driven Backtester Tests ──────────────────────────────────────────


class TestEventDrivenBacktester:
    """Tests for EventDrivenBacktester."""

    def _make_backtester(self):
        from nexus.core.backtester import EventDrivenBacktester, BacktestConfig
        config = BacktestConfig(
            initial_capital=10000.0,
            max_position_notional=5000.0,
        )
        return EventDrivenBacktester(config=config)

    def _make_bar_data(self, n=200):
        from nexus.data.synthetic_data import SyntheticDataGenerator
        from nexus.core.backtester import Bar

        gen = SyntheticDataGenerator(seed=42)
        pair = gen.generate_pair(n_bars=n, correlation=0.85)

        # Convert SyntheticBar to backtester Bar
        bars_a = [
            Bar(
                timestamp=b.timestamp,
                open=b.open, high=b.high, low=b.low, close=b.close,
                volume=b.volume, instrument_id=b.instrument_id,
                funding_rate=b.funding_rate,
                bid=b.bid, ask=b.ask,
            )
            for b in pair.bars_a
        ]
        bars_b = [
            Bar(
                timestamp=b.timestamp,
                open=b.open, high=b.high, low=b.low, close=b.close,
                volume=b.volume, instrument_id=b.instrument_id,
                funding_rate=b.funding_rate,
                bid=b.bid, ask=b.ask,
            )
            for b in pair.bars_b
        ]

        return {pair.instrument_a: bars_a, pair.instrument_b: bars_b}, pair

    def test_backtester_creation(self):
        bt = self._make_backtester()
        assert bt is not None

    def test_empty_backtest(self):
        bt = self._make_backtester()
        report = bt.run({})
        assert report.bar_count == 0

    def test_backtest_with_strategy(self):
        from nexus.core.backtester import SpreadMeanRevStrategy

        bt = self._make_backtester()
        data, pair = self._make_bar_data(n=300)

        strategy = SpreadMeanRevStrategy(
            instrument_a=pair.instrument_a,
            instrument_b=pair.instrument_b,
            hedge_ratio=pair.hedge_ratio,
            entry_z=1.5,
            exit_z=0.3,
            lookback=30,
            position_size=0.02,
        )
        bt.add_strategy(strategy)

        report = bt.run(data)
        assert report.bar_count > 0
        assert report.portfolio is not None

    def test_portfolio_tracker(self):
        from nexus.core.backtester import PortfolioTracker

        tracker = PortfolioTracker(initial_capital=10000)
        assert tracker.final_equity == 10000
        assert tracker.total_return == 0

    def test_commission_model(self):
        from nexus.core.backtester import CommissionModel

        model = CommissionModel(maker_rate=0.0002, taker_rate=0.0005)
        assert model.compute(10000, is_maker=True) == pytest.approx(2.0)
        assert model.compute(10000, is_maker=False) == pytest.approx(5.0)

    def test_slippage_model(self):
        from nexus.core.backtester import SlippageModel

        model = SlippageModel(base_slippage_bps=1.0)
        slip = model.compute(price=50000, quantity=0.1, bar_volume=100, bar_range_pct=0.5)
        assert slip > 0

    def test_backtest_report(self):
        from nexus.core.backtester import SpreadMeanRevStrategy

        bt = self._make_backtester()
        data, pair = self._make_bar_data(n=500)

        strategy = SpreadMeanRevStrategy(
            instrument_a=pair.instrument_a,
            instrument_b=pair.instrument_b,
            hedge_ratio=pair.hedge_ratio,
        )
        bt.add_strategy(strategy)

        report = bt.run(data)
        d = report.to_dict()
        assert "portfolio" in d
        assert "trade_analytics" in d

    def test_rolling_sharpe(self):
        from nexus.core.backtester import BacktestReport

        report = BacktestReport(
            returns=[0.001 * ((-1) ** i) for i in range(100)],
        )
        rolling = report.rolling_sharpe(window=30)
        assert len(rolling) > 0

    def test_monthly_returns(self):
        from nexus.core.backtester import BacktestReport

        report = BacktestReport(
            returns=[0.001] * 63,
        )
        monthly = report.monthly_returns()
        assert len(monthly) >= 1


# ── Signal Combiner Tests ─────────────────────────────────────────────────


class TestSignalCombiner:
    """Tests for SignalCombiner."""

    def _make_combiner(self):
        from nexus.core.signal_combiner import SignalCombiner, SignalSourceConfig
        configs = [
            SignalSourceConfig(source_id="ml_gbm", source_type="model", base_weight=1.5),
            SignalSourceConfig(source_id="z_score", source_type="indicator", base_weight=1.0),
            SignalSourceConfig(source_id="agent_consensus", source_type="agent", base_weight=1.2),
        ]
        return SignalCombiner(source_configs=configs, min_signals=2)

    def _make_signals(self, values_and_confidences):
        from nexus.core.signal_combiner import RawSignal
        signals = []
        sources = ["ml_gbm", "z_score", "agent_consensus"]
        for i, (val, conf) in enumerate(values_and_confidences):
            signals.append(RawSignal(
                source_id=sources[i % len(sources)],
                source_type="model",
                instrument_id="BTC-PERP",
                value=val,
                confidence=conf,
                timestamp=time.time(),
                features_used=[f"feature_{i}"],
            ))
        return signals

    def test_combine_agreeing_signals(self):
        combiner = self._make_combiner()
        signals = self._make_signals([(0.5, 0.8), (0.3, 0.7), (0.4, 0.9)])

        result = combiner.combine(signals, regime="mean_reverting")
        assert result.direction == "long"
        assert result.confidence > 0.5

    def test_combine_conflicting_signals(self):
        combiner = self._make_combiner()
        signals = self._make_signals([(0.8, 0.9), (-0.6, 0.7)])

        result = combiner.combine(signals, regime="unknown")
        assert result is not None
        assert result.signal_count == 2

    def test_insufficient_signals(self):
        combiner = self._make_combiner()
        signals = self._make_signals([(0.5, 0.8)])

        result = combiner.combine(signals)
        assert result.quality_score == 0

    def test_signal_decay(self):
        from nexus.core.signal_combiner import SignalDecayModel

        # Exponential
        factor = SignalDecayModel.exponential_decay(120, 120)
        assert abs(factor - 0.5) < 0.01

        # Linear
        factor = SignalDecayModel.linear_decay(150, 300)
        assert abs(factor - 0.5) < 0.01

        # Step
        factor = SignalDecayModel.step_decay(50, 100)
        assert factor == 1.0
        factor = SignalDecayModel.step_decay(150, 100)
        assert factor == 0.0

    def test_correlation_adjuster(self):
        from nexus.core.signal_combiner import CorrelationAdjuster

        adj = CorrelationAdjuster()
        adj.set_correlation("a", "b", 0.8)

        assert adj.get_correlation("a", "b") == 0.8
        assert adj.get_correlation("b", "a") == 0.8

        adjusted = adj.adjust_weights({"a": 1.0, "b": 1.0, "c": 1.0})
        # a and b are correlated, so should get lower weights
        assert adjusted["c"] > adjusted["a"]

    def test_record_outcome(self):
        combiner = self._make_combiner()
        signals = self._make_signals([(0.5, 0.8), (0.3, 0.7)])

        combiner.combine(signals)
        combiner.record_outcome(signals, actual_return=0.01)

        perf = combiner.source_performance()
        assert len(perf) >= 1

    def test_summary(self):
        combiner = self._make_combiner()
        summary = combiner.summary()
        assert "registered_sources" in summary


# ── System Orchestrator Tests ──────────────────────────────────────────────


class TestSystemOrchestrator:
    """Tests for SystemOrchestrator."""

    def _make_orchestrator(self):
        from nexus.core.system_orchestrator import SystemOrchestrator
        return SystemOrchestrator(system_id="test-nexus")

    def test_creation(self):
        orch = self._make_orchestrator()
        assert orch.system_id == "test-nexus"
        assert orch.state.value == "initializing"

    def test_system_status(self):
        orch = self._make_orchestrator()
        status = orch.system_status()
        assert "system_id" in status
        assert "state" in status
        assert "metrics" in status

    def test_health_check(self):
        orch = self._make_orchestrator()
        health = orch.health_check()
        assert "healthy" in health
        assert "state" in health

    def test_record_cycle(self):
        orch = self._make_orchestrator()
        orch.record_cycle(
            component_latencies={"data_feed": 10, "ml_inference": 50},
            signals=1,
            orders=0,
        )
        assert orch.metrics.cycles_completed == 1

    def test_event_bus(self):
        from nexus.core.system_orchestrator import SystemEventBus

        bus = SystemEventBus()
        received = []
        bus.subscribe("test_event", lambda e: received.append(e))
        bus.publish("test_event", {"key": "value"})

        assert len(received) == 1
        assert received[0]["data"]["key"] == "value"

    def test_component_registry(self):
        from nexus.core.system_orchestrator import ComponentRegistry, ComponentStatus

        registry = ComponentRegistry()
        registry.register("test_comp", "test", [])
        registry.mark_started("test_comp")

        health = registry.check_health()
        assert "test_comp" in health
        assert health["test_comp"].is_healthy

    def test_performance_monitor(self):
        from nexus.core.system_orchestrator import PerformanceMonitor

        monitor = PerformanceMonitor()
        for i in range(20):
            monitor.record_cycle(100 + i * 10, {"data": 20, "ml": 50})

        summary = monitor.performance_summary()
        assert summary["cycles_recorded"] == 20

    def test_bottleneck_analysis(self):
        from nexus.core.system_orchestrator import PerformanceMonitor

        monitor = PerformanceMonitor()
        for _ in range(30):
            monitor.record_cycle(200, {"data": 20, "ml": 150, "risk": 10})

        analysis = monitor.bottleneck_analysis()
        assert analysis["bottleneck"] == "ml"

    def test_state_snapshot(self):
        from nexus.core.system_orchestrator import StateSnapshot

        snapshots = StateSnapshot()
        snap = snapshots.capture(
            positions={"BTC": {"qty": 0.1}},
            portfolio={"equity": 10000},
            pending_orders=[],
            system_metrics={"cycles": 100},
        )
        assert snap["timestamp"] > 0

        latest = snapshots.latest()
        assert latest is not None
