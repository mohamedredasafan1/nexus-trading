"""Trading worker — background loop that runs the full NEXUS pipeline."""

from __future__ import annotations

import asyncio
import time
from typing import Any

import numpy as np
import pandas as pd
import structlog

from nexus.config import get_settings
from nexus.runtime.state import runtime_state
from nexus.core.engine import ExecutionEngine
from nexus.core.adapters.hyperliquid_client import HyperliquidClient
from nexus.data.data_manager import DataManager
from nexus.memory.mem0_client import MemoryManager
from nexus.data.lightrag_graph import LightRAGGraph
from nexus.quant.kalman_filter import MultiPairKalmanTracker
from nexus.quant.cointegration import find_cointegrated_pairs, cointegration_breakdown_detector
from nexus.observability.langfuse_tracer import get_tracer
from nexus.models.signals import SpreadSignal, RegimeState

logger = structlog.get_logger(__name__)


class TradingWorker:
    """
    Main trading loop — orchestrates the full NEXUS pipeline:
    
    1. Fetch market data
    2. Compute spreads + z-scores
    3. Check for entry/exit signals
    4. Run agent swarm for decision
    5. Execute trades
    6. Record to memory
    7. Report to observability
    
    Runs on a configurable interval (default: 60s).
    """

    def __init__(self) -> None:
        self._settings = get_settings()
        self._running = False
        self._loop_count = 0
        self._last_scan_ts: float = 0.0
        self._scan_interval = 3600.0  # Rescan pairs every hour

        # Core components
        self._engine = ExecutionEngine()
        self._data_manager = DataManager()
        self._memory = MemoryManager()
        self._graph = LightRAGGraph(persist_path="data/lightrag_graph.json")
        self._kalman_tracker = MultiPairKalmanTracker()
        self._tracer = get_tracer()

        # Active pairs
        self._active_pairs: list[dict[str, Any]] = []
        self._spread_signals: dict[str, SpreadSignal] = {}

    async def start(self) -> None:
        """Start the trading loop."""
        logger.info("trading_worker_starting", env=self._settings.env)
        self._running = True
        runtime_state.set_running(True)

        await self._engine.start()
        await self._data_manager.start()
        await self._memory.mem0.initialize()
        self._memory.set_lightrag(self._graph)

        # Reconcile positions with exchange on startup
        if self._engine._hl_client and self._settings.env != "dev":
            try:
                wallet = self._settings.hyperliquid_wallet_address
                exchange_positions = await self._engine._hl_client.reconcile_positions(wallet)
                logger.info("position_reconciliation_complete", count=len(exchange_positions))
                for ep in exchange_positions:
                    runtime_state.record_position(ep)
            except Exception as e:
                logger.error("position_reconciliation_failed", error=str(e))

        # Initial pair scan
        await self._scan_for_pairs()

        logger.info("trading_worker_started", active_pairs=len(self._active_pairs))

        # Main loop
        while self._running:
            try:
                await self._loop()
            except Exception as e:
                logger.error("trading_loop_error", error=str(e), loop=self._loop_count)
                await asyncio.sleep(5.0)

            await asyncio.sleep(self._settings.data_refresh_interval)

    async def stop(self) -> None:
        """Graceful shutdown."""
        self._running = False
        runtime_state.set_running(False)
        await self._engine.stop()
        await self._data_manager.stop()
        self._graph.save()
        logger.info("trading_worker_stopped", total_loops=self._loop_count)

    async def _loop(self) -> None:
        """Single iteration of the trading loop."""
        self._loop_count += 1
        start = time.time()
        trace_id = self._tracer.start_trace(f"trading_loop_{self._loop_count}")

        try:
            # 1. Check if trading is paused
            if runtime_state.trading_paused:
                return

            # 2. Periodic pair rescan
            if time.time() - self._last_scan_ts > self._scan_interval:
                await self._scan_for_pairs()

            # 3. Fetch latest prices
            symbols = set()
            for pair_data in self._active_pairs:
                symbols.add(pair_data["pair"][0])
                symbols.add(pair_data["pair"][1])

            prices = await self._data_manager.get_prices(list(symbols))

            # 4. Update Kalman filters and compute spread signals
            for pair_data in self._active_pairs:
                pair = tuple(pair_data["pair"])
                sym_a, sym_b = pair
                price_a = prices.get(sym_a, 0)
                price_b = prices.get(sym_b, 0)

                if price_a <= 0 or price_b <= 0:
                    continue

                # Update Kalman filter
                pair_id = f"{sym_a}-{sym_b}"
                kalman_state = self._kalman_tracker.update(pair_id, price_a, price_b)

                # Build spread signal
                signal = SpreadSignal(
                    pair=pair,
                    z_score=kalman_state.z_score,
                    spread_value=kalman_state.spread,
                    hedge_ratio=kalman_state.beta,
                    price_a=price_a,
                    price_b=price_b,
                    regime=RegimeState(runtime_state.current_regime)
                        if runtime_state.current_regime in [e.value for e in RegimeState]
                        else RegimeState.UNKNOWN,
                    half_life=pair_data.get("half_life", 60),
                    correlation=pair_data.get("correlation", 0.5),
                    adf_pvalue=pair_data.get("adf_pvalue", 0.05),
                    is_cointegrated=pair_data.get("is_cointegrated", True),
                )

                self._spread_signals[pair_id] = signal

                # Update runtime state
                runtime_state.update_spread(
                    pair_id=pair_id,
                    z_score=kalman_state.z_score,
                    hedge_ratio=kalman_state.beta,
                    spread=kalman_state.spread,
                    half_life=pair_data.get("half_life", 60),
                    price_a=price_a,
                    price_b=price_b,
                )

            # 5. Check exit conditions on active positions
            exits = await self._engine.check_spread_exits(self._spread_signals)
            for exit_data in exits:
                pair_id = exit_data.get("pair_id", "")
                logger.info("exit_triggered", pair_id=pair_id, reason=exit_data.get("reason"))

            # 6. Check entry conditions — run agent swarm for qualifying signals
            for pair_id, signal in self._spread_signals.items():
                if abs(signal.z_score) >= self._settings.entry_z_threshold:
                    # Only process if we don't already have this pair open
                    existing = self._engine.position_manager.get_pair_positions(pair_id)
                    if existing:
                        continue

                    # Get memory context
                    memory_snippets = await self._memory.get_agent_context(
                        agent_name="pipeline",
                        pair=signal.pair,
                        z_score=signal.z_score,
                        regime=signal.regime.value if isinstance(signal.regime, RegimeState) else str(signal.regime),
                    )

                    # Run agent swarm
                    from nexus.agents.pipeline import run_swarm_pipeline
                    decision = await run_swarm_pipeline(
                        spread_signal=signal,
                        memory_snippets=memory_snippets,
                    )

                    # Execute if approved
                    if decision.is_trade and not decision.risk_vetoed:
                        result = await self._engine.process_agent_decision(decision, signal)
                        logger.info("trade_executed", pair_id=pair_id, result=result)

                        # Record to memory
                        await self._memory.post_trade_learning(
                            pair=signal.pair,
                            z_score=signal.z_score,
                            regime=decision.regime.value if isinstance(decision.regime, RegimeState) else str(decision.regime),
                            action=decision.action,
                            outcome="pending",
                            pnl=0.0,
                        )

            # 7. Update mark prices for all positions
            mark_prices = {
                f"hyperliquid:{sym}-perp": price
                for sym, price in prices.items()
            }
            self._engine.update_mark_prices(mark_prices)

            # 8. Persist state
            runtime_state.persist()

            latency = (time.time() - start) * 1000
            self._tracer.end_trace(trace_id, output={
                "loop": self._loop_count,
                "active_pairs": len(self._active_pairs),
                "signals": len(self._spread_signals),
                "latency_ms": round(latency, 1),
            })

            if self._loop_count % 10 == 0:
                logger.info(
                    "trading_loop_status",
                    loop=self._loop_count,
                    pairs=len(self._active_pairs),
                    positions=self._engine.position_manager.open_pair_count,
                    pnl=round(self._engine.position_manager.total_pnl, 2),
                    latency_ms=round(latency, 1),
                )

        except Exception as e:
            self._tracer.end_trace(trace_id, output={"error": str(e)}, status="error")
            raise

    async def _scan_for_pairs(self) -> None:
        """Scan for cointegrated pairs using historical data."""
        logger.info("scanning_for_pairs")
        settings = self._settings
        symbols = settings.pair_symbols

        try:
            prices_df = await self._data_manager.get_multi_asset_prices(symbols)
            if prices_df.empty or len(prices_df.columns) < 2:
                logger.warning("insufficient_price_data", symbols=symbols)
                return

            pairs = find_cointegrated_pairs(
                prices_df,
                p_threshold=0.05,
                max_pairs=settings.max_concurrent_pairs,
            )

            self._active_pairs = [p.to_dict() for p in pairs]
            self._last_scan_ts = time.time()

            logger.info(
                "pair_scan_complete",
                candidates=len(prices_df.columns),
                cointegrated=len(pairs),
                pairs=[p.pair_id for p in pairs],
            )

            # Record to graph
            for pair in pairs:
                self._graph.ingest_spread_event(
                    pair=pair.pair,
                    z_score=pair.current_z_score,
                    regime="scanning",
                    outcome=f"score={pair.combined_score:.3f}",
                )

        except Exception as e:
            logger.error("pair_scan_failed", error=str(e))

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def loop_count(self) -> int:
        return self._loop_count

    def status(self) -> dict[str, Any]:
        return {
            "running": self._running,
            "loop_count": self._loop_count,
            "active_pairs": len(self._active_pairs),
            "spread_signals": len(self._spread_signals),
            "last_scan_ts": self._last_scan_ts,
        }
