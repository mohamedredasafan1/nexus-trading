"""Execution engine — orchestrates strategies, orders, positions, and risk."""

from __future__ import annotations

import asyncio
import time
from typing import Any

import structlog

from nexus.config import get_settings
from nexus.core.order_manager import OrderManager
from nexus.core.position_manager import PositionManager
from nexus.core.risk_engine import RiskEngine
from nexus.core.adapters.hyperliquid_client import HyperliquidClient, HyperliquidConfig
from nexus.models.events import EventBus, EventType, Event, TradeEvent, event_bus
from nexus.models.market import QuoteTick, FundingRate
from nexus.models.orders import OrderSide, OrderType
from nexus.models.signals import AgentDecision, SpreadSignal, TradeSignal, RegimeState
from nexus.models.portfolio import RiskMetrics, StrategyMode
from nexus.runtime.state import runtime_state

logger = structlog.get_logger(__name__)


class ExecutionEngine:
    """
    Main execution engine — coordinates multi-strategy trading.
    Strategy → Risk Check → Order → Fill → Position lifecycle.
    """

    def __init__(self, event_bus_inst: EventBus | None = None) -> None:
        self._event_bus = event_bus_inst or event_bus
        self.order_manager = OrderManager(self._event_bus)
        self.position_manager = PositionManager(self._event_bus)
        self.risk_engine = RiskEngine(self._event_bus)
        self._settings = get_settings()
        self._running = False
        self._strategy_mode = StrategyMode.STAT_ARB
        self._hl_client: HyperliquidClient | None = None
        if self._settings.has_hl_keys:
            try:
                self._hl_client = HyperliquidClient()
            except Exception:
                pass

    @property
    def is_running(self) -> bool:
        return self._running

    async def start(self) -> None:
        """Start the execution engine."""
        self._running = True
        runtime_state.set_running(True)
        logger.info("execution_engine_started", env=self._settings.env)

    async def stop(self) -> None:
        """Graceful shutdown — cancel all active orders on exchange and locally."""
        self._running = False
        runtime_state.set_running(False)

        if self._hl_client:
            try:
                await self._hl_client.cancel_all_orders()
            except Exception as e:
                logger.error("exchange_cancel_all_failed", error=str(e))

        for order in self.order_manager.active_orders:
            self.order_manager.mark_cancelled(order.client_order_id, "engine_shutdown")

        if self._hl_client:
            await self._hl_client.close()

        logger.info("execution_engine_stopped")

    async def process_agent_decision(
        self,
        decision: AgentDecision,
        spread_signal: SpreadSignal,
    ) -> dict[str, Any]:
        """
        Process an agent swarm decision: risk check → order creation → submission.
        This is the main entry point from the agent pipeline.
        """
        result: dict[str, Any] = {
            "decision_id": decision.decision_id,
            "action": decision.action,
            "executed": False,
        }

        if not self._running or runtime_state.trading_paused:
            result["reason"] = "engine_paused"
            return result

        if not decision.is_trade:
            result["reason"] = "no_trade_signal"
            return result

        # Build risk metrics from current state
        risk_metrics = runtime_state.to_risk_metrics()
        risk_metrics.open_pairs = self.position_manager.open_pair_count

        # Pre-trade risk check
        risk_check = self.risk_engine.pre_trade_check(
            decision=decision,
            risk_metrics=risk_metrics,
            pair_correlation=spread_signal.correlation,
        )

        if not risk_check.approved:
            result["reason"] = f"risk_rejected: {risk_check.reasons}"
            logger.warning("trade_rejected_by_risk", reasons=risk_check.reasons)
            return result

        # Compute position sizes
        capital_for_trade = risk_check.max_position_usd
        leverage = float(self._settings.leverage_profile == "aggressive") * 4 + 5  # 5-9x

        size_a = (capital_for_trade / 2) / max(spread_signal.price_a, 0.01)
        size_b = (capital_for_trade / 2) / max(spread_signal.price_b, 0.01) * decision.hedge_ratio

        # Determine prices (ALO = limit at current best)
        price_a = spread_signal.price_a
        price_b = spread_signal.price_b

        instrument_a = f"hyperliquid:{decision.pair[0]}-perp"
        instrument_b = f"hyperliquid:{decision.pair[1]}-perp"

        # Create order pair
        order_pair = self.order_manager.create_order_pair(
            instrument_a=instrument_a,
            instrument_b=instrument_b,
            quantity_a=round(size_a, 4),
            quantity_b=round(size_b, 4),
            price_a=price_a,
            price_b=price_b,
            direction=decision.action.replace("enter_", ""),
            hedge_ratio=decision.hedge_ratio,
            spread_z=decision.z_score,
            strategy_id="stat_arb",
        )

        result.update({
            "executed": True,
            "pair_id": order_pair.pair_id,
            "size_usd": round(capital_for_trade, 2),
            "size_a": round(size_a, 4),
            "size_b": round(size_b, 4),
            "risk_check": risk_check.to_dict(),
        })

        # Submit orders to exchange if client is configured
        if self._hl_client and self._settings.env != "dev":
            try:
                sym_a = decision.pair[0]
                sym_b = decision.pair[1]
                side_a = OrderSide.BUY if "long" in decision.action else OrderSide.SELL
                side_b = OrderSide.SELL if side_a == OrderSide.BUY else OrderSide.BUY
                resp_a = await self._hl_client.place_order(
                    symbol=sym_a, side=side_a, size=round(size_a, 4),
                    price=price_a, order_type=OrderType.LIMIT,
                    client_id=order_pair.long_order.client_order_id,
                )
                resp_b = await self._hl_client.place_order(
                    symbol=sym_b, side=side_b, size=round(size_b, 4),
                    price=price_b, order_type=OrderType.LIMIT,
                    client_id=order_pair.short_order.client_order_id,
                )
                result["exchange_response_a"] = resp_a
                result["exchange_response_b"] = resp_b
                self.order_manager.mark_submitted(
                    order_pair.long_order.client_order_id,
                    resp_a.get("status", {}).get("oid", ""),
                )
                self.order_manager.mark_submitted(
                    order_pair.short_order.client_order_id,
                    resp_b.get("status", {}).get("oid", ""),
                )
            except Exception as e:
                logger.error("exchange_submission_failed", error=str(e), pair=decision.pair)
                result["exchange_error"] = str(e)

        # Publish trade signal if enabled
        if self._settings.signal_publishing_enabled:
            signal = TradeSignal(
                pair=decision.pair,
                direction=decision.action.replace("enter_", ""),
                confidence=decision.confidence,
                z_score=decision.z_score,
                hedge_ratio=decision.hedge_ratio,
                regime=decision.regime,
                entry_price_a=price_a,
                entry_price_b=price_b,
                decision_id=decision.decision_id,
                trace_id=decision.trace_id,
            )
            result["signal_id"] = signal.signal_id

        # Record in runtime state
        runtime_state.record_agent_run(decision.to_dict())

        logger.info(
            "trade_executed",
            pair=decision.pair,
            direction=decision.action,
            size_usd=round(capital_for_trade, 2),
            z_score=decision.z_score,
        )

        return result

    async def process_exit_signal(
        self,
        pair_id: str,
        reason: str = "z_score_reversal",
        exit_z: float = 0.0,
    ) -> dict[str, Any]:
        """Process a spread exit signal — close both legs."""
        positions = self.position_manager.get_pair_positions(pair_id)
        if not positions:
            return {"closed": False, "reason": "no_positions_found"}

        result: dict[str, Any] = {
            "pair_id": pair_id,
            "closed": True,
            "reason": reason,
            "exit_z": exit_z,
            "positions_closed": [],
        }

        for pos in positions:
            close_side = OrderSide.SELL if pos.side.value == "long" else OrderSide.BUY
            close_order = self.order_manager.create_order(
                instrument_id=pos.instrument_id,
                side=close_side,
                quantity=pos.quantity,
                price=pos.current_price,
                order_type=OrderType.MARKET,
                strategy_id=pos.strategy_id,
                pair_id=pair_id,
                reduce_only=True,
            )
            result["positions_closed"].append({
                "instrument": pos.instrument_id,
                "order_id": close_order.client_order_id,
            })

        return result

    async def check_spread_exits(
        self,
        spread_signals: dict[str, SpreadSignal],
    ) -> list[dict[str, Any]]:
        """Check all active pairs for exit conditions."""
        exits: list[dict[str, Any]] = []

        for pair_id, signal in spread_signals.items():
            positions = self.position_manager.get_pair_positions(pair_id)
            if not positions:
                continue

            # Exit conditions
            should_exit = False
            reason = ""

            # 1. Z-score reversion past exit threshold
            if abs(signal.z_score) < self._settings.exit_z_threshold:
                should_exit = True
                reason = "z_score_reversal"

            # 2. Stop loss
            elif abs(signal.z_score) > self._settings.stop_loss_z:
                should_exit = True
                reason = "stop_loss"

            # 3. Cointegration breakdown
            elif not signal.is_cointegrated:
                should_exit = True
                reason = "cointegration_break"

            # 4. Regime change to chaotic
            elif signal.regime == RegimeState.CHAOTIC:
                should_exit = True
                reason = "regime_chaotic"

            if should_exit:
                exit_result = await self.process_exit_signal(
                    pair_id, reason=reason, exit_z=signal.z_score
                )
                exits.append(exit_result)

        return exits

    def update_mark_prices(self, prices: dict[str, float]) -> None:
        """Update all position mark prices from live data."""
        self.position_manager.update_mark_prices(prices)

        # Update runtime state P&L
        runtime_state.update_pnl(
            daily_usd=self.position_manager.total_pnl,
            total_usd=self.position_manager.total_pnl,
            equity=self._settings.initial_capital_usd + self.position_manager.total_pnl,
        )

        # Update risk engine daily P&L
        self.risk_engine.update_daily_pnl(self.position_manager.total_pnl)

    def portfolio_snapshot(self) -> dict[str, Any]:
        """Get complete portfolio snapshot."""
        return {
            "positions": self.position_manager.portfolio_summary(),
            "orders": {
                "active": [o.to_dict() for o in self.order_manager.active_orders],
                "stats": self.order_manager.stats.to_dict(),
            },
            "risk": self.risk_engine.status(),
            "delta_check": self.position_manager.check_delta_neutrality(),
            "pnl": {
                "unrealized": self.position_manager.total_unrealized_pnl,
                "realized": self.position_manager.total_realized_pnl,
                "total": self.position_manager.total_pnl,
            },
            "engine_running": self._running,
            "strategy_mode": self._strategy_mode.value,
        }
