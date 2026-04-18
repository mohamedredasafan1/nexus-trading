"""Hummingbot Pure Market Making (PMM) — neutral-zone maker rebate capture strategy.

Implements the Hummingbot Condor PMM pattern:
- Activates when z-score is in the neutral band (|z| < threshold)
- Places symmetric bid/ask orders around mid price
- Earns maker rebates (Hyperliquid: -0.02% = $0.20 per $1k notional)
- Inventory management via skew to stay delta-neutral
- Kill switch when spread widens or z-score breaks out

Reference: hummingbot/hummingbot PMM strategy pattern
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import structlog

logger = structlog.get_logger(__name__)


@dataclass(slots=True)
class PMMConfig:
    """Pure Market Making configuration (Hummingbot pattern)."""
    pair: tuple[str, str]
    spread_bps: float = 8.0             # bid-ask spread in bps
    order_amount_quote: float = 100.0   # order size in quote
    neutral_z_band: float = 0.75        # activate when |z| < this
    num_levels: int = 3                 # order book depth levels
    level_spread_bps: float = 4.0       # additional spread per level
    order_refresh_time: float = 15.0    # seconds between order refresh
    inventory_skew_enabled: bool = True
    inventory_target_pct: float = 50.0  # target 50% base / 50% quote
    max_inventory_skew_pct: float = 30.0  # max deviation from target
    kill_switch_loss_usd: float = -20.0  # emergency stop
    filled_order_delay: float = 1.0     # delay after fill before replacing
    hanging_orders_enabled: bool = True  # keep unfilled orders
    maker_fee_bps: float = -2.0         # Hyperliquid maker rebate
    taker_fee_bps: float = 5.0          # taker fee


@dataclass(slots=True)
class PMMState:
    """Runtime state for the PMM strategy."""
    is_active: bool = False
    total_maker_rebates_usd: float = 0.0
    total_trades: int = 0
    total_volume_usd: float = 0.0
    inventory_base: float = 0.0
    inventory_quote: float = 0.0
    current_spread_bps: float = 0.0
    session_pnl_usd: float = 0.0
    ts_last_order_refresh: float = 0.0
    ts_started: float = 0.0
    active_bids: list[dict[str, Any]] = field(default_factory=list)
    active_asks: list[dict[str, Any]] = field(default_factory=list)
    fills: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_active": self.is_active,
            "total_maker_rebates_usd": round(self.total_maker_rebates_usd, 4),
            "total_trades": self.total_trades,
            "total_volume_usd": round(self.total_volume_usd, 2),
            "session_pnl_usd": round(self.session_pnl_usd, 2),
            "current_spread_bps": round(self.current_spread_bps, 2),
            "active_bids": len(self.active_bids),
            "active_asks": len(self.active_asks),
        }


class PureMarketMaker:
    """
    Hummingbot PMM-style market maker for the neutral-zone of stat-arb spreads.

    Activates when z-score is within the neutral band (no stat-arb edge).
    Captures maker rebates by providing liquidity around the mid price.
    Deactivates when z-score breaks out (stat-arb takes over).
    """

    def __init__(self, config: PMMConfig) -> None:
        self.config = config
        self.state = PMMState()

    def should_activate(self, z_score: float) -> bool:
        """Check if PMM should be active based on current z-score."""
        return abs(z_score) < self.config.neutral_z_band

    def should_deactivate(self, z_score: float) -> bool:
        """Check if PMM should deactivate (z-score breaking out)."""
        return abs(z_score) >= self.config.neutral_z_band * 1.1  # hysteresis

    def compute_order_prices(
        self,
        mid_price: float,
        z_score: float = 0.0,
    ) -> list[dict[str, Any]]:
        """
        Compute bid/ask prices for each level, with optional inventory skew.
        Returns list of {side, price, size, level} dicts.
        """
        orders: list[dict[str, Any]] = []
        half_spread = (self.config.spread_bps / 10_000) * mid_price / 2

        # Inventory skew: shift prices to rebalance inventory
        skew = 0.0
        if self.config.inventory_skew_enabled and mid_price > 0:
            total_val = (
                self.state.inventory_base * mid_price + self.state.inventory_quote
            )
            if total_val > 0:
                base_pct = (self.state.inventory_base * mid_price) / total_val * 100
                deviation = base_pct - self.config.inventory_target_pct
                skew = (deviation / 100) * half_spread  # shift prices

        for level in range(self.config.num_levels):
            level_offset = level * (self.config.level_spread_bps / 10_000) * mid_price
            size = self.config.order_amount_quote / mid_price

            # Reduce size for outer levels
            level_size = size * (1.0 - level * 0.2)
            if level_size <= 0:
                continue

            bid_price = mid_price - half_spread - level_offset - skew
            ask_price = mid_price + half_spread + level_offset - skew

            orders.append({
                "side": "buy",
                "price": round(bid_price, 6),
                "size": round(level_size, 6),
                "level": level,
            })
            orders.append({
                "side": "sell",
                "price": round(ask_price, 6),
                "size": round(level_size, 6),
                "level": level,
            })

        return orders

    def on_fill(
        self,
        side: str,
        price: float,
        size: float,
        notional_usd: float,
    ) -> dict[str, Any]:
        """Process a fill event, track rebates and inventory."""
        # Maker rebate
        rebate = abs(notional_usd) * abs(self.config.maker_fee_bps) / 10_000
        self.state.total_maker_rebates_usd += rebate
        self.state.total_trades += 1
        self.state.total_volume_usd += notional_usd

        # Update inventory
        if side == "buy":
            self.state.inventory_base += size
            self.state.inventory_quote -= notional_usd
        else:
            self.state.inventory_base -= size
            self.state.inventory_quote += notional_usd

        fill = {
            "side": side,
            "price": price,
            "size": size,
            "notional_usd": notional_usd,
            "maker_rebate_usd": rebate,
            "ts": time.time(),
        }
        self.state.fills.append(fill)
        if len(self.state.fills) > 500:
            self.state.fills = self.state.fills[-250:]

        logger.info(
            "pmm_fill",
            side=side,
            price=price,
            size=size,
            rebate=round(rebate, 4),
            total_rebates=round(self.state.total_maker_rebates_usd, 4),
        )
        return fill

    def check_kill_switch(self) -> bool:
        """Check if PMM should emergency stop."""
        if self.state.session_pnl_usd <= self.config.kill_switch_loss_usd:
            logger.warning(
                "pmm_kill_switch",
                pnl=self.state.session_pnl_usd,
                threshold=self.config.kill_switch_loss_usd,
            )
            self.state.is_active = False
            return True
        return False

    def needs_refresh(self) -> bool:
        """Check if orders need refreshing."""
        elapsed = time.time() - self.state.ts_last_order_refresh
        return elapsed >= self.config.order_refresh_time

    def activate(self) -> None:
        self.state.is_active = True
        self.state.ts_started = time.time()
        logger.info("pmm_activated", pair=self.config.pair)

    def deactivate(self) -> None:
        self.state.is_active = False
        logger.info(
            "pmm_deactivated",
            pair=self.config.pair,
            total_rebates=round(self.state.total_maker_rebates_usd, 4),
            total_trades=self.state.total_trades,
        )

    def estimate_hourly_rebate(self, avg_fills_per_hour: float = 10) -> float:
        """Estimate hourly maker rebate revenue."""
        avg_notional = self.config.order_amount_quote
        rebate_per_fill = avg_notional * abs(self.config.maker_fee_bps) / 10_000
        return rebate_per_fill * avg_fills_per_hour

    def summary(self) -> dict[str, Any]:
        """Full PMM strategy summary."""
        runtime_hours = (
            (time.time() - self.state.ts_started) / 3600
            if self.state.ts_started > 0
            else 0
        )
        return {
            "config": {
                "pair": list(self.config.pair),
                "spread_bps": self.config.spread_bps,
                "num_levels": self.config.num_levels,
                "neutral_z_band": self.config.neutral_z_band,
            },
            "state": self.state.to_dict(),
            "runtime_hours": round(runtime_hours, 2),
            "rebate_per_hour_est": round(
                self.state.total_maker_rebates_usd / max(0.01, runtime_hours), 4
            ),
        }
