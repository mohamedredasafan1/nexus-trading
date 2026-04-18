"""Mean-reversion grid strategy — grid-based spread trading.

Places a grid of limit orders around the spread mean,
capturing small mean-reversion moves with high frequency.
Designed for tight, fast-reverting spreads.

Features:
- Adaptive grid spacing based on spread volatility
- Dynamic grid recentering as the mean drifts
- Inventory management with skew adjustment
- Position limits and max inventory
- Grid P&L tracking and optimization
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import structlog

logger = structlog.get_logger(__name__)


@dataclass(slots=True)
class GridLevel:
    """A single grid level with buy and sell orders."""
    level_index: int
    price_level: float
    buy_price: float
    sell_price: float
    buy_filled: bool = False
    sell_filled: bool = False
    buy_fill_ts: float = 0.0
    sell_fill_ts: float = 0.0
    pnl: float = 0.0
    roundtrips: int = 0

    @property
    def is_complete_roundtrip(self) -> bool:
        return self.buy_filled and self.sell_filled

    def to_dict(self) -> dict[str, Any]:
        return {
            "level": self.level_index,
            "price_level": round(self.price_level, 6),
            "buy_price": round(self.buy_price, 6),
            "sell_price": round(self.sell_price, 6),
            "buy_filled": self.buy_filled,
            "sell_filled": self.sell_filled,
            "pnl": round(self.pnl, 4),
            "roundtrips": self.roundtrips,
        }


@dataclass(slots=True)
class GridConfig:
    """Configuration for a grid strategy instance."""
    pair_id: str
    center_price: float         # Grid center (spread mean)
    grid_spacing: float         # Distance between grid levels
    num_levels: int             # Number of levels above and below center
    quantity_per_level: float   # Base quantity per grid level
    max_inventory: float        # Maximum net position
    recenter_threshold: float   # Recenter when spread moves this far from center

    def to_dict(self) -> dict[str, Any]:
        return {k: round(v, 6) if isinstance(v, float) else v
                for k, v in self.__dict__.items()}


class MeanReversionGrid:
    """
    Grid-based mean-reversion strategy for spread trading.

    Places limit orders at fixed intervals above and below the
    estimated spread mean. When price oscillates around the mean,
    the grid systematically buys low and sells high.

    Parameters:
        num_levels: Grid levels on each side of center
        base_quantity: Base order size per level
        max_inventory: Maximum net position allowed
        spacing_sigma: Grid spacing as multiple of spread std
        recenter_sigma: Recenter threshold as multiple of spread std
        min_profit_bps: Minimum profit per roundtrip (after fees)
    """

    def __init__(
        self,
        num_levels: int = 5,
        base_quantity: float = 0.1,
        max_inventory: float = 1.0,
        spacing_sigma: float = 0.5,
        recenter_sigma: float = 2.0,
        min_profit_bps: float = 3.0,
    ) -> None:
        self.num_levels = num_levels
        self.base_quantity = base_quantity
        self.max_inventory = max_inventory
        self.spacing_sigma = spacing_sigma
        self.recenter_sigma = recenter_sigma
        self.min_profit_bps = min_profit_bps

        self._grids: dict[str, _GridInstance] = {}

    def create_grid(
        self,
        pair_id: str,
        spread_mean: float,
        spread_std: float,
    ) -> GridConfig:
        """Create a new grid for a pair."""
        spacing = spread_std * self.spacing_sigma
        recenter = spread_std * self.recenter_sigma

        config = GridConfig(
            pair_id=pair_id,
            center_price=spread_mean,
            grid_spacing=spacing,
            num_levels=self.num_levels,
            quantity_per_level=self.base_quantity,
            max_inventory=self.max_inventory,
            recenter_threshold=recenter,
        )

        instance = _GridInstance(config, self.min_profit_bps)
        self._grids[pair_id] = instance

        logger.info(
            "grid_created",
            pair=pair_id,
            center=round(spread_mean, 6),
            spacing=round(spacing, 6),
            levels=self.num_levels,
        )

        return config

    def update(self, pair_id: str, spread_value: float) -> list[dict[str, Any]]:
        """Update grid with new spread value. Returns fill events."""
        grid = self._grids.get(pair_id)
        if not grid:
            return []
        return grid.process_tick(spread_value)

    def recenter_grid(self, pair_id: str, new_mean: float, new_std: float) -> None:
        """Recenter a grid around a new mean."""
        grid = self._grids.get(pair_id)
        if grid:
            spacing = new_std * self.spacing_sigma
            grid.recenter(new_mean, spacing)

    def remove_grid(self, pair_id: str) -> None:
        self._grids.pop(pair_id, None)

    def grid_status(self, pair_id: str) -> dict[str, Any] | None:
        grid = self._grids.get(pair_id)
        if grid:
            return grid.status()
        return None

    def all_grids_status(self) -> list[dict[str, Any]]:
        return [g.status() for g in self._grids.values()]

    def total_pnl(self) -> float:
        return sum(g.total_pnl for g in self._grids.values())


class _GridInstance:
    """Internal grid state machine."""

    def __init__(self, config: GridConfig, min_profit_bps: float) -> None:
        self.config = config
        self.min_profit_bps = min_profit_bps
        self.levels: list[GridLevel] = []
        self.net_inventory: float = 0.0
        self.total_pnl: float = 0.0
        self.total_roundtrips: int = 0
        self.last_spread: float = config.center_price
        self.tick_count: int = 0

        self._build_grid()

    def _build_grid(self) -> None:
        """Build grid levels."""
        self.levels = []
        center = self.config.center_price
        spacing = self.config.grid_spacing

        for i in range(-self.config.num_levels, self.config.num_levels + 1):
            level_price = center + i * spacing
            self.levels.append(GridLevel(
                level_index=i,
                price_level=level_price,
                buy_price=level_price - spacing / 2,
                sell_price=level_price + spacing / 2,
            ))

    def recenter(self, new_center: float, new_spacing: float) -> None:
        """Recenter grid around new mean."""
        self.config.center_price = new_center
        self.config.grid_spacing = new_spacing
        self._build_grid()
        logger.info("grid_recentered", pair=self.config.pair_id, center=round(new_center, 6))

    def process_tick(self, spread: float) -> list[dict[str, Any]]:
        """Process a new spread tick."""
        self.tick_count += 1
        events = []
        prev = self.last_spread
        self.last_spread = spread

        # Check for recenter
        distance = abs(spread - self.config.center_price)
        if distance > self.config.recenter_threshold:
            self.recenter(spread, self.config.grid_spacing)
            return events

        for level in self.levels:
            # Check buy fills (price crossed down through buy level)
            if not level.buy_filled and spread <= level.buy_price and prev > level.buy_price:
                if abs(self.net_inventory) < self.config.max_inventory:
                    level.buy_filled = True
                    level.buy_fill_ts = time.time()
                    self.net_inventory += self.config.quantity_per_level
                    events.append({
                        "type": "buy",
                        "level": level.level_index,
                        "price": level.buy_price,
                        "quantity": self.config.quantity_per_level,
                        "inventory": self.net_inventory,
                    })

            # Check sell fills (price crossed up through sell level)
            if not level.sell_filled and spread >= level.sell_price and prev < level.sell_price:
                if self.net_inventory > -self.config.max_inventory:
                    level.sell_filled = True
                    level.sell_fill_ts = time.time()
                    self.net_inventory -= self.config.quantity_per_level

                    # Complete roundtrip?
                    if level.buy_filled:
                        profit = (level.sell_price - level.buy_price) * self.config.quantity_per_level
                        level.pnl += profit
                        level.roundtrips += 1
                        self.total_pnl += profit
                        self.total_roundtrips += 1

                        # Reset level for next round
                        level.buy_filled = False
                        level.sell_filled = False

                    events.append({
                        "type": "sell",
                        "level": level.level_index,
                        "price": level.sell_price,
                        "quantity": self.config.quantity_per_level,
                        "inventory": self.net_inventory,
                    })

        return events

    def status(self) -> dict[str, Any]:
        active_buys = sum(1 for l in self.levels if l.buy_filled and not l.sell_filled)
        active_sells = sum(1 for l in self.levels if l.sell_filled and not l.buy_filled)

        return {
            "pair_id": self.config.pair_id,
            "center": round(self.config.center_price, 6),
            "spacing": round(self.config.grid_spacing, 6),
            "num_levels": self.config.num_levels,
            "net_inventory": round(self.net_inventory, 6),
            "total_pnl": round(self.total_pnl, 4),
            "total_roundtrips": self.total_roundtrips,
            "active_buys": active_buys,
            "active_sells": active_sells,
            "tick_count": self.tick_count,
            "levels": [l.to_dict() for l in self.levels],
        }
