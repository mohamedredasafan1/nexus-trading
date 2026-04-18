"""Event-driven backtester — realistic simulation engine for strategy evaluation.

Provides a full event-driven backtesting framework that simulates:
- Multi-asset portfolio with realistic order filling
- Commission and slippage modeling
- Funding rate accounting
- Risk limit enforcement during simulation
- Regime-aware position sizing
- Walk-forward validation support
- Comprehensive trade analytics and reporting

This complements the vectorized backtest in quant/backtest_engine.py
with a more realistic event-by-event simulation.
"""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable

import numpy as np
import structlog

logger = structlog.get_logger(__name__)


# ── Enums and Data Structures ──────────────────────────────────────────────


class OrderType(str, Enum):
    MARKET = "market"
    LIMIT = "limit"
    STOP = "stop"
    STOP_LIMIT = "stop_limit"


class Side(str, Enum):
    BUY = "buy"
    SELL = "sell"


class PositionStatus(str, Enum):
    OPEN = "open"
    CLOSED = "closed"
    PARTIAL = "partial"


@dataclass(slots=True)
class Bar:
    """A single OHLCV bar."""
    timestamp: float
    open: float
    high: float
    low: float
    close: float
    volume: float
    instrument_id: str = ""
    funding_rate: float = 0.0
    spread: float = 0.0
    bid: float = 0.0
    ask: float = 0.0

    @property
    def mid(self) -> float:
        if self.bid > 0 and self.ask > 0:
            return (self.bid + self.ask) / 2
        return self.close

    @property
    def typical(self) -> float:
        return (self.high + self.low + self.close) / 3

    @property
    def bar_range(self) -> float:
        return self.high - self.low


@dataclass(slots=True)
class SimOrder:
    """Order in the simulation."""
    order_id: str
    instrument_id: str
    side: Side
    quantity: float
    order_type: OrderType = OrderType.MARKET
    limit_price: float = 0.0
    stop_price: float = 0.0
    timestamp: float = 0.0
    filled: bool = False
    fill_price: float = 0.0
    fill_ts: float = 0.0
    commission: float = 0.0
    slippage: float = 0.0
    tag: str = ""
    strategy_id: str = ""


@dataclass
class SimPosition:
    """Position tracking in the simulation."""
    instrument_id: str
    quantity: float = 0.0
    avg_entry_price: float = 0.0
    current_price: float = 0.0
    realized_pnl: float = 0.0
    unrealized_pnl: float = 0.0
    commission_paid: float = 0.0
    funding_paid: float = 0.0
    entry_ts: float = 0.0
    last_update_ts: float = 0.0
    max_favorable: float = 0.0      # MAE tracking
    max_adverse: float = 0.0        # MFE tracking
    trade_count: int = 0

    @property
    def is_open(self) -> bool:
        return abs(self.quantity) > 1e-12

    @property
    def is_long(self) -> bool:
        return self.quantity > 0

    @property
    def is_short(self) -> bool:
        return self.quantity < 0

    @property
    def notional(self) -> float:
        return abs(self.quantity) * self.current_price

    def update_price(self, price: float) -> None:
        """Update mark price and unrealized P&L."""
        self.current_price = price
        self.unrealized_pnl = self.quantity * (price - self.avg_entry_price)
        # Track MFE/MAE
        if self.unrealized_pnl > self.max_favorable:
            self.max_favorable = self.unrealized_pnl
        if self.unrealized_pnl < -self.max_adverse:
            self.max_adverse = -self.unrealized_pnl

    def apply_fill(self, side: Side, quantity: float, price: float, commission: float) -> float:
        """Apply a fill and return realized P&L from any close."""
        realized = 0.0
        fill_qty = quantity if side == Side.BUY else -quantity

        if (self.quantity > 0 and fill_qty < 0) or (self.quantity < 0 and fill_qty > 0):
            # Closing (partially or fully)
            close_qty = min(abs(fill_qty), abs(self.quantity))
            sign = 1 if self.quantity > 0 else -1
            realized = sign * close_qty * (price - self.avg_entry_price)
            self.realized_pnl += realized

            remaining = abs(self.quantity) - close_qty
            if remaining < 1e-12:
                # Fully closed, may have remainder on other side
                new_qty = fill_qty + self.quantity
                if abs(new_qty) > 1e-12:
                    self.avg_entry_price = price
                self.quantity = new_qty
            else:
                self.quantity = sign * remaining
        else:
            # Opening or adding
            old_notional = abs(self.quantity) * self.avg_entry_price
            new_notional = quantity * price
            total_qty = abs(self.quantity) + quantity
            if total_qty > 0:
                self.avg_entry_price = (old_notional + new_notional) / total_qty
            self.quantity += fill_qty

        self.commission_paid += commission
        self.trade_count += 1
        self.last_update_ts = time.time()

        return realized


@dataclass
class SimTrade:
    """A completed round-trip trade."""
    trade_id: str
    instrument_id: str
    strategy_id: str
    side: str                   # "long" or "short"
    entry_price: float
    exit_price: float
    quantity: float
    pnl: float
    commission: float
    funding: float
    net_pnl: float
    entry_ts: float
    exit_ts: float
    holding_bars: int
    max_favorable_excursion: float
    max_adverse_excursion: float
    entry_reason: str = ""
    exit_reason: str = ""
    regime_at_entry: str = ""
    z_score_at_entry: float = 0.0

    @property
    def return_pct(self) -> float:
        if self.entry_price == 0:
            return 0.0
        if self.side == "long":
            return (self.exit_price - self.entry_price) / self.entry_price
        return (self.entry_price - self.exit_price) / self.entry_price

    @property
    def is_winner(self) -> bool:
        return self.net_pnl > 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "trade_id": self.trade_id,
            "instrument": self.instrument_id,
            "strategy": self.strategy_id,
            "side": self.side,
            "entry": round(self.entry_price, 4),
            "exit": round(self.exit_price, 4),
            "qty": round(self.quantity, 6),
            "pnl": round(self.pnl, 4),
            "net_pnl": round(self.net_pnl, 4),
            "return_pct": round(self.return_pct * 100, 2),
            "holding_bars": self.holding_bars,
            "mfe": round(self.max_favorable_excursion, 4),
            "mae": round(self.max_adverse_excursion, 4),
            "regime": self.regime_at_entry,
        }


# ── Commission and Slippage Models ────────────────────────────────────────


class CommissionModel:
    """Fee model supporting tiered maker/taker rates."""

    def __init__(
        self,
        maker_rate: float = 0.0002,
        taker_rate: float = 0.0005,
        min_commission: float = 0.0,
    ) -> None:
        self.maker_rate = maker_rate
        self.taker_rate = taker_rate
        self.min_commission = min_commission

    def compute(self, notional: float, is_maker: bool = False) -> float:
        rate = self.maker_rate if is_maker else self.taker_rate
        return max(self.min_commission, notional * rate)


class SlippageModel:
    """Realistic slippage model based on volatility and size."""

    def __init__(
        self,
        base_slippage_bps: float = 1.0,
        volume_impact_factor: float = 0.1,
        volatility_factor: float = 2.0,
    ) -> None:
        self.base_slippage_bps = base_slippage_bps
        self.volume_impact_factor = volume_impact_factor
        self.volatility_factor = volatility_factor

    def compute(
        self,
        price: float,
        quantity: float,
        bar_volume: float,
        bar_range_pct: float,
    ) -> float:
        """Compute slippage in price units."""
        # Base slippage
        base = price * self.base_slippage_bps / 10000

        # Volume impact: larger orders relative to volume get more slippage
        notional = abs(quantity) * price
        volume_notional = bar_volume * price if bar_volume > 0 else 1e10
        participation = notional / volume_notional
        volume_slip = price * participation * self.volume_impact_factor

        # Volatility impact: higher volatility means more slippage
        vol_slip = price * bar_range_pct * self.volatility_factor / 100

        return base + volume_slip + vol_slip


# ── Portfolio Tracker ──────────────────────────────────────────────────────


class PortfolioTracker:
    """Tracks portfolio-level metrics during simulation."""

    def __init__(self, initial_capital: float = 10000.0) -> None:
        self.initial_capital = initial_capital
        self.cash = initial_capital
        self.equity_curve: list[float] = [initial_capital]
        self.returns: list[float] = []
        self.timestamps: list[float] = []
        self.drawdown_curve: list[float] = [0.0]
        self.peak_equity: float = initial_capital
        self.max_drawdown: float = 0.0
        self.total_commission: float = 0.0
        self.total_funding: float = 0.0
        self.total_slippage: float = 0.0

    def update(
        self,
        timestamp: float,
        positions: dict[str, SimPosition],
    ) -> None:
        """Update portfolio state after each bar."""
        unrealized = sum(p.unrealized_pnl for p in positions.values() if p.is_open)
        equity = self.cash + unrealized

        # Return
        prev_equity = self.equity_curve[-1] if self.equity_curve else self.initial_capital
        ret = (equity - prev_equity) / max(prev_equity, 1) if prev_equity > 0 else 0

        self.equity_curve.append(equity)
        self.returns.append(ret)
        self.timestamps.append(timestamp)

        # Drawdown
        if equity > self.peak_equity:
            self.peak_equity = equity
        dd = (self.peak_equity - equity) / self.peak_equity if self.peak_equity > 0 else 0
        self.drawdown_curve.append(dd)
        if dd > self.max_drawdown:
            self.max_drawdown = dd

    @property
    def final_equity(self) -> float:
        return self.equity_curve[-1] if self.equity_curve else self.initial_capital

    @property
    def total_return(self) -> float:
        return (self.final_equity - self.initial_capital) / self.initial_capital

    @property
    def sharpe(self) -> float:
        if len(self.returns) < 10:
            return 0.0
        arr = np.array(self.returns)
        std = float(np.std(arr))
        if std == 0:
            return 0.0
        return float(np.mean(arr) / std * np.sqrt(252))

    @property
    def sortino(self) -> float:
        if len(self.returns) < 10:
            return 0.0
        arr = np.array(self.returns)
        downside = arr[arr < 0]
        if len(downside) < 2:
            return 0.0
        down_std = float(np.std(downside))
        if down_std == 0:
            return 0.0
        return float(np.mean(arr) / down_std * np.sqrt(252))

    @property
    def calmar(self) -> float:
        if self.max_drawdown == 0:
            return 0.0
        annual_return = self.total_return * (252 / max(len(self.returns), 1))
        return annual_return / self.max_drawdown

    @property
    def omega(self) -> float:
        """Omega ratio at threshold 0."""
        if not self.returns:
            return 0.0
        arr = np.array(self.returns)
        gains = float(np.sum(arr[arr > 0]))
        losses = float(np.abs(np.sum(arr[arr < 0])))
        return gains / max(losses, 1e-10)

    def to_dict(self) -> dict[str, Any]:
        return {
            "initial_capital": self.initial_capital,
            "final_equity": round(self.final_equity, 2),
            "total_return_pct": round(self.total_return * 100, 2),
            "sharpe": round(self.sharpe, 4),
            "sortino": round(self.sortino, 4),
            "calmar": round(self.calmar, 4),
            "omega": round(self.omega, 4),
            "max_drawdown_pct": round(self.max_drawdown * 100, 2),
            "total_commission": round(self.total_commission, 4),
            "total_funding": round(self.total_funding, 4),
            "total_slippage": round(self.total_slippage, 4),
            "num_bars": len(self.returns),
        }


# ── Strategy Interface ─────────────────────────────────────────────────────


class BacktestStrategy:
    """Base class for backtesting strategies.

    Subclasses implement on_bar() to generate orders based on
    current market state and portfolio.
    """

    name: str = "base_strategy"

    def on_init(self, context: dict[str, Any]) -> None:
        """Called once before the backtest starts."""

    def on_bar(
        self,
        bars: dict[str, Bar],
        positions: dict[str, SimPosition],
        portfolio: PortfolioTracker,
        context: dict[str, Any],
    ) -> list[SimOrder]:
        """Process new bars and return orders."""
        return []

    def on_trade(self, trade: SimTrade) -> None:
        """Called when a round-trip trade completes."""

    def on_end(self, portfolio: PortfolioTracker, trades: list[SimTrade]) -> None:
        """Called after backtest completes."""


class SpreadMeanRevStrategy(BacktestStrategy):
    """Mean-reversion strategy on spread z-score for backtesting."""

    name = "spread_mean_reversion"

    def __init__(
        self,
        instrument_a: str,
        instrument_b: str,
        hedge_ratio: float = 1.0,
        entry_z: float = 2.0,
        exit_z: float = 0.5,
        stop_z: float = 4.0,
        lookback: int = 60,
        position_size: float = 0.02,
    ) -> None:
        self.inst_a = instrument_a
        self.inst_b = instrument_b
        self.hedge_ratio = hedge_ratio
        self.entry_z = entry_z
        self.exit_z = exit_z
        self.stop_z = stop_z
        self.lookback = lookback
        self.position_size = position_size
        self._spread_history: list[float] = []
        self._order_counter = 0
        self._in_position = False
        self._position_side = ""

    def on_bar(
        self,
        bars: dict[str, Bar],
        positions: dict[str, SimPosition],
        portfolio: PortfolioTracker,
        context: dict[str, Any],
    ) -> list[SimOrder]:
        bar_a = bars.get(self.inst_a)
        bar_b = bars.get(self.inst_b)
        if not bar_a or not bar_b:
            return []

        # Compute spread
        spread = bar_a.close - self.hedge_ratio * bar_b.close
        self._spread_history.append(spread)

        if len(self._spread_history) < self.lookback:
            return []

        window = self._spread_history[-self.lookback:]
        mean = np.mean(window)
        std = np.std(window)
        if std == 0:
            return []

        z_score = (spread - mean) / std
        context["z_score"] = z_score

        orders: list[SimOrder] = []

        pos_a = positions.get(self.inst_a)
        has_position = pos_a and pos_a.is_open

        if not has_position:
            # Entry signals
            equity = portfolio.final_equity
            notional = equity * self.position_size
            qty_a = notional / bar_a.close
            qty_b = qty_a * self.hedge_ratio * bar_a.close / bar_b.close

            if z_score > self.entry_z:
                # Spread is high -> short A, long B (expect convergence)
                self._order_counter += 1
                orders.append(SimOrder(
                    order_id=f"BT-{self._order_counter}",
                    instrument_id=self.inst_a,
                    side=Side.SELL,
                    quantity=qty_a,
                    tag="entry_short_spread",
                    strategy_id=self.name,
                    timestamp=bar_a.timestamp,
                ))
                self._order_counter += 1
                orders.append(SimOrder(
                    order_id=f"BT-{self._order_counter}",
                    instrument_id=self.inst_b,
                    side=Side.BUY,
                    quantity=qty_b,
                    tag="entry_long_hedge",
                    strategy_id=self.name,
                    timestamp=bar_b.timestamp,
                ))
                self._in_position = True
                self._position_side = "short_spread"

            elif z_score < -self.entry_z:
                # Spread is low -> long A, short B
                self._order_counter += 1
                orders.append(SimOrder(
                    order_id=f"BT-{self._order_counter}",
                    instrument_id=self.inst_a,
                    side=Side.BUY,
                    quantity=qty_a,
                    tag="entry_long_spread",
                    strategy_id=self.name,
                    timestamp=bar_a.timestamp,
                ))
                self._order_counter += 1
                orders.append(SimOrder(
                    order_id=f"BT-{self._order_counter}",
                    instrument_id=self.inst_b,
                    side=Side.SELL,
                    quantity=qty_b,
                    tag="entry_short_hedge",
                    strategy_id=self.name,
                    timestamp=bar_b.timestamp,
                ))
                self._in_position = True
                self._position_side = "long_spread"

        else:
            # Exit signals
            should_exit = False
            reason = ""

            if abs(z_score) < self.exit_z:
                should_exit = True
                reason = "mean_reversion"
            elif abs(z_score) > self.stop_z:
                should_exit = True
                reason = "stop_loss"

            if should_exit:
                for inst_id, pos in positions.items():
                    if pos.is_open:
                        exit_side = Side.SELL if pos.is_long else Side.BUY
                        self._order_counter += 1
                        orders.append(SimOrder(
                            order_id=f"BT-{self._order_counter}",
                            instrument_id=inst_id,
                            side=exit_side,
                            quantity=abs(pos.quantity),
                            tag=f"exit_{reason}",
                            strategy_id=self.name,
                            timestamp=bar_a.timestamp,
                        ))
                self._in_position = False
                self._position_side = ""

        return orders


# ── Backtest Engine ────────────────────────────────────────────────────────


@dataclass
class BacktestConfig:
    """Configuration for a backtest run."""
    initial_capital: float = 10000.0
    commission_model: CommissionModel = field(default_factory=CommissionModel)
    slippage_model: SlippageModel = field(default_factory=SlippageModel)
    max_position_notional: float = 5000.0
    max_portfolio_leverage: float = 3.0
    funding_interval_bars: int = 8     # Apply funding every N bars (8h)
    risk_free_rate: float = 0.0
    warmup_bars: int = 0


class EventDrivenBacktester:
    """
    Event-driven backtesting engine with realistic simulation.

    Processes bars sequentially, fills orders with slippage/commission,
    tracks positions and portfolio P&L, enforces risk limits, and
    generates comprehensive analytics.

    Parameters:
        config: Backtest configuration
        strategies: List of strategies to run
    """

    def __init__(
        self,
        config: BacktestConfig | None = None,
        strategies: list[BacktestStrategy] | None = None,
    ) -> None:
        self.config = config or BacktestConfig()
        self.strategies = strategies or []
        self._portfolio = PortfolioTracker(self.config.initial_capital)
        self._positions: dict[str, SimPosition] = {}
        self._pending_orders: list[SimOrder] = []
        self._filled_orders: list[SimOrder] = []
        self._trades: list[SimTrade] = []
        self._trade_counter: int = 0
        self._bar_count: int = 0
        self._context: dict[str, Any] = {}

        # Entry tracking for round-trip trade construction
        self._entry_tracker: dict[str, dict[str, Any]] = {}

    def add_strategy(self, strategy: BacktestStrategy) -> None:
        self.strategies.append(strategy)

    def run(
        self,
        data: dict[str, list[Bar]],
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> BacktestReport:
        """Run the backtest on historical bar data.

        Args:
            data: Dict of instrument_id -> list of bars (must be aligned)
            progress_callback: Optional callback(current_bar, total_bars)

        Returns:
            Comprehensive BacktestReport
        """
        if not data:
            return BacktestReport()

        # Determine number of bars (use shortest series)
        n_bars = min(len(bars) for bars in data.values())
        instruments = list(data.keys())

        # Initialize strategies
        self._context = {
            "instruments": instruments,
            "n_bars": n_bars,
            "config": self.config,
        }
        for strategy in self.strategies:
            strategy.on_init(self._context)

        logger.info("backtest_start", instruments=instruments, bars=n_bars)
        start_time = time.time()

        for i in range(n_bars):
            # Build current bar snapshot
            current_bars: dict[str, Bar] = {}
            for inst_id in instruments:
                if i < len(data[inst_id]):
                    current_bars[inst_id] = data[inst_id][i]

            self._bar_count += 1

            # Update position mark prices
            for inst_id, bar in current_bars.items():
                if inst_id in self._positions:
                    self._positions[inst_id].update_price(bar.close)

            # Apply funding periodically
            if self._bar_count % self.config.funding_interval_bars == 0:
                self._apply_funding(current_bars)

            # Skip warmup period
            if self._bar_count <= self.config.warmup_bars:
                self._portfolio.update(
                    current_bars[instruments[0]].timestamp if current_bars else 0,
                    self._positions,
                )
                continue

            # Fill pending orders
            self._fill_orders(current_bars)

            # Run strategies
            for strategy in self.strategies:
                new_orders = strategy.on_bar(
                    current_bars, self._positions, self._portfolio, self._context,
                )
                if new_orders:
                    # Risk check before accepting orders
                    accepted = self._risk_check_orders(new_orders, current_bars)
                    self._pending_orders.extend(accepted)

            # Fill new market orders immediately
            self._fill_orders(current_bars)

            # Update portfolio
            ts = current_bars[instruments[0]].timestamp if current_bars else 0
            self._portfolio.update(ts, self._positions)

            if progress_callback and i % 100 == 0:
                progress_callback(i, n_bars)

        # Close any remaining positions at last price
        self._close_all_positions(
            {inst_id: data[inst_id][-1] for inst_id in instruments if data[inst_id]}
        )

        elapsed = time.time() - start_time

        # Notify strategies
        for strategy in self.strategies:
            strategy.on_end(self._portfolio, self._trades)

        logger.info(
            "backtest_complete",
            bars=n_bars,
            trades=len(self._trades),
            elapsed_s=round(elapsed, 2),
            final_equity=round(self._portfolio.final_equity, 2),
        )

        return self._build_report(elapsed)

    def _fill_orders(self, bars: dict[str, Bar]) -> None:
        """Attempt to fill pending orders against current bars."""
        remaining: list[SimOrder] = []

        for order in self._pending_orders:
            bar = bars.get(order.instrument_id)
            if not bar:
                remaining.append(order)
                continue

            can_fill = False
            fill_price = 0.0

            if order.order_type == OrderType.MARKET:
                can_fill = True
                fill_price = bar.close
            elif order.order_type == OrderType.LIMIT:
                if order.side == Side.BUY and bar.low <= order.limit_price:
                    can_fill = True
                    fill_price = min(order.limit_price, bar.close)
                elif order.side == Side.SELL and bar.high >= order.limit_price:
                    can_fill = True
                    fill_price = max(order.limit_price, bar.close)
            elif order.order_type == OrderType.STOP:
                if order.side == Side.SELL and bar.low <= order.stop_price:
                    can_fill = True
                    fill_price = order.stop_price
                elif order.side == Side.BUY and bar.high >= order.stop_price:
                    can_fill = True
                    fill_price = order.stop_price

            if can_fill:
                self._execute_fill(order, fill_price, bar)
            else:
                remaining.append(order)

        self._pending_orders = remaining

    def _execute_fill(self, order: SimOrder, price: float, bar: Bar) -> None:
        """Execute a fill with slippage and commission."""
        # Apply slippage
        bar_range_pct = (bar.bar_range / bar.close * 100) if bar.close > 0 else 0.1
        slippage = self.config.slippage_model.compute(
            price, order.quantity, bar.volume, bar_range_pct,
        )
        if order.side == Side.BUY:
            fill_price = price + slippage
        else:
            fill_price = price - slippage

        # Commission
        notional = order.quantity * fill_price
        commission = self.config.commission_model.compute(notional)

        # Update order
        order.filled = True
        order.fill_price = fill_price
        order.fill_ts = bar.timestamp
        order.commission = commission
        order.slippage = slippage * order.quantity
        self._filled_orders.append(order)

        # Update position
        inst_id = order.instrument_id
        if inst_id not in self._positions:
            self._positions[inst_id] = SimPosition(
                instrument_id=inst_id,
                entry_ts=bar.timestamp,
            )

        pos = self._positions[inst_id]
        was_open = pos.is_open
        old_qty = pos.quantity

        realized = pos.apply_fill(order.side, order.quantity, fill_price, commission)

        # Update cash
        if order.side == Side.BUY:
            self._portfolio.cash -= notional + commission
        else:
            self._portfolio.cash += notional - commission

        self._portfolio.total_commission += commission
        self._portfolio.total_slippage += order.slippage

        # Track completed trades (round-trips)
        if was_open and not pos.is_open:
            # Position closed - record trade
            entry_info = self._entry_tracker.pop(inst_id, {})
            self._trade_counter += 1
            trade = SimTrade(
                trade_id=f"T-{self._trade_counter:06d}",
                instrument_id=inst_id,
                strategy_id=order.strategy_id,
                side="long" if old_qty > 0 else "short",
                entry_price=entry_info.get("price", pos.avg_entry_price),
                exit_price=fill_price,
                quantity=abs(old_qty),
                pnl=realized,
                commission=pos.commission_paid,
                funding=pos.funding_paid,
                net_pnl=realized - pos.commission_paid - pos.funding_paid,
                entry_ts=entry_info.get("ts", pos.entry_ts),
                exit_ts=bar.timestamp,
                holding_bars=entry_info.get("bars_held", 0),
                max_favorable_excursion=pos.max_favorable,
                max_adverse_excursion=pos.max_adverse,
                entry_reason=entry_info.get("reason", ""),
                exit_reason=order.tag,
                regime_at_entry=entry_info.get("regime", ""),
                z_score_at_entry=entry_info.get("z_score", 0),
            )
            self._trades.append(trade)
            for strategy in self.strategies:
                strategy.on_trade(trade)

            # Reset position tracking
            pos.max_favorable = 0
            pos.max_adverse = 0
            pos.commission_paid = 0
            pos.funding_paid = 0

        elif not was_open and pos.is_open:
            # New position opened
            self._entry_tracker[inst_id] = {
                "price": fill_price,
                "ts": bar.timestamp,
                "bars_held": 0,
                "reason": order.tag,
                "regime": self._context.get("regime", ""),
                "z_score": self._context.get("z_score", 0),
            }

    def _apply_funding(self, bars: dict[str, Bar]) -> None:
        """Apply funding rate payments to open positions."""
        for inst_id, pos in self._positions.items():
            if not pos.is_open:
                continue
            bar = bars.get(inst_id)
            if not bar or bar.funding_rate == 0:
                continue

            funding_payment = pos.quantity * pos.current_price * bar.funding_rate
            pos.funding_paid += abs(funding_payment)
            self._portfolio.cash -= funding_payment
            self._portfolio.total_funding += abs(funding_payment)

    def _risk_check_orders(
        self,
        orders: list[SimOrder],
        bars: dict[str, Bar],
    ) -> list[SimOrder]:
        """Filter orders that would violate risk limits."""
        accepted = []
        for order in orders:
            bar = bars.get(order.instrument_id)
            if not bar:
                continue

            new_notional = order.quantity * bar.close
            current_total = sum(p.notional for p in self._positions.values() if p.is_open)
            equity = self._portfolio.final_equity

            # Check individual position limit
            if new_notional > self.config.max_position_notional:
                continue

            # Check portfolio leverage
            if (current_total + new_notional) / max(equity, 1) > self.config.max_portfolio_leverage:
                continue

            accepted.append(order)

        return accepted

    def _close_all_positions(self, bars: dict[str, Bar]) -> None:
        """Close all remaining positions at end of backtest."""
        for inst_id, pos in list(self._positions.items()):
            if pos.is_open:
                bar = bars.get(inst_id)
                if bar:
                    side = Side.SELL if pos.is_long else Side.BUY
                    order = SimOrder(
                        order_id=f"BT-CLOSE-{inst_id}",
                        instrument_id=inst_id,
                        side=side,
                        quantity=abs(pos.quantity),
                        tag="end_of_backtest",
                    )
                    self._execute_fill(order, bar.close, bar)

    def _build_report(self, elapsed_s: float) -> BacktestReport:
        """Build comprehensive backtest report."""
        return BacktestReport(
            portfolio=self._portfolio.to_dict(),
            trades=self._trades,
            equity_curve=self._portfolio.equity_curve,
            drawdown_curve=self._portfolio.drawdown_curve,
            returns=self._portfolio.returns,
            trade_analytics=self._compute_trade_analytics(),
            elapsed_s=elapsed_s,
            bar_count=self._bar_count,
        )

    def _compute_trade_analytics(self) -> dict[str, Any]:
        """Compute detailed trade analytics."""
        if not self._trades:
            return {}

        pnls = [t.net_pnl for t in self._trades]
        winners = [t for t in self._trades if t.is_winner]
        losers = [t for t in self._trades if not t.is_winner]
        win_pnls = [t.net_pnl for t in winners]
        loss_pnls = [t.net_pnl for t in losers]

        # Streak analysis
        max_win_streak = 0
        max_loss_streak = 0
        current_streak = 0
        for t in self._trades:
            if t.is_winner:
                current_streak = max(1, current_streak + 1) if current_streak > 0 else 1
                max_win_streak = max(max_win_streak, current_streak)
            else:
                current_streak = min(-1, current_streak - 1) if current_streak < 0 else -1
                max_loss_streak = max(max_loss_streak, abs(current_streak))

        # Holding time
        holding_bars = [t.holding_bars for t in self._trades]

        # By strategy
        by_strategy: dict[str, dict[str, Any]] = defaultdict(
            lambda: {"trades": 0, "pnl": 0, "winners": 0}
        )
        for t in self._trades:
            s = by_strategy[t.strategy_id]
            s["trades"] += 1
            s["pnl"] += t.net_pnl
            if t.is_winner:
                s["winners"] += 1

        return {
            "total_trades": len(self._trades),
            "winners": len(winners),
            "losers": len(losers),
            "win_rate": round(len(winners) / max(len(self._trades), 1), 4),
            "avg_pnl": round(float(np.mean(pnls)), 4),
            "avg_win": round(float(np.mean(win_pnls)), 4) if win_pnls else 0,
            "avg_loss": round(float(np.mean(loss_pnls)), 4) if loss_pnls else 0,
            "profit_factor": round(
                sum(win_pnls) / max(abs(sum(loss_pnls)), 0.01), 4
            ) if win_pnls and loss_pnls else 0,
            "expectancy": round(float(np.mean(pnls)), 4),
            "max_win": round(max(pnls), 4) if pnls else 0,
            "max_loss": round(min(pnls), 4) if pnls else 0,
            "max_win_streak": max_win_streak,
            "max_loss_streak": max_loss_streak,
            "avg_holding_bars": round(float(np.mean(holding_bars)), 1) if holding_bars else 0,
            "total_commission": round(sum(t.commission for t in self._trades), 4),
            "total_funding": round(sum(t.funding for t in self._trades), 4),
            "by_strategy": {
                name: {
                    "trades": s["trades"],
                    "pnl": round(s["pnl"], 4),
                    "win_rate": round(s["winners"] / max(s["trades"], 1), 4),
                }
                for name, s in by_strategy.items()
            },
        }


@dataclass
class BacktestReport:
    """Comprehensive backtest report."""
    portfolio: dict[str, Any] = field(default_factory=dict)
    trades: list[SimTrade] = field(default_factory=list)
    equity_curve: list[float] = field(default_factory=list)
    drawdown_curve: list[float] = field(default_factory=list)
    returns: list[float] = field(default_factory=list)
    trade_analytics: dict[str, Any] = field(default_factory=dict)
    elapsed_s: float = 0.0
    bar_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "portfolio": self.portfolio,
            "trade_analytics": self.trade_analytics,
            "elapsed_s": round(self.elapsed_s, 2),
            "bars_processed": self.bar_count,
            "trades_count": len(self.trades),
        }

    def trade_list(self, n: int = 50) -> list[dict[str, Any]]:
        """Get recent trades as dicts."""
        return [t.to_dict() for t in self.trades[-n:]]

    def rolling_sharpe(self, window: int = 60) -> list[float]:
        """Compute rolling Sharpe ratio."""
        if len(self.returns) < window:
            return []
        arr = np.array(self.returns)
        rolling = []
        for i in range(window, len(arr)):
            w = arr[i - window:i]
            std = float(np.std(w))
            if std > 0:
                rolling.append(float(np.mean(w) / std * np.sqrt(252)))
            else:
                rolling.append(0.0)
        return rolling

    def monthly_returns(self) -> list[dict[str, Any]]:
        """Aggregate returns by month (approximate, assuming daily bars)."""
        if len(self.returns) < 21:
            return []

        months = []
        for start in range(0, len(self.returns), 21):
            month_rets = self.returns[start:start + 21]
            cum_ret = 1.0
            for r in month_rets:
                cum_ret *= (1 + r)
            months.append({
                "period": start // 21 + 1,
                "return_pct": round((cum_ret - 1) * 100, 2),
                "bars": len(month_rets),
            })
        return months
