"""Market data models — instruments, ticks, order books, funding rates."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


# ---------------------------------------------------------------------------
# Instrument
# ---------------------------------------------------------------------------

class InstrumentType(str, Enum):
    """Supported instrument types on Hyperliquid + Binance."""
    PERP = "perp"
    SPOT = "spot"
    OPTION = "option"


@dataclass(frozen=True, slots=True)
class Instrument:
    """Unique identifier for a tradeable instrument."""
    symbol: str                           # e.g. "BTC", "ETH"
    venue: str = "hyperliquid"            # "hyperliquid" | "binance" | ...
    instrument_type: InstrumentType = InstrumentType.PERP
    base_currency: str = ""
    quote_currency: str = "USDC"
    tick_size: float = 0.01               # price precision
    lot_size: float = 0.001               # qty precision
    min_notional: float = 10.0            # minimum order value
    max_leverage: float = 50.0
    maker_fee: float = -0.0002            # negative = rebate
    taker_fee: float = 0.0005

    @property
    def id(self) -> str:
        return f"{self.venue}:{self.symbol}-{self.instrument_type.value}"

    def __post_init__(self) -> None:
        if not self.base_currency:
            object.__setattr__(self, "base_currency", self.symbol)


# ---------------------------------------------------------------------------
# Quote Tick
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class QuoteTick:
    """Best bid/ask snapshot — primary data for spread computation."""
    instrument_id: str
    bid: float
    ask: float
    bid_size: float = 0.0
    ask_size: float = 0.0
    ts_event: float = 0.0      # exchange timestamp (epoch seconds)
    ts_recv: float = 0.0       # local receive timestamp

    def __post_init__(self) -> None:
        if self.ts_recv == 0.0:
            self.ts_recv = time.time()

    @property
    def mid(self) -> float:
        return (self.bid + self.ask) / 2.0

    @property
    def spread_bps(self) -> float:
        """Bid-ask spread in basis points."""
        if self.mid == 0:
            return 0.0
        return ((self.ask - self.bid) / self.mid) * 10_000

    @property
    def imbalance(self) -> float:
        """Order book imbalance at top of book: +1 = all bid, -1 = all ask."""
        total = self.bid_size + self.ask_size
        if total == 0:
            return 0.0
        return (self.bid_size - self.ask_size) / total


# ---------------------------------------------------------------------------
# Trade Tick
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class TradeTick:
    """Single trade execution from the exchange feed."""
    instrument_id: str
    price: float
    size: float
    side: str = "unknown"      # "buy" | "sell" | "unknown"
    trade_id: str = ""
    ts_event: float = 0.0
    ts_recv: float = 0.0

    def __post_init__(self) -> None:
        if self.ts_recv == 0.0:
            self.ts_recv = time.time()

    @property
    def notional(self) -> float:
        return self.price * self.size


# ---------------------------------------------------------------------------
# Order Book
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class OrderBookLevel:
    """Single price level in the order book."""
    price: float
    size: float
    count: int = 1   # number of orders at this level


@dataclass(slots=True)
class OrderBookSnapshot:
    """L2 order book snapshot with configurable depth."""
    instrument_id: str
    bids: list[OrderBookLevel] = field(default_factory=list)
    asks: list[OrderBookLevel] = field(default_factory=list)
    ts_event: float = 0.0
    ts_recv: float = 0.0
    sequence: int = 0

    def __post_init__(self) -> None:
        if self.ts_recv == 0.0:
            self.ts_recv = time.time()

    @property
    def best_bid(self) -> float:
        return self.bids[0].price if self.bids else 0.0

    @property
    def best_ask(self) -> float:
        return self.asks[0].price if self.asks else 0.0

    @property
    def mid(self) -> float:
        bb, ba = self.best_bid, self.best_ask
        if bb == 0 or ba == 0:
            return bb or ba
        return (bb + ba) / 2.0

    @property
    def spread_bps(self) -> float:
        m = self.mid
        if m == 0:
            return 0.0
        return ((self.best_ask - self.best_bid) / m) * 10_000

    def bid_depth(self, levels: int = 5) -> float:
        """Total bid size up to N levels."""
        return sum(lvl.size for lvl in self.bids[:levels])

    def ask_depth(self, levels: int = 5) -> float:
        """Total ask size up to N levels."""
        return sum(lvl.size for lvl in self.asks[:levels])

    def imbalance(self, levels: int = 5) -> float:
        """Volume-weighted imbalance across N levels: +1 = all bid, -1 = all ask."""
        bd = self.bid_depth(levels)
        ad = self.ask_depth(levels)
        total = bd + ad
        if total == 0:
            return 0.0
        return (bd - ad) / total

    def vwap_bid(self, levels: int = 5) -> float:
        """Volume-weighted average bid price across N levels."""
        sliced = self.bids[:levels]
        total_size = sum(lvl.size for lvl in sliced)
        if total_size == 0:
            return 0.0
        return sum(lvl.price * lvl.size for lvl in sliced) / total_size

    def vwap_ask(self, levels: int = 5) -> float:
        """Volume-weighted average ask price across N levels."""
        sliced = self.asks[:levels]
        total_size = sum(lvl.size for lvl in sliced)
        if total_size == 0:
            return 0.0
        return sum(lvl.price * lvl.size for lvl in sliced) / total_size

    def to_quote_tick(self) -> QuoteTick:
        return QuoteTick(
            instrument_id=self.instrument_id,
            bid=self.best_bid,
            ask=self.best_ask,
            bid_size=self.bids[0].size if self.bids else 0.0,
            ask_size=self.asks[0].size if self.asks else 0.0,
            ts_event=self.ts_event,
            ts_recv=self.ts_recv,
        )


# ---------------------------------------------------------------------------
# Funding Rate
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class FundingRate:
    """Periodic funding rate for perpetual contracts."""
    instrument_id: str
    rate: float                       # e.g. 0.0001 = 0.01%
    predicted_rate: float = 0.0       # next period prediction
    interval_hours: float = 1.0       # Hyperliquid = 1h, Binance = 8h
    ts_event: float = 0.0
    venue: str = "hyperliquid"

    @property
    def annualized_rate(self) -> float:
        """Annualized funding rate assuming continuous compounding."""
        periods_per_year = 8760 / self.interval_hours  # hours in a year
        return self.rate * periods_per_year

    @property
    def hourly_rate(self) -> float:
        """Normalized to hourly rate regardless of interval."""
        return self.rate / self.interval_hours

    def carry_pnl(self, position_notional: float) -> float:
        """P&L from a single funding period on given notional.
        Positive rate + short = earn; positive rate + long = pay."""
        return -position_notional * self.rate  # short earns when rate > 0

    def is_anomalous(self, threshold: float = 0.001) -> bool:
        """Flag if absolute rate exceeds threshold (e.g. 0.1%)."""
        return abs(self.rate) > threshold


# ---------------------------------------------------------------------------
# Candle / OHLCV Bar
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class CandleBar:
    """OHLCV candle bar for historical data."""
    instrument_id: str
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0
    ts_open: float = 0.0
    ts_close: float = 0.0
    interval: str = "1h"  # "1m", "5m", "15m", "1h", "4h", "1d"
    trades_count: int = 0
    vwap: float = 0.0
    turnover: float = 0.0   # volume * avg price

    @property
    def body_range(self) -> float:
        return abs(self.close - self.open)

    @property
    def full_range(self) -> float:
        return self.high - self.low

    @property
    def is_bullish(self) -> bool:
        return self.close >= self.open

    def to_dict(self) -> dict[str, Any]:
        return {
            "instrument_id": self.instrument_id,
            "open": self.open,
            "high": self.high,
            "low": self.low,
            "close": self.close,
            "volume": self.volume,
            "ts_open": self.ts_open,
            "ts_close": self.ts_close,
            "interval": self.interval,
        }
