"""Data pipeline — unified stream processing, normalization, and routing.

Provides a configurable data pipeline that connects raw market data
feeds to strategy consumers. Handles normalization, validation,
enrichment, and fan-out.

Features:
- Multi-stage pipeline processing (ingest → validate → normalize → enrich → route)
- Schema validation and data quality gates
- Cross-venue price normalization
- Real-time data enrichment (spreads, returns, vol)
- Fan-out to multiple consumers with backpressure
- Pipeline metrics and monitoring
- Replay support from tick database
- Configurable filters and transformations
"""

from __future__ import annotations

import asyncio
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Coroutine

import numpy as np
import structlog

logger = structlog.get_logger(__name__)


class DataType(Enum):
    """Types of market data flowing through the pipeline."""
    QUOTE = "quote"
    TRADE = "trade"
    BOOK = "book"
    FUNDING = "funding"
    CANDLE = "candle"
    LIQUIDATION = "liquidation"
    OI = "open_interest"


class PipelineStage(Enum):
    """Pipeline processing stages."""
    INGEST = "ingest"
    VALIDATE = "validate"
    NORMALIZE = "normalize"
    ENRICH = "enrich"
    FILTER = "filter"
    ROUTE = "route"


@dataclass(slots=True)
class MarketEvent:
    """Normalized market data event flowing through the pipeline."""
    event_id: str
    data_type: DataType
    instrument_id: str
    venue: str
    ts_exchange: float         # Exchange timestamp
    ts_recv: float             # Local receive timestamp
    ts_processed: float = 0.0  # Pipeline processing timestamp
    data: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def latency_ms(self) -> float:
        """End-to-end latency in milliseconds."""
        if self.ts_exchange > 0 and self.ts_processed > 0:
            return (self.ts_processed - self.ts_exchange) * 1000
        return 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "type": self.data_type.value,
            "instrument_id": self.instrument_id,
            "venue": self.venue,
            "ts_exchange": self.ts_exchange,
            "ts_recv": self.ts_recv,
            "latency_ms": round(self.latency_ms, 2),
            "data": self.data,
        }


@dataclass(slots=True)
class PipelineMetrics:
    """Metrics for a pipeline stage."""
    stage: str
    events_processed: int = 0
    events_dropped: int = 0
    events_errored: int = 0
    avg_processing_us: float = 0.0  # Microseconds
    max_processing_us: float = 0.0
    last_event_ts: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "processed": self.events_processed,
            "dropped": self.events_dropped,
            "errored": self.events_errored,
            "avg_proc_us": round(self.avg_processing_us, 1),
            "max_proc_us": round(self.max_processing_us, 1),
        }


@dataclass
class ConsumerConfig:
    """Configuration for a pipeline consumer."""
    consumer_id: str
    data_types: list[DataType] = field(default_factory=lambda: list(DataType))
    instruments: list[str] | None = None   # None = all instruments
    venues: list[str] | None = None        # None = all venues
    max_queue_size: int = 5000
    drop_on_backpressure: bool = True


class DataValidator:
    """Validates market data events."""

    def __init__(
        self,
        max_price: float = 1_000_000,
        max_quantity: float = 1_000_000,
        max_age_seconds: float = 60.0,
        min_price: float = 0.0,
    ) -> None:
        self.max_price = max_price
        self.max_quantity = max_quantity
        self.max_age = max_age_seconds
        self.min_price = min_price
        self._stats = {"valid": 0, "invalid": 0, "reasons": defaultdict(int)}

    def validate(self, event: MarketEvent) -> tuple[bool, str]:
        """Validate a market event. Returns (valid, reason)."""
        # Timestamp validation
        age = time.time() - event.ts_recv
        if age > self.max_age:
            self._stats["invalid"] += 1
            self._stats["reasons"]["stale_data"] += 1
            return False, f"Stale data: {age:.1f}s old"

        if event.ts_recv <= 0:
            self._stats["invalid"] += 1
            self._stats["reasons"]["invalid_timestamp"] += 1
            return False, "Invalid timestamp"

        # Price validation
        data = event.data
        for price_field in ("price", "bid", "ask", "open", "high", "low", "close", "mid"):
            price = data.get(price_field, None)
            if price is not None:
                if not isinstance(price, (int, float)):
                    self._stats["invalid"] += 1
                    self._stats["reasons"]["non_numeric_price"] += 1
                    return False, f"Non-numeric {price_field}"
                if price < self.min_price:
                    self._stats["invalid"] += 1
                    self._stats["reasons"]["negative_price"] += 1
                    return False, f"Negative {price_field}: {price}"
                if price > self.max_price:
                    self._stats["invalid"] += 1
                    self._stats["reasons"]["extreme_price"] += 1
                    return False, f"Extreme {price_field}: {price}"

        # Quantity validation
        for qty_field in ("quantity", "volume", "size", "bid_size", "ask_size"):
            qty = data.get(qty_field, None)
            if qty is not None:
                if isinstance(qty, (int, float)) and qty < 0:
                    self._stats["invalid"] += 1
                    self._stats["reasons"]["negative_quantity"] += 1
                    return False, f"Negative {qty_field}"

        # Bid/ask consistency
        bid = data.get("bid", 0)
        ask = data.get("ask", 0)
        if bid > 0 and ask > 0 and bid > ask:
            self._stats["invalid"] += 1
            self._stats["reasons"]["crossed_market"] += 1
            return False, f"Crossed market: bid={bid} > ask={ask}"

        self._stats["valid"] += 1
        return True, ""

    def stats(self) -> dict[str, Any]:
        return dict(self._stats)


class DataNormalizer:
    """Normalizes market data across venues to a common format."""

    def __init__(self) -> None:
        self._instrument_map: dict[str, str] = {}
        self._venue_configs: dict[str, dict[str, Any]] = {}

    def register_instrument_alias(self, raw_id: str, normalized_id: str) -> None:
        """Register an instrument alias mapping."""
        self._instrument_map[raw_id] = normalized_id

    def normalize(self, event: MarketEvent) -> MarketEvent:
        """Normalize a market event to standard format."""
        # Normalize instrument ID
        if event.instrument_id in self._instrument_map:
            event.instrument_id = self._instrument_map[event.instrument_id]

        # Normalize venue-specific data formats
        if event.venue == "binance":
            event = self._normalize_binance(event)
        elif event.venue == "okx":
            event = self._normalize_okx(event)
        elif event.venue == "bybit":
            event = self._normalize_bybit(event)
        elif event.venue == "hyperliquid":
            event = self._normalize_hyperliquid(event)

        return event

    def _normalize_binance(self, event: MarketEvent) -> MarketEvent:
        """Normalize Binance data format."""
        data = event.data

        # Binance uses 'b' for best bid, 'a' for best ask in bookTicker
        if "b" in data and "bid" not in data:
            data["bid"] = float(data.pop("b"))
        if "a" in data and "ask" not in data:
            data["ask"] = float(data.pop("a"))
        if "B" in data and "bid_size" not in data:
            data["bid_size"] = float(data.pop("B"))
        if "A" in data and "ask_size" not in data:
            data["ask_size"] = float(data.pop("A"))
        if "p" in data and "price" not in data:
            data["price"] = float(data.pop("p"))
        if "q" in data and "quantity" not in data:
            data["quantity"] = float(data.pop("q"))

        # Compute mid if bid/ask available
        if "bid" in data and "ask" in data:
            data["mid"] = (data["bid"] + data["ask"]) / 2

        event.data = data
        return event

    def _normalize_okx(self, event: MarketEvent) -> MarketEvent:
        """Normalize OKX data format."""
        data = event.data
        if "bidPx" in data:
            data["bid"] = float(data.pop("bidPx"))
        if "askPx" in data:
            data["ask"] = float(data.pop("askPx"))
        if "bidSz" in data:
            data["bid_size"] = float(data.pop("bidSz"))
        if "askSz" in data:
            data["ask_size"] = float(data.pop("askSz"))
        if "last" in data:
            data["price"] = float(data.pop("last"))

        if "bid" in data and "ask" in data:
            data["mid"] = (data["bid"] + data["ask"]) / 2

        event.data = data
        return event

    def _normalize_bybit(self, event: MarketEvent) -> MarketEvent:
        """Normalize Bybit data format."""
        data = event.data
        if "bid1Price" in data:
            data["bid"] = float(data.pop("bid1Price"))
        if "ask1Price" in data:
            data["ask"] = float(data.pop("ask1Price"))
        if "bid1Size" in data:
            data["bid_size"] = float(data.pop("bid1Size"))
        if "ask1Size" in data:
            data["ask_size"] = float(data.pop("ask1Size"))

        if "bid" in data and "ask" in data:
            data["mid"] = (data["bid"] + data["ask"]) / 2

        event.data = data
        return event

    def _normalize_hyperliquid(self, event: MarketEvent) -> MarketEvent:
        """Normalize Hyperliquid data format."""
        data = event.data

        if "levels" in data:
            levels = data["levels"]
            if len(levels) > 0 and levels[0]:
                data["bid"] = float(levels[0][0].get("px", 0))
                data["bid_size"] = float(levels[0][0].get("sz", 0))
            if len(levels) > 1 and levels[1]:
                data["ask"] = float(levels[1][0].get("px", 0))
                data["ask_size"] = float(levels[1][0].get("sz", 0))

        if "bid" in data and "ask" in data:
            data["mid"] = (data["bid"] + data["ask"]) / 2

        event.data = data
        return event


class DataEnricher:
    """Enriches market data events with computed fields."""

    def __init__(self, return_window: int = 100, vol_window: int = 50) -> None:
        self.return_window = return_window
        self.vol_window = vol_window

        self._price_history: dict[str, deque[float]] = {}
        self._spread_history: dict[str, deque[float]] = {}
        self._volume_history: dict[str, deque[float]] = {}

    def enrich(self, event: MarketEvent) -> MarketEvent:
        """Enrich a market event with computed fields."""
        inst = event.instrument_id
        data = event.data

        # Track prices
        mid = data.get("mid") or data.get("price")
        if mid and mid > 0:
            if inst not in self._price_history:
                self._price_history[inst] = deque(maxlen=self.return_window)
            self._price_history[inst].append(mid)

            prices = list(self._price_history[inst])
            if len(prices) >= 2:
                # Log return
                data["log_return"] = np.log(prices[-1] / prices[-2])

                # Rolling volatility
                if len(prices) >= self.vol_window:
                    rets = np.diff(np.log(prices[-self.vol_window:]))
                    data["rolling_vol"] = float(np.std(rets))
                    data["rolling_vol_annualized"] = float(np.std(rets) * np.sqrt(8760))

                # EWMA price
                alpha = 2 / (min(len(prices), 20) + 1)
                ewma = prices[0]
                for p in prices[1:]:
                    ewma = alpha * p + (1 - alpha) * ewma
                data["ewma_price"] = ewma

        # Spread metrics
        bid = data.get("bid", 0)
        ask = data.get("ask", 0)
        if bid > 0 and ask > 0:
            spread = ask - bid
            spread_bps = spread / ((bid + ask) / 2) * 10_000
            data["spread"] = spread
            data["spread_bps"] = spread_bps

            if inst not in self._spread_history:
                self._spread_history[inst] = deque(maxlen=200)
            self._spread_history[inst].append(spread_bps)
            spreads = list(self._spread_history[inst])
            data["avg_spread_bps"] = float(np.mean(spreads))

        # Volume metrics
        vol = data.get("volume") or data.get("quantity", 0)
        if vol > 0:
            if inst not in self._volume_history:
                self._volume_history[inst] = deque(maxlen=200)
            self._volume_history[inst].append(vol)
            volumes = list(self._volume_history[inst])
            data["avg_volume"] = float(np.mean(volumes))
            data["volume_ratio"] = vol / data["avg_volume"] if data["avg_volume"] > 0 else 1.0

        event.data = data
        event.metadata["enriched"] = True
        return event


class _ConsumerState:
    """Internal consumer state."""

    def __init__(self, config: ConsumerConfig) -> None:
        self.config = config
        self.queue: asyncio.Queue = asyncio.Queue(maxsize=config.max_queue_size)
        self.callback: Callable | None = None
        self.events_received: int = 0
        self.events_dropped: int = 0
        self.active: bool = True

    def accepts(self, event: MarketEvent) -> bool:
        """Check if this consumer accepts the event."""
        if event.data_type not in self.config.data_types:
            return False
        if self.config.instruments and event.instrument_id not in self.config.instruments:
            return False
        if self.config.venues and event.venue not in self.config.venues:
            return False
        return True


class DataPipeline:
    """
    Multi-stage data processing pipeline for market data.

    Processes raw market data through validation, normalization,
    enrichment, and routes to registered consumers.

    Parameters:
        max_event_age_seconds: Maximum event age before rejection
        enable_enrichment: Whether to compute derived fields
        enable_validation: Whether to validate incoming data
    """

    def __init__(
        self,
        max_event_age_seconds: float = 60.0,
        enable_enrichment: bool = True,
        enable_validation: bool = True,
    ) -> None:
        self.enable_enrichment = enable_enrichment
        self.enable_validation = enable_validation

        self._validator = DataValidator(max_age_seconds=max_event_age_seconds)
        self._normalizer = DataNormalizer()
        self._enricher = DataEnricher()

        self._consumers: dict[str, _ConsumerState] = {}
        self._filters: list[Callable[[MarketEvent], bool]] = []
        self._transforms: list[Callable[[MarketEvent], MarketEvent]] = []

        self._event_counter: int = 0
        self._stage_metrics: dict[str, PipelineMetrics] = {
            stage.value: PipelineMetrics(stage=stage.value)
            for stage in PipelineStage
        }

        self._running = False
        self._start_time: float = 0.0

    def register_consumer(
        self,
        config: ConsumerConfig,
        callback: Callable[[MarketEvent], Any] | None = None,
    ) -> None:
        """Register a data consumer."""
        state = _ConsumerState(config)
        state.callback = callback
        self._consumers[config.consumer_id] = state
        logger.info("consumer_registered", id=config.consumer_id)

    def unregister_consumer(self, consumer_id: str) -> None:
        """Unregister a consumer."""
        state = self._consumers.pop(consumer_id, None)
        if state:
            state.active = False

    def add_filter(self, filter_fn: Callable[[MarketEvent], bool]) -> None:
        """Add a custom filter. Return True to keep, False to drop."""
        self._filters.append(filter_fn)

    def add_transform(self, transform_fn: Callable[[MarketEvent], MarketEvent]) -> None:
        """Add a custom transformation stage."""
        self._transforms.append(transform_fn)

    def register_alias(self, raw_id: str, normalized_id: str) -> None:
        """Register an instrument alias."""
        self._normalizer.register_instrument_alias(raw_id, normalized_id)

    async def start(self) -> None:
        """Start the pipeline."""
        self._running = True
        self._start_time = time.time()
        logger.info("pipeline_started")

    async def stop(self) -> None:
        """Stop the pipeline."""
        self._running = False
        logger.info("pipeline_stopped", events_processed=self._event_counter)

    async def process(self, event: MarketEvent) -> bool:
        """Process a single event through the pipeline. Returns True if delivered."""
        if not self._running:
            return False

        self._event_counter += 1
        event.metadata["pipeline_event_id"] = self._event_counter

        # Stage 1: Validate
        if self.enable_validation:
            stage_start = time.time()
            valid, reason = self._validator.validate(event)
            self._update_stage_metrics("validate", stage_start, not valid)
            if not valid:
                return False

        # Stage 2: Normalize
        stage_start = time.time()
        event = self._normalizer.normalize(event)
        event.ts_processed = time.time()
        self._update_stage_metrics("normalize", stage_start)

        # Stage 3: Custom transforms
        for transform in self._transforms:
            try:
                event = transform(event)
            except Exception as e:
                logger.error("transform_error", error=str(e)[:100])

        # Stage 4: Enrich
        if self.enable_enrichment:
            stage_start = time.time()
            event = self._enricher.enrich(event)
            self._update_stage_metrics("enrich", stage_start)

        # Stage 5: Filter
        stage_start = time.time()
        for filter_fn in self._filters:
            try:
                if not filter_fn(event):
                    self._update_stage_metrics("filter", stage_start, dropped=True)
                    return False
            except Exception:
                pass
        self._update_stage_metrics("filter", stage_start)

        # Stage 6: Route to consumers
        stage_start = time.time()
        delivered = False
        for consumer_id, consumer_state in self._consumers.items():
            if not consumer_state.active:
                continue
            if not consumer_state.accepts(event):
                continue

            if consumer_state.callback:
                try:
                    result = consumer_state.callback(event)
                    if asyncio.iscoroutine(result):
                        await result
                    consumer_state.events_received += 1
                    delivered = True
                except Exception as e:
                    logger.error("consumer_callback_error", consumer=consumer_id, error=str(e)[:100])
            else:
                try:
                    consumer_state.queue.put_nowait(event)
                    consumer_state.events_received += 1
                    delivered = True
                except asyncio.QueueFull:
                    consumer_state.events_dropped += 1
                    if not consumer_state.config.drop_on_backpressure:
                        logger.warning("consumer_backpressure", consumer=consumer_id)

        self._update_stage_metrics("route", stage_start, not delivered)
        return delivered

    async def process_batch(self, events: list[MarketEvent]) -> int:
        """Process a batch of events. Returns number delivered."""
        delivered = 0
        for event in events:
            if await self.process(event):
                delivered += 1
        return delivered

    def create_event(
        self,
        data_type: DataType,
        instrument_id: str,
        venue: str,
        data: dict[str, Any],
        ts_exchange: float = 0.0,
    ) -> MarketEvent:
        """Create a new market event."""
        now = time.time()
        self._event_counter += 1
        return MarketEvent(
            event_id=f"E-{self._event_counter:08d}",
            data_type=data_type,
            instrument_id=instrument_id,
            venue=venue,
            ts_exchange=ts_exchange or now,
            ts_recv=now,
            data=data,
        )

    def _update_stage_metrics(
        self,
        stage: str,
        start_time: float,
        dropped: bool = False,
    ) -> None:
        """Update processing metrics for a pipeline stage."""
        metrics = self._stage_metrics.get(stage)
        if not metrics:
            return

        elapsed_us = (time.time() - start_time) * 1_000_000

        if dropped:
            metrics.events_dropped += 1
        else:
            metrics.events_processed += 1

        # Running average
        total = metrics.events_processed + metrics.events_dropped
        if total > 0:
            metrics.avg_processing_us = (
                metrics.avg_processing_us * (total - 1) + elapsed_us
            ) / total
        metrics.max_processing_us = max(metrics.max_processing_us, elapsed_us)
        metrics.last_event_ts = time.time()

    # ── Accessors ────────────────────────────────────────────────────────

    def consumer_queue(self, consumer_id: str) -> asyncio.Queue | None:
        """Get a consumer's event queue."""
        state = self._consumers.get(consumer_id)
        return state.queue if state else None

    def pipeline_metrics(self) -> dict[str, Any]:
        """Get pipeline metrics."""
        uptime = time.time() - self._start_time if self._start_time > 0 else 0
        eps = self._event_counter / uptime if uptime > 0 else 0

        return {
            "uptime_seconds": round(uptime, 1),
            "total_events": self._event_counter,
            "events_per_second": round(eps, 2),
            "stages": {
                name: metrics.to_dict()
                for name, metrics in self._stage_metrics.items()
            },
            "consumers": {
                cid: {
                    "received": state.events_received,
                    "dropped": state.events_dropped,
                    "queue_size": state.queue.qsize(),
                    "active": state.active,
                }
                for cid, state in self._consumers.items()
            },
            "validator": self._validator.stats(),
        }
