"""Synthetic data generator — realistic simulated market data for testing.

Generates synthetic OHLCV bars, order books, trades, and funding rates
with configurable market dynamics for backtesting, strategy development,
and system integration testing.

Features:
- Geometric Brownian Motion price generation with jumps
- Mean-reverting spread pairs with configurable cointegration
- Realistic volume profiles (U-shape intraday)
- Order book simulation with bid/ask levels
- Trade flow generation with Lee-Ready classification support
- Funding rate curves
- Regime switching dynamics
- Microstructure features (spreads, imbalance, VPIN)
- Multi-asset correlated price generation
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import structlog

logger = structlog.get_logger(__name__)


@dataclass(slots=True)
class SyntheticBar:
    """A synthetic OHLCV bar with microstructure features."""
    timestamp: float
    open: float
    high: float
    low: float
    close: float
    volume: float
    instrument_id: str = ""
    bid: float = 0.0
    ask: float = 0.0
    spread_bps: float = 0.0
    vwap: float = 0.0
    trade_count: int = 0
    buy_volume: float = 0.0
    sell_volume: float = 0.0
    funding_rate: float = 0.0
    imbalance: float = 0.0

    @property
    def mid(self) -> float:
        if self.bid > 0 and self.ask > 0:
            return (self.bid + self.ask) / 2
        return self.close

    @property
    def bar_range(self) -> float:
        return self.high - self.low

    def to_dict(self) -> dict[str, Any]:
        return {
            "ts": self.timestamp,
            "o": round(self.open, 4),
            "h": round(self.high, 4),
            "l": round(self.low, 4),
            "c": round(self.close, 4),
            "v": round(self.volume, 2),
            "bid": round(self.bid, 4),
            "ask": round(self.ask, 4),
            "spread_bps": round(self.spread_bps, 2),
            "funding": round(self.funding_rate, 6),
        }


@dataclass(slots=True)
class SyntheticOrderBook:
    """A synthetic order book snapshot."""
    timestamp: float
    instrument_id: str
    bids: list[tuple[float, float]]   # [(price, size), ...]
    asks: list[tuple[float, float]]
    mid_price: float = 0.0
    spread: float = 0.0
    imbalance: float = 0.0
    depth_ratio: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "ts": self.timestamp,
            "instrument": self.instrument_id,
            "mid": round(self.mid_price, 4),
            "spread": round(self.spread, 6),
            "imbalance": round(self.imbalance, 4),
            "bid_levels": len(self.bids),
            "ask_levels": len(self.asks),
        }


@dataclass(slots=True)
class SyntheticTrade:
    """A synthetic trade."""
    timestamp: float
    instrument_id: str
    price: float
    quantity: float
    side: str         # "buy" or "sell"
    is_aggressive: bool = True


@dataclass
class SpreadPairData:
    """Synthetic data for a cointegrated pair."""
    instrument_a: str
    instrument_b: str
    bars_a: list[SyntheticBar]
    bars_b: list[SyntheticBar]
    spread: list[float]
    z_scores: list[float]
    hedge_ratio: float
    half_life: float
    correlation: float


# ── Price Generators ───────────────────────────────────────────────────────


class GBMGenerator:
    """Geometric Brownian Motion price generator.

    Generates realistic price paths with drift, volatility,
    and optional jump diffusion.
    """

    def __init__(
        self,
        initial_price: float = 100.0,
        annual_drift: float = 0.0,
        annual_volatility: float = 0.3,
        jump_intensity: float = 0.0,   # Expected jumps per year
        jump_mean: float = 0.0,
        jump_std: float = 0.02,
        seed: int | None = None,
    ) -> None:
        self.initial_price = initial_price
        self.drift = annual_drift
        self.volatility = annual_volatility
        self.jump_intensity = jump_intensity
        self.jump_mean = jump_mean
        self.jump_std = jump_std
        self.rng = np.random.RandomState(seed)

    def generate(
        self,
        n_bars: int,
        dt: float = 1 / 252,
    ) -> np.ndarray:
        """Generate price path.

        Args:
            n_bars: Number of bars to generate
            dt: Time step in years (1/252 = daily, 1/252/24 = hourly)

        Returns:
            Array of prices
        """
        prices = np.zeros(n_bars)
        prices[0] = self.initial_price

        for i in range(1, n_bars):
            # GBM
            z = self.rng.standard_normal()
            drift_term = (self.drift - 0.5 * self.volatility ** 2) * dt
            diffusion = self.volatility * math.sqrt(dt) * z

            # Jump component
            jump = 0.0
            if self.jump_intensity > 0:
                n_jumps = self.rng.poisson(self.jump_intensity * dt)
                if n_jumps > 0:
                    jump = sum(
                        self.rng.normal(self.jump_mean, self.jump_std)
                        for _ in range(n_jumps)
                    )

            log_return = drift_term + diffusion + jump
            prices[i] = prices[i - 1] * math.exp(log_return)

        return prices


class MeanRevertingGenerator:
    """Ornstein-Uhlenbeck mean-reverting process generator.

    Ideal for generating spread processes between cointegrated pairs.
    """

    def __init__(
        self,
        mean: float = 0.0,
        speed: float = 0.1,       # Mean-reversion speed (kappa)
        volatility: float = 0.02,
        initial_value: float = 0.0,
        seed: int | None = None,
    ) -> None:
        self.mean = mean
        self.speed = speed
        self.volatility = volatility
        self.initial_value = initial_value
        self.rng = np.random.RandomState(seed)

    def generate(self, n_bars: int, dt: float = 1 / 252) -> np.ndarray:
        """Generate mean-reverting process."""
        values = np.zeros(n_bars)
        values[0] = self.initial_value

        for i in range(1, n_bars):
            dW = self.rng.standard_normal() * math.sqrt(dt)
            values[i] = (
                values[i - 1] +
                self.speed * (self.mean - values[i - 1]) * dt +
                self.volatility * dW
            )

        return values

    @property
    def half_life(self) -> float:
        """Half-life of mean reversion in time units."""
        if self.speed <= 0:
            return float("inf")
        return math.log(2) / self.speed


class RegimeSwitchingGenerator:
    """Generates prices with regime switching dynamics.

    Alternates between different market regimes (trending, mean-reverting,
    high volatility) using a Markov chain transition matrix.
    """

    def __init__(
        self,
        initial_price: float = 100.0,
        seed: int | None = None,
    ) -> None:
        self.initial_price = initial_price
        self.rng = np.random.RandomState(seed)

        # Regime parameters: (drift, volatility)
        self.regime_params = {
            "trending_up": (0.3, 0.15),
            "trending_down": (-0.3, 0.15),
            "mean_reverting": (0.0, 0.10),
            "high_volatility": (0.0, 0.50),
            "low_volatility": (0.05, 0.05),
        }

        # Transition matrix
        self.transition = {
            "trending_up":     {"trending_up": 0.85, "trending_down": 0.02, "mean_reverting": 0.08, "high_volatility": 0.03, "low_volatility": 0.02},
            "trending_down":   {"trending_up": 0.02, "trending_down": 0.85, "mean_reverting": 0.08, "high_volatility": 0.03, "low_volatility": 0.02},
            "mean_reverting":  {"trending_up": 0.05, "trending_down": 0.05, "mean_reverting": 0.80, "high_volatility": 0.05, "low_volatility": 0.05},
            "high_volatility": {"trending_up": 0.05, "trending_down": 0.10, "mean_reverting": 0.15, "high_volatility": 0.65, "low_volatility": 0.05},
            "low_volatility":  {"trending_up": 0.10, "trending_down": 0.05, "mean_reverting": 0.10, "high_volatility": 0.05, "low_volatility": 0.70},
        }

    def generate(
        self,
        n_bars: int,
        dt: float = 1 / 252,
        initial_regime: str = "mean_reverting",
    ) -> tuple[np.ndarray, list[str]]:
        """Generate regime-switching price path.

        Returns (prices, regime_labels).
        """
        prices = np.zeros(n_bars)
        prices[0] = self.initial_price
        regimes: list[str] = [initial_regime]

        current_regime = initial_regime

        for i in range(1, n_bars):
            # Regime transition
            trans = self.transition[current_regime]
            states = list(trans.keys())
            probs = list(trans.values())
            current_regime = self.rng.choice(states, p=probs)
            regimes.append(current_regime)

            # Generate return based on regime
            drift, vol = self.regime_params[current_regime]
            z = self.rng.standard_normal()
            log_ret = (drift - 0.5 * vol ** 2) * dt + vol * math.sqrt(dt) * z
            prices[i] = prices[i - 1] * math.exp(log_ret)

        return prices, regimes


# ── Volume and Microstructure ──────────────────────────────────────────────


class VolumeGenerator:
    """Generates realistic volume profiles."""

    def __init__(self, seed: int | None = None) -> None:
        self.rng = np.random.RandomState(seed)

    def generate_intraday(
        self,
        n_bars: int,
        bars_per_day: int = 24,
        base_volume: float = 1000.0,
    ) -> np.ndarray:
        """Generate U-shaped intraday volume profile."""
        volumes = np.zeros(n_bars)

        for i in range(n_bars):
            hour = i % bars_per_day

            # U-shape: high at open/close, low at midday
            u_factor = 1 + 0.8 * abs(hour - bars_per_day / 2) / (bars_per_day / 2)

            # Random multiplier (log-normal)
            noise = self.rng.lognormal(0, 0.3)

            volumes[i] = base_volume * u_factor * noise

        return volumes

    def generate_daily(
        self,
        n_bars: int,
        base_volume: float = 10000.0,
    ) -> np.ndarray:
        """Generate daily volume with random variation."""
        noise = self.rng.lognormal(0, 0.4, n_bars)
        return base_volume * noise


class FundingRateGenerator:
    """Generates synthetic funding rate curves."""

    def __init__(self, seed: int | None = None) -> None:
        self.rng = np.random.RandomState(seed)

    def generate(
        self,
        n_bars: int,
        base_rate: float = 0.0001,
        volatility: float = 0.00005,
        mean_reversion: float = 0.1,
        interval_bars: int = 8,
    ) -> np.ndarray:
        """Generate funding rates (applied every interval_bars)."""
        rates = np.zeros(n_bars)
        current_rate = base_rate

        for i in range(n_bars):
            if i % interval_bars == 0:
                # Mean-reverting funding rate
                dW = self.rng.standard_normal()
                current_rate += mean_reversion * (base_rate - current_rate) + volatility * dW
                current_rate = max(-0.003, min(0.003, current_rate))

            rates[i] = current_rate

        return rates


class SpreadGenerator:
    """Generates bid-ask spread dynamics."""

    def __init__(self, seed: int | None = None) -> None:
        self.rng = np.random.RandomState(seed)

    def generate(
        self,
        prices: np.ndarray,
        base_spread_bps: float = 2.0,
        volatility_sensitivity: float = 1.5,
        min_spread_bps: float = 0.5,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Generate bid/ask prices around mid prices.

        Returns (bid_prices, ask_prices).
        """
        n = len(prices)
        bids = np.zeros(n)
        asks = np.zeros(n)

        # Estimate local volatility
        returns = np.diff(np.log(prices + 1e-10))
        vol = np.zeros(n)
        vol[0] = np.std(returns[:20]) if len(returns) >= 20 else 0.01
        for i in range(1, n):
            window = returns[max(0, i - 20):i]
            vol[i] = np.std(window) if len(window) > 2 else vol[i - 1]

        for i in range(n):
            # Spread widens with volatility
            vol_factor = 1 + volatility_sensitivity * vol[i] / max(np.mean(vol), 0.001)
            noise = self.rng.lognormal(0, 0.1)
            spread_bps = max(min_spread_bps, base_spread_bps * vol_factor * noise)

            half_spread = prices[i] * spread_bps / 20000
            bids[i] = prices[i] - half_spread
            asks[i] = prices[i] + half_spread

        return bids, asks


# ── Main Generator ─────────────────────────────────────────────────────────


class SyntheticDataGenerator:
    """
    Comprehensive synthetic market data generator.

    Generates realistic multi-asset market data for backtesting,
    strategy development, and system testing.

    Parameters:
        seed: Random seed for reproducibility
    """

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self.rng = np.random.RandomState(seed)
        self._gbm = GBMGenerator(seed=seed)
        self._mr = MeanRevertingGenerator(seed=seed + 1)
        self._regime = RegimeSwitchingGenerator(seed=seed + 2)
        self._volume = VolumeGenerator(seed=seed + 3)
        self._funding = FundingRateGenerator(seed=seed + 4)
        self._spread_gen = SpreadGenerator(seed=seed + 5)

    def generate_bars(
        self,
        instrument_id: str,
        n_bars: int = 1000,
        initial_price: float = 100.0,
        annual_volatility: float = 0.3,
        annual_drift: float = 0.0,
        timeframe: str = "1h",
        start_ts: float | None = None,
        include_funding: bool = True,
    ) -> list[SyntheticBar]:
        """Generate synthetic OHLCV bars for a single instrument."""
        # Time step
        dt_map = {
            "1m": 1 / 252 / 390,
            "5m": 5 / 252 / 390,
            "15m": 15 / 252 / 390,
            "1h": 1 / 252 / 24,
            "4h": 4 / 252 / 24,
            "1d": 1 / 252,
        }
        dt = dt_map.get(timeframe, 1 / 252 / 24)

        # Time interval in seconds
        interval_map = {
            "1m": 60, "5m": 300, "15m": 900, "1h": 3600,
            "4h": 14400, "1d": 86400,
        }
        interval_s = interval_map.get(timeframe, 3600)

        # Generate close prices
        self._gbm.initial_price = initial_price
        self._gbm.volatility = annual_volatility
        self._gbm.drift = annual_drift
        closes = self._gbm.generate(n_bars, dt)

        # Generate volumes
        bars_per_day = max(1, int(24 * 3600 / interval_s))
        volumes = self._volume.generate_intraday(n_bars, bars_per_day)

        # Generate bid/ask
        bids, asks = self._spread_gen.generate(closes)

        # Generate funding rates
        funding_rates = np.zeros(n_bars)
        if include_funding:
            funding_interval = max(1, int(8 * 3600 / interval_s))
            funding_rates = self._funding.generate(n_bars, interval_bars=funding_interval)

        # Build bars
        start = start_ts or (time.time() - n_bars * interval_s)
        bars: list[SyntheticBar] = []

        for i in range(n_bars):
            close = closes[i]

            # Generate OHLC from close
            bar_vol = annual_volatility * math.sqrt(dt)
            noise = self.rng.standard_normal(3)

            high = close * (1 + abs(noise[0]) * bar_vol)
            low = close * (1 - abs(noise[1]) * bar_vol)
            open_price = close + noise[2] * bar_vol * close * 0.3

            # Ensure OHLC consistency
            high = max(high, open_price, close)
            low = min(low, open_price, close)

            # Buy/sell volume split
            buy_ratio = 0.5 + self.rng.normal(0, 0.1)
            buy_ratio = max(0.2, min(0.8, buy_ratio))
            buy_vol = volumes[i] * buy_ratio
            sell_vol = volumes[i] * (1 - buy_ratio)

            spread_bps = (asks[i] - bids[i]) / close * 10000 if close > 0 else 2.0
            imbalance = (buy_vol - sell_vol) / max(volumes[i], 1)

            bar = SyntheticBar(
                timestamp=start + i * interval_s,
                open=round(open_price, 4),
                high=round(high, 4),
                low=round(low, 4),
                close=round(close, 4),
                volume=round(volumes[i], 2),
                instrument_id=instrument_id,
                bid=round(bids[i], 4),
                ask=round(asks[i], 4),
                spread_bps=round(spread_bps, 2),
                vwap=round((high + low + close) / 3, 4),
                trade_count=int(volumes[i] / 10),
                buy_volume=round(buy_vol, 2),
                sell_volume=round(sell_vol, 2),
                funding_rate=round(funding_rates[i], 8),
                imbalance=round(imbalance, 4),
            )
            bars.append(bar)

        return bars

    def generate_pair(
        self,
        instrument_a: str = "BTC-PERP",
        instrument_b: str = "ETH-PERP",
        n_bars: int = 1000,
        price_a: float = 50000.0,
        price_b: float = 3000.0,
        correlation: float = 0.85,
        half_life: float = 20.0,
        timeframe: str = "1h",
    ) -> SpreadPairData:
        """Generate a cointegrated pair with mean-reverting spread.

        Creates two correlated price series where the spread
        (price_a - hedge_ratio * price_b) is mean-reverting.
        """
        dt = 1 / 252 / 24 if timeframe == "1h" else 1 / 252

        # Generate correlated returns
        vol_a = 0.3
        vol_b = 0.4
        rho = correlation

        # Cholesky for correlated normals
        z1 = self.rng.standard_normal(n_bars)
        z2 = rho * z1 + math.sqrt(1 - rho ** 2) * self.rng.standard_normal(n_bars)

        # Generate prices for asset A (GBM)
        log_rets_a = -0.5 * vol_a ** 2 * dt + vol_a * math.sqrt(dt) * z1
        prices_a = price_a * np.exp(np.cumsum(log_rets_a))

        # Generate prices for asset B (GBM + cointegration adjustment)
        log_rets_b = -0.5 * vol_b ** 2 * dt + vol_b * math.sqrt(dt) * z2
        prices_b = price_b * np.exp(np.cumsum(log_rets_b))

        # Add mean-reverting spread component
        hedge_ratio = price_a / price_b * correlation
        kappa = math.log(2) / max(half_life, 1)
        self._mr.speed = kappa
        self._mr.volatility = price_a * 0.001
        mr_component = self._mr.generate(n_bars, dt)

        # Adjust asset A to create cointegration
        prices_a = prices_a + mr_component

        # Compute spread
        spread = prices_a - hedge_ratio * prices_b
        spread_mean = float(np.mean(spread))
        spread_std = float(np.std(spread))
        z_scores = ((spread - spread_mean) / max(spread_std, 1e-10)).tolist()

        # Generate full bars
        interval_s = 3600 if timeframe == "1h" else 86400
        start = time.time() - n_bars * interval_s

        bars_a = self._prices_to_bars(prices_a, instrument_a, start, interval_s)
        bars_b = self._prices_to_bars(prices_b, instrument_b, start, interval_s)

        # Compute actual correlation
        actual_corr = float(np.corrcoef(np.diff(np.log(prices_a)), np.diff(np.log(prices_b)))[0, 1])

        return SpreadPairData(
            instrument_a=instrument_a,
            instrument_b=instrument_b,
            bars_a=bars_a,
            bars_b=bars_b,
            spread=spread.tolist(),
            z_scores=z_scores,
            hedge_ratio=hedge_ratio,
            half_life=half_life,
            correlation=actual_corr,
        )

    def generate_regime_data(
        self,
        instrument_id: str = "BTC-PERP",
        n_bars: int = 2000,
        initial_price: float = 50000.0,
        timeframe: str = "1h",
    ) -> tuple[list[SyntheticBar], list[str]]:
        """Generate data with regime switching."""
        self._regime.initial_price = initial_price
        dt = 1 / 252 / 24 if timeframe == "1h" else 1 / 252

        prices, regimes = self._regime.generate(n_bars, dt)

        interval_s = 3600 if timeframe == "1h" else 86400
        start = time.time() - n_bars * interval_s

        bars = self._prices_to_bars(prices, instrument_id, start, interval_s)
        return bars, regimes

    def generate_order_book(
        self,
        mid_price: float,
        instrument_id: str = "BTC-PERP",
        n_levels: int = 10,
        base_size: float = 1.0,
        spread_bps: float = 2.0,
    ) -> SyntheticOrderBook:
        """Generate a synthetic order book snapshot."""
        half_spread = mid_price * spread_bps / 20000

        bids: list[tuple[float, float]] = []
        asks: list[tuple[float, float]] = []

        for level in range(n_levels):
            # Price levels
            bid_price = mid_price - half_spread - level * half_spread * 0.5
            ask_price = mid_price + half_spread + level * half_spread * 0.5

            # Sizes (larger away from mid)
            bid_size = base_size * (1 + level * 0.3) * self.rng.lognormal(0, 0.2)
            ask_size = base_size * (1 + level * 0.3) * self.rng.lognormal(0, 0.2)

            bids.append((round(bid_price, 4), round(bid_size, 4)))
            asks.append((round(ask_price, 4), round(ask_size, 4)))

        total_bid = sum(s for _, s in bids)
        total_ask = sum(s for _, s in asks)
        imbalance = (total_bid - total_ask) / max(total_bid + total_ask, 1e-10)

        return SyntheticOrderBook(
            timestamp=time.time(),
            instrument_id=instrument_id,
            bids=bids,
            asks=asks,
            mid_price=mid_price,
            spread=asks[0][0] - bids[0][0] if bids and asks else 0,
            imbalance=round(imbalance, 4),
            depth_ratio=round(total_bid / max(total_ask, 1e-10), 4),
        )

    def generate_trades(
        self,
        bars: list[SyntheticBar],
        trades_per_bar: int = 50,
    ) -> list[SyntheticTrade]:
        """Generate synthetic trade flow from bars."""
        all_trades: list[SyntheticTrade] = []

        for bar in bars:
            interval = 3600 / trades_per_bar  # Assume hourly bars

            for j in range(trades_per_bar):
                ts = bar.timestamp + j * interval

                # Price within bar range
                price = bar.low + self.rng.random() * (bar.high - bar.low)

                # Size from volume
                qty = bar.volume / trades_per_bar * self.rng.lognormal(0, 0.5)

                # Side based on buy/sell ratio
                buy_ratio = bar.buy_volume / max(bar.volume, 1)
                side = "buy" if self.rng.random() < buy_ratio else "sell"

                trade = SyntheticTrade(
                    timestamp=ts,
                    instrument_id=bar.instrument_id,
                    price=round(price, 4),
                    quantity=round(qty, 6),
                    side=side,
                    is_aggressive=self.rng.random() < 0.7,
                )
                all_trades.append(trade)

        return all_trades

    def generate_multi_asset(
        self,
        instruments: list[str],
        n_bars: int = 1000,
        initial_prices: list[float] | None = None,
        correlation_matrix: np.ndarray | None = None,
        timeframe: str = "1h",
    ) -> dict[str, list[SyntheticBar]]:
        """Generate correlated multi-asset data."""
        n = len(instruments)
        if initial_prices is None:
            initial_prices = [100.0 * (i + 1) for i in range(n)]

        if correlation_matrix is None:
            # Default: moderate correlation
            correlation_matrix = np.eye(n) * 0.4 + 0.6 * np.ones((n, n))
            np.fill_diagonal(correlation_matrix, 1.0)

        # Cholesky decomposition for correlated normals
        try:
            L = np.linalg.cholesky(correlation_matrix)
        except np.linalg.LinAlgError:
            # Fall back to nearest PSD matrix
            eigenvalues, eigenvectors = np.linalg.eigh(correlation_matrix)
            eigenvalues = np.maximum(eigenvalues, 1e-6)
            correlation_matrix = eigenvectors @ np.diag(eigenvalues) @ eigenvectors.T
            L = np.linalg.cholesky(correlation_matrix)

        dt = 1 / 252 / 24 if timeframe == "1h" else 1 / 252
        interval_s = 3600 if timeframe == "1h" else 86400
        start = time.time() - n_bars * interval_s

        # Generate correlated returns
        z = self.rng.standard_normal((n_bars, n))
        correlated_z = z @ L.T

        result: dict[str, list[SyntheticBar]] = {}
        vols = [0.3 + i * 0.05 for i in range(n)]

        for i, inst_id in enumerate(instruments):
            vol = vols[i % len(vols)]
            log_rets = -0.5 * vol ** 2 * dt + vol * math.sqrt(dt) * correlated_z[:, i]
            prices = initial_prices[i] * np.exp(np.cumsum(log_rets))
            result[inst_id] = self._prices_to_bars(prices, inst_id, start, interval_s)

        return result

    def _prices_to_bars(
        self,
        prices: np.ndarray,
        instrument_id: str,
        start_ts: float,
        interval_s: float,
    ) -> list[SyntheticBar]:
        """Convert price array to SyntheticBar list."""
        n = len(prices)
        volumes = self._volume.generate_daily(n)
        bids, asks = self._spread_gen.generate(prices)
        funding = self._funding.generate(n)

        bars: list[SyntheticBar] = []
        for i in range(n):
            price = prices[i]
            bar_vol = abs(self.rng.standard_normal()) * 0.005

            high = price * (1 + bar_vol)
            low = price * (1 - bar_vol)
            open_price = price * (1 + self.rng.standard_normal() * bar_vol * 0.3)
            high = max(high, open_price, price)
            low = min(low, open_price, price)

            buy_vol = volumes[i] * (0.5 + self.rng.normal(0, 0.1))
            sell_vol = volumes[i] - buy_vol

            bar = SyntheticBar(
                timestamp=start_ts + i * interval_s,
                open=round(open_price, 4),
                high=round(high, 4),
                low=round(low, 4),
                close=round(price, 4),
                volume=round(volumes[i], 2),
                instrument_id=instrument_id,
                bid=round(bids[i], 4),
                ask=round(asks[i], 4),
                spread_bps=round((asks[i] - bids[i]) / price * 10000, 2) if price > 0 else 2.0,
                vwap=round((high + low + price) / 3, 4),
                trade_count=int(volumes[i] / 10),
                buy_volume=round(max(0, buy_vol), 2),
                sell_volume=round(max(0, sell_vol), 2),
                funding_rate=round(funding[i], 8),
                imbalance=round((buy_vol - sell_vol) / max(volumes[i], 1), 4),
            )
            bars.append(bar)

        return bars

    def summary(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "generators": [
                "gbm", "mean_reverting", "regime_switching",
                "volume_profile", "funding_rate", "bid_ask_spread",
            ],
            "capabilities": [
                "single_asset_bars", "cointegrated_pairs",
                "regime_data", "order_books", "trade_flow",
                "multi_asset_correlated",
            ],
        }
