"""Test fixtures and configuration for NEXUS test suite."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pandas as pd
import pytest

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# ── Price Data Fixtures ──────────────────────────────────────────────────────

@pytest.fixture
def cointegrated_prices() -> tuple[pd.Series, pd.Series]:
    """Generate synthetic cointegrated price series."""
    np.random.seed(42)
    n = 500
    # Random walk (common factor)
    common = np.cumsum(np.random.randn(n) * 0.5) + 100

    # Two cointegrated series: y = a + b*x + noise
    noise_a = np.cumsum(np.random.randn(n) * 0.1)
    noise_b = np.cumsum(np.random.randn(n) * 0.1)

    prices_a = pd.Series(common + noise_a + 50, name="ETH")
    prices_b = pd.Series(common * 0.5 + noise_b + 30, name="BTC")

    return prices_a, prices_b


@pytest.fixture
def mean_reverting_spread() -> pd.Series:
    """Generate a mean-reverting spread (OU process)."""
    np.random.seed(42)
    n = 1000
    theta = 0.05      # Speed of mean reversion
    mu = 0.0           # Long-term mean
    sigma = 0.1        # Volatility
    dt = 1.0

    spread = np.zeros(n)
    for i in range(1, n):
        spread[i] = spread[i - 1] + theta * (mu - spread[i - 1]) * dt + sigma * np.random.randn() * np.sqrt(dt)

    return pd.Series(spread, name="spread")


@pytest.fixture
def trending_spread() -> pd.Series:
    """Generate a trending (non-stationary) spread."""
    np.random.seed(42)
    n = 500
    trend = np.linspace(0, 5, n)
    noise = np.random.randn(n) * 0.3
    return pd.Series(trend + noise, name="trending_spread")


@pytest.fixture
def price_history() -> dict[str, pd.Series]:
    """Generate multi-asset price history for pair discovery."""
    np.random.seed(42)
    n = 300
    base = np.cumsum(np.random.randn(n) * 0.5) + 100

    return {
        "ETH": pd.Series(base + np.random.randn(n) * 2),
        "BTC": pd.Series(base * 0.5 + np.random.randn(n) * 1),
        "SOL": pd.Series(base * 0.3 + np.random.randn(n) * 3),
        "AVAX": pd.Series(base * 0.2 + np.cumsum(np.random.randn(n) * 0.8)),  # Less cointegrated
    }


# ── Runtime State Fixtures ───────────────────────────────────────────────────

@pytest.fixture
def runtime_state():
    """Create a fresh NexusRuntimeState for testing."""
    from nexus.runtime.state import NexusRuntimeState
    state = NexusRuntimeState()
    state.set_running(True)
    state.equity_usd = 10000.0
    state.equity_peak_usd = 10000.0
    return state


@pytest.fixture
def sample_position() -> dict:
    """A sample open position."""
    return {
        "pair_id": "ETH-BTC",
        "pair": ["ETH", "BTC"],
        "direction": "long_spread",
        "entry_z": 2.3,
        "size_usd": 500.0,
        "entry_price_a": 3000.0,
        "entry_price_b": 65000.0,
        "hedge_ratio": 0.046,
        "ts_entry": 1700000000.0,
        "regime_at_entry": "mean_reverting",
    }


# ── Agent Fixtures ───────────────────────────────────────────────────────────

@pytest.fixture
def agent_context():
    """Create a sample AgentContext for testing agents."""
    from nexus.agents.agent_base import AgentContext
    return AgentContext(
        pair=("ETH", "BTC"),
        z_score=2.1,
        half_life=45.0,
        correlation=0.92,
        regime="mean_reverting",
        spread_value=0.05,
        hedge_ratio=0.046,
        price_a=3000.0,
        price_b=65000.0,
        adf_pvalue=0.01,
    )


@pytest.fixture
def mock_llm_client():
    """Mock LLM client that returns structured JSON responses."""
    client = AsyncMock()
    client.complete = AsyncMock(return_value='{"stance": "trade", "confidence": 0.75, "reasoning": "Test reasoning"}')
    return client


# ── API Fixtures ─────────────────────────────────────────────────────────────

@pytest.fixture
def api_client():
    """Create a test client for the FastAPI app."""
    from fastapi.testclient import TestClient
    from nexus.api.server import app
    return TestClient(app)


# ── Market Data Fixtures ─────────────────────────────────────────────────────

@pytest.fixture
def sample_order_book() -> dict:
    """Sample L2 order book data."""
    return {
        "bids": [[3000.0, 10.5], [2999.5, 8.2], [2999.0, 15.3], [2998.5, 5.1], [2998.0, 20.0]],
        "asks": [[3000.5, 9.8], [3001.0, 7.5], [3001.5, 12.1], [3002.0, 6.3], [3002.5, 18.5]],
    }


@pytest.fixture
def sample_trades() -> list[dict]:
    """Sample trade stream."""
    return [
        {"coin": "ETH", "px": "3000.5", "sz": "0.5", "side": "B", "time": 1700000000},
        {"coin": "ETH", "px": "3000.0", "sz": "1.2", "side": "A", "time": 1700000001},
        {"coin": "ETH", "px": "3001.0", "sz": "0.3", "side": "B", "time": 1700000002},
    ]
