"""Integration tests for the FastAPI server."""

from __future__ import annotations

import pytest


class TestHealthEndpoints:
    """Test system health and status endpoints."""

    def test_health_check(self, api_client) -> None:
        response = api_client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert "uptime_seconds" in data

    def test_system_status(self, api_client) -> None:
        response = api_client.get("/status")
        assert response.status_code == 200
        data = response.json()
        assert "system_running" in data
        assert "trading_paused" in data
        assert "equity_usd" in data

    def test_config_endpoint(self, api_client) -> None:
        response = api_client.get("/config")
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, dict)

    def test_tools_list(self, api_client) -> None:
        response = api_client.get("/tools")
        assert response.status_code == 200
        data = response.json()
        assert "tools" in data
        assert len(data["tools"]) > 10


class TestPortfolioEndpoints:
    """Test portfolio-related endpoints."""

    def test_get_positions(self, api_client) -> None:
        response = api_client.get("/positions")
        assert response.status_code == 200
        data = response.json()
        assert "positions" in data

    def test_get_pnl(self, api_client) -> None:
        response = api_client.get("/pnl")
        assert response.status_code == 200
        data = response.json()
        assert "daily_pnl" in data
        assert "equity" in data
        assert "drawdown_pct" in data

    def test_get_pairs(self, api_client) -> None:
        response = api_client.get("/pairs")
        assert response.status_code == 200
        data = response.json()
        assert "spread_states" in data


class TestControlEndpoints:
    """Test trading control endpoints."""

    def test_pause_trading(self, api_client) -> None:
        response = api_client.post("/pause", json={"paused": True})
        assert response.status_code == 200
        data = response.json()
        assert data["trading_paused"] is True

        # Resume
        response = api_client.post("/pause", json={"paused": False})
        assert response.status_code == 200
        data = response.json()
        assert data["trading_paused"] is False

    def test_emergency_halt(self, api_client) -> None:
        response = api_client.post("/halt", json={
            "reason": "test_halt",
            "cooldown_seconds": 10.0,
        })
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "halted"
        assert data["reason"] == "test_halt"

        # Reset
        response = api_client.post("/reset-circuit-breaker")
        assert response.status_code == 200

    def test_risk_status(self, api_client) -> None:
        response = api_client.get("/risk")
        assert response.status_code == 200
        data = response.json()
        assert "circuit_breaker_active" in data
        assert "drawdown_pct" in data


class TestAgentEndpoints:
    """Test agent-related endpoints."""

    def test_agent_status(self, api_client) -> None:
        response = api_client.get("/agents/status")
        assert response.status_code == 200
        data = response.json()
        assert "agent_run_count" in data
        assert "current_regime" in data

    def test_submit_signal(self, api_client) -> None:
        response = api_client.post("/agents/run-signal", json={
            "pair": ["ETH", "BTC"],
            "z_score": 2.3,
            "spread_value": 0.05,
            "hedge_ratio": 0.046,
            "regime": "mean_reverting",
        })
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "submitted"

    def test_memory_stats(self, api_client) -> None:
        response = api_client.get("/memory/stats")
        assert response.status_code == 200

    def test_mcp_tools_list(self, api_client) -> None:
        response = api_client.get("/mcp/tools")
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        assert len(data) > 5


class TestRouterEndpoints:
    """Test the split router endpoints."""

    def test_positions_router(self, api_client) -> None:
        response = api_client.get("/positions")
        assert response.status_code == 200

    def test_positions_spreads(self, api_client) -> None:
        response = api_client.get("/positions/spreads")
        assert response.status_code == 200

    def test_positions_pnl(self, api_client) -> None:
        response = api_client.get("/positions/pnl")
        assert response.status_code == 200

    def test_positions_history(self, api_client) -> None:
        response = api_client.get("/positions/history/recent")
        assert response.status_code == 200

    def test_vault_status(self, api_client) -> None:
        response = api_client.get("/vault/status")
        assert response.status_code == 200
        data = response.json()
        assert "total_tvl_usd" in data
        assert "management_fee_pct" in data

    def test_vault_performance(self, api_client) -> None:
        response = api_client.get("/vault/performance")
        assert response.status_code == 200

    def test_vault_deposit(self, api_client) -> None:
        response = api_client.post("/vault/deposit", json={"amount_usd": 1000.0})
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "deposited"

    def test_vault_deposit_minimum(self, api_client) -> None:
        response = api_client.post("/vault/deposit", json={"amount_usd": 1.0})
        assert response.status_code == 400  # Below minimum

    def test_vault_copy_trading(self, api_client) -> None:
        response = api_client.get("/vault/copy-trading")
        assert response.status_code == 200

    def test_control_risk(self, api_client) -> None:
        response = api_client.get("/control/risk")
        assert response.status_code == 200

    def test_control_pause(self, api_client) -> None:
        response = api_client.post("/control/pause", json={"paused": True})
        assert response.status_code == 200

        response = api_client.post("/control/pause", json={"paused": False})
        assert response.status_code == 200

    def test_control_reset_daily(self, api_client) -> None:
        response = api_client.post("/control/reset-daily")
        assert response.status_code == 200

    def test_agents_last_decision(self, api_client) -> None:
        response = api_client.get("/agents/last-decision")
        assert response.status_code == 200

    def test_agents_latest_research(self, api_client) -> None:
        response = api_client.get("/agents/research/latest")
        assert response.status_code == 200
