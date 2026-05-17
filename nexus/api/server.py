"""FastAPI server — full REST API + MCP tool server for NEXUS."""

from __future__ import annotations

import asyncio
import time
from typing import Any

import structlog
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from nexus.config import get_settings
from nexus.runtime.state import runtime_state

logger = structlog.get_logger(__name__)

app = FastAPI(
    title="NEXUS Trading Engine",
    description="Neural Expert Unified System — Delta-neutral stat-arb engine API",
    version="1.0.0",
)

_settings = get_settings()

app.add_middleware(
    CORSMiddleware,
    allow_origins=_settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Mount Split Routers ──────────────────────────────────────────────────────
from nexus.api.routes.positions import router as positions_router  # noqa: E402
from nexus.api.routes.agents import router as agents_router  # noqa: E402
from nexus.api.routes.vault import router as vault_router  # noqa: E402
from nexus.api.routes.control import router as control_router  # noqa: E402

app.include_router(positions_router)
app.include_router(agents_router)
app.include_router(vault_router)
app.include_router(control_router)


# ── Request / Response Models ────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str = "ok"
    uptime_seconds: float = 0.0
    version: str = "1.0.0"
    env: str = "dev"


class StatusResponse(BaseModel):
    system_running: bool
    trading_paused: bool
    circuit_breaker_active: bool
    circuit_breaker_reason: str
    current_regime: str
    open_pairs: int
    equity_usd: float
    pnl_usd_day: float
    pnl_usd_total: float
    drawdown_pct: float
    agent_run_count: int
    llm_cost_today_usd: float
    win_rate: float


class PauseRequest(BaseModel):
    paused: bool


class HaltRequest(BaseModel):
    reason: str = "api_emergency"
    cooldown_seconds: float = 3600.0


class SignalRequest(BaseModel):
    pair: list[str]
    z_score: float
    spread_value: float = 0.0
    hedge_ratio: float = 1.0
    price_a: float = 0.0
    price_b: float = 0.0
    regime: str = "unknown"
    half_life: float = 60.0
    correlation: float = 0.5
    adf_pvalue: float = 0.05


class BacktestRequest(BaseModel):
    symbol_a: str
    symbol_b: str
    entry_z: float = 2.0
    exit_z: float = 0.5
    period: str = "18mo"


# ── Health & Status ──────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["system"])
async def health_check() -> HealthResponse:
    settings = get_settings()
    snap = runtime_state.snapshot()
    uptime = time.time() - snap.get("ts_started", time.time())
    return HealthResponse(
        status="ok",
        uptime_seconds=round(uptime, 1),
        version="1.0.0",
        env=settings.env,
    )


@app.get("/status", response_model=StatusResponse, tags=["system"])
async def system_status() -> StatusResponse:
    snap = runtime_state.snapshot()
    return StatusResponse(**{k: snap.get(k, 0) for k in StatusResponse.model_fields})


@app.get("/config", tags=["system"])
async def get_config() -> dict[str, Any]:
    """Get safe (redacted) configuration."""
    settings = get_settings()
    return settings.to_safe_dict()


@app.get("/tools", tags=["system"])
async def list_tools() -> dict[str, Any]:
    """List all available MCP tools."""
    tool_names = [
        "get_spread_state", "get_positions", "run_backtest", "get_regime",
        "trigger_research", "get_agent_trace", "get_performance", "list_pairs",
        "submit_paper_order", "pause_trading", "resume_trading",
        "get_memory_snippet", "ingest_lightrag", "get_funding_snapshot",
        "get_risk_limits", "run_cointegration_scan", "export_tv_pine",
    ]
    return {"tools": tool_names}


# ── Trading Control ──────────────────────────────────────────────────────────


@app.post("/pause", tags=["control"])
async def toggle_pause(req: PauseRequest) -> dict[str, Any]:
    runtime_state.set_paused(req.paused)
    status = "paused" if req.paused else "resumed"
    logger.info(f"trading_{status}_via_api")
    return {"status": status, "trading_paused": req.paused}


@app.post("/halt", tags=["control"])
async def emergency_halt(req: HaltRequest) -> dict[str, Any]:
    runtime_state.trigger_circuit_breaker(req.reason, req.cooldown_seconds)
    runtime_state.set_paused(True)
    logger.warning("emergency_halt_via_api", reason=req.reason)
    return {"status": "halted", "reason": req.reason, "cooldown_seconds": req.cooldown_seconds}


@app.post("/reset-circuit-breaker", tags=["control"])
async def reset_circuit_breaker() -> dict[str, Any]:
    runtime_state.circuit_breaker_active = False
    runtime_state.circuit_breaker_reason = ""
    runtime_state.daily_loss_halt = False
    runtime_state.set_paused(False)
    return {"status": "circuit_breaker_reset"}


# ── Portfolio ────────────────────────────────────────────────────────────────

@app.get("/positions", tags=["portfolio"])
async def get_positions() -> dict[str, Any]:
    snap = runtime_state.snapshot()
    return {
        "positions": snap.get("positions", []),
        "open_pairs": snap.get("open_pairs", 0),
    }


@app.get("/pnl", tags=["portfolio"])
async def get_pnl() -> dict[str, Any]:
    snap = runtime_state.snapshot()
    return {
        "daily_pnl": snap["pnl_usd_day"],
        "total_pnl": snap["pnl_usd_total"],
        "equity": snap["equity_usd"],
        "equity_peak": snap["equity_peak_usd"],
        "drawdown_pct": snap["drawdown_pct"],
        "win_rate": snap["win_rate"],
        "total_trades": snap["total_trades"],
        "total_wins": snap["total_wins"],
        "total_commission": snap["total_commission_usd"],
    }


@app.get("/pairs", tags=["portfolio"])
async def get_pairs() -> dict[str, Any]:
    snap = runtime_state.snapshot()
    return {"spread_states": snap.get("spread_states", {})}


@app.get("/equity-curve", tags=["portfolio"])
async def get_equity_curve() -> dict[str, Any]:
    snap = runtime_state.snapshot()
    equity = snap["equity_usd"]
    ts_started = snap["ts_started"] or time.time() - 3600
    now = time.time()
    points = []
    for trade in runtime_state.recent_trades:
        points.append({
            "time": int(trade.get("ts", now)),
            "value": trade.get("equity_after", equity),
        })
    if not points:
        points.append({"time": int(now), "value": equity})
    return {"equity_curve": points, "current_equity": equity}


# ── Agents ───────────────────────────────────────────────────────────────────

@app.get("/agents/status", tags=["agents"])
async def agent_status() -> dict[str, Any]:
    snap = runtime_state.snapshot()
    return {
        "agent_run_count": snap["agent_run_count"],
        "last_agent_run_ts": snap["last_agent_run_ts"],
        "current_regime": snap["current_regime"],
        "regime_confidence": snap["regime_confidence"],
        "llm_calls_today": snap["llm_calls_today"],
        "llm_cost_today": snap["llm_cost_today_usd"],
    }


@app.post("/agents/run-signal", tags=["agents"])
async def run_agent_signal(req: SignalRequest, background: BackgroundTasks) -> dict[str, Any]:
    """Submit a spread signal for agent swarm processing."""
    from nexus.models.signals import SpreadSignal, RegimeState

    signal = SpreadSignal(
        pair=tuple(req.pair),
        z_score=req.z_score,
        spread_value=req.spread_value,
        hedge_ratio=req.hedge_ratio,
        price_a=req.price_a,
        price_b=req.price_b,
        regime=RegimeState(req.regime) if req.regime in [e.value for e in RegimeState] else RegimeState.UNKNOWN,
        half_life=req.half_life,
        correlation=req.correlation,
        adf_pvalue=req.adf_pvalue,
    )

    # Run swarm in background
    async def _run_swarm() -> None:
        try:
            from nexus.agents.pipeline import run_swarm_pipeline
            decision = await run_swarm_pipeline(signal)
            runtime_state.record_agent_run(decision.to_dict())
        except Exception as e:
            logger.error("swarm_pipeline_error", error=str(e))

    background.add_task(_run_swarm)

    return {
        "status": "submitted",
        "pair": req.pair,
        "z_score": req.z_score,
        "message": "Agent swarm processing in background",
    }


# ── Risk ─────────────────────────────────────────────────────────────────────

@app.get("/risk", tags=["risk"])
async def risk_status() -> dict[str, Any]:
    snap = runtime_state.snapshot()
    return {
        "circuit_breaker_active": snap["circuit_breaker_active"],
        "circuit_breaker_reason": snap["circuit_breaker_reason"],
        "daily_loss_halt": snap["daily_loss_halt"],
        "drawdown_pct": snap["drawdown_pct"],
        "daily_pnl_pct": snap["daily_pnl_pct"],
    }


# ── Backtest ─────────────────────────────────────────────────────────────────

@app.post("/backtest", tags=["research"])
async def run_backtest_endpoint(req: BacktestRequest) -> dict[str, Any]:
    """Run a quick backtest on a pair."""
    from nexus.data.data_manager import DataManager
    from nexus.quant.backtest_engine import run_spread_backtest

    dm = DataManager()
    prices_a, prices_b = await dm.get_pair_prices(req.symbol_a, req.symbol_b, period=req.period)

    # Compute spread
    spread = prices_a - prices_b

    result = run_spread_backtest(spread, entry_z=req.entry_z, exit_z=req.exit_z)

    return {
        "pair": [req.symbol_a, req.symbol_b],
        "data_points": len(spread),
        "sharpe": result.sharpe,
        "pnl": result.pnl,
        "max_drawdown": result.max_drawdown,
        "total_trades": result.trades,
        "win_rate": result.win_rate,
    }


# ── Memory ───────────────────────────────────────────────────────────────────

@app.get("/memory/stats", tags=["memory"])
async def memory_stats() -> dict[str, Any]:
    from nexus.memory.mem0_client import MemoryManager
    mm = MemoryManager()
    return mm.stats()


# ── MCP Tool Endpoints ───────────────────────────────────────────────────────

@app.get("/mcp/tools", tags=["mcp"])
async def list_mcp_tools() -> list[dict[str, str]]:
    """List available MCP tools for external LLM agents."""
    return [
        {"name": "get_status", "description": "Get current system status", "endpoint": "/status"},
        {"name": "get_positions", "description": "Get open positions", "endpoint": "/positions"},
        {"name": "get_pnl", "description": "Get P&L summary", "endpoint": "/pnl"},
        {"name": "get_pairs", "description": "Get active spread pairs", "endpoint": "/pairs"},
        {"name": "get_risk", "description": "Get risk metrics", "endpoint": "/risk"},
        {"name": "pause_trading", "description": "Pause/resume trading", "endpoint": "/pause"},
        {"name": "run_backtest", "description": "Run a pair backtest", "endpoint": "/backtest"},
        {"name": "submit_signal", "description": "Submit signal for agent processing", "endpoint": "/agents/run-signal"},
    ]


def create_app() -> FastAPI:
    """Create configured FastAPI app."""
    return app
