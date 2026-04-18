"""System control routes — pause, halt, circuit breaker, config."""

from __future__ import annotations

import os
import time
from typing import Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, Security
from fastapi.security import APIKeyHeader
from pydantic import BaseModel

from nexus.runtime.state import runtime_state

logger = structlog.get_logger(__name__)

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def _require_api_key(api_key: str | None = Security(_api_key_header)) -> str:
    expected = os.environ.get("NEXUS_API_KEY", "")
    if not expected:
        return "no_auth_configured"
    if api_key != expected:
        raise HTTPException(status_code=403, detail="Invalid or missing API key")
    return api_key


router = APIRouter(prefix="/control", tags=["control"], dependencies=[Depends(_require_api_key)])


class PauseRequest(BaseModel):
    paused: bool


class HaltRequest(BaseModel):
    reason: str = "api_emergency"
    cooldown_seconds: float = 3600.0


class RegimeOverride(BaseModel):
    regime: str
    confidence: float = 1.0
    reason: str = "manual_override"


class ParameterUpdate(BaseModel):
    entry_z: float | None = None
    exit_z: float | None = None
    max_pairs: int | None = None
    max_risk_per_pair_pct: float | None = None
    daily_loss_limit_pct: float | None = None


@router.post("/pause")
async def toggle_pause(req: PauseRequest) -> dict[str, Any]:
    """Pause or resume trading."""
    runtime_state.set_paused(req.paused)
    status = "paused" if req.paused else "resumed"
    logger.info(f"trading_{status}_via_api")
    return {"status": status, "trading_paused": req.paused}


@router.post("/halt")
async def emergency_halt(req: HaltRequest) -> dict[str, Any]:
    """Emergency halt — triggers circuit breaker and pauses all trading."""
    runtime_state.trigger_circuit_breaker(req.reason, req.cooldown_seconds)
    runtime_state.set_paused(True)
    logger.warning("emergency_halt_via_api", reason=req.reason)

    # Attempt to cancel all open orders
    try:
        from nexus.core.adapters.hyperliquid_client import HyperliquidClient
        client = HyperliquidClient()
        await client.cancel_all_orders()
        logger.info("all_orders_cancelled_on_halt")
    except Exception as e:
        logger.warning("order_cancel_on_halt_failed", error=str(e))

    return {
        "status": "halted",
        "reason": req.reason,
        "cooldown_seconds": req.cooldown_seconds,
        "circuit_breaker_until": runtime_state.circuit_breaker_until,
    }


@router.post("/reset-circuit-breaker")
async def reset_circuit_breaker() -> dict[str, Any]:
    """Reset circuit breaker and resume normal operation."""
    with runtime_state.lock:
        runtime_state.circuit_breaker_active = False
        runtime_state.circuit_breaker_reason = ""
        runtime_state.daily_loss_halt = False
    runtime_state.set_paused(False)
    logger.info("circuit_breaker_reset_via_api")
    return {"status": "circuit_breaker_reset", "trading_paused": False}


@router.post("/regime-override")
async def override_regime(req: RegimeOverride) -> dict[str, Any]:
    """Manually override detected regime (use with caution)."""
    valid = ["mean_reverting", "trending", "chaotic", "unknown"]
    if req.regime not in valid:
        return {"error": f"Invalid regime. Must be one of: {valid}"}

    with runtime_state.lock:
        old_regime = runtime_state.current_regime
        runtime_state.current_regime = req.regime
        runtime_state.regime_confidence = req.confidence

    logger.warning(
        "regime_override",
        old=old_regime,
        new=req.regime,
        reason=req.reason,
    )
    return {
        "status": "regime_overridden",
        "old_regime": old_regime,
        "new_regime": req.regime,
        "confidence": req.confidence,
    }


@router.post("/reset-daily")
async def reset_daily_counters() -> dict[str, Any]:
    """Reset daily P&L and LLM cost counters."""
    runtime_state.reset_daily_counters()
    return {"status": "daily_counters_reset"}


@router.get("/risk")
async def risk_status() -> dict[str, Any]:
    """Get comprehensive risk status."""
    snap = runtime_state.snapshot()
    cb_remaining = max(0, runtime_state.circuit_breaker_until - time.time())

    return {
        "circuit_breaker_active": snap["circuit_breaker_active"],
        "circuit_breaker_reason": snap["circuit_breaker_reason"],
        "circuit_breaker_remaining_s": round(cb_remaining, 0),
        "daily_loss_halt": snap["daily_loss_halt"],
        "drawdown_pct": snap["drawdown_pct"],
        "daily_pnl_pct": snap["daily_pnl_pct"],
        "daily_pnl_usd": snap["pnl_usd_day"],
        "equity_usd": snap["equity_usd"],
        "open_pairs": snap["open_pairs"],
        "trading_paused": snap["trading_paused"],
    }


@router.get("/config")
async def get_config() -> dict[str, Any]:
    """Get safe (redacted) configuration."""
    from nexus.config import get_settings
    return get_settings().to_safe_dict()


@router.get("/health-deep")
async def deep_health_check() -> dict[str, Any]:
    """Deep health check — tests all subsystems."""
    snap = runtime_state.snapshot()
    checks: dict[str, Any] = {}

    # Redis
    try:
        from nexus.data.redis_pubsub import RedisBus
        bus = RedisBus()
        await bus.connect()
        checks["redis"] = {"status": "ok" if bus._connected else "degraded"}
        await bus.close()
    except Exception as e:
        checks["redis"] = {"status": "error", "error": str(e)[:100]}

    # LLM providers
    try:
        from nexus.agents.providers.model_router import get_model_router
        router_inst = get_model_router()
        stats = router_inst.stats()
        checks["llm"] = {
            "status": "ok" if stats["total_calls"] >= 0 else "error",
            "daily_cost": stats["daily_cost_usd"],
            "over_budget": stats["over_budget"],
        }
    except Exception as e:
        checks["llm"] = {"status": "error", "error": str(e)[:100]}

    # Hyperliquid
    try:
        from nexus.core.adapters.hyperliquid_client import HyperliquidClient
        client = HyperliquidClient()
        mids = await client.get_all_mids()
        checks["hyperliquid"] = {
            "status": "ok" if mids else "degraded",
            "instruments": len(mids),
        }
        await client.close()
    except Exception as e:
        checks["hyperliquid"] = {"status": "error", "error": str(e)[:100]}

    overall = "ok" if all(c.get("status") == "ok" for c in checks.values()) else "degraded"

    return {
        "status": overall,
        "uptime_s": round(time.time() - snap.get("ts_started", time.time()), 1),
        "checks": checks,
    }
