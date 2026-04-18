"""Position and portfolio routes."""

from __future__ import annotations

import time
from typing import Any

from fastapi import APIRouter
from pydantic import BaseModel

from nexus.runtime.state import runtime_state

router = APIRouter(prefix="/positions", tags=["portfolio"])


class PositionSummary(BaseModel):
    pair_id: str
    direction: str  # "long_spread" or "short_spread"
    entry_z: float
    current_z: float
    pnl_usd: float
    pnl_pct: float
    size_usd: float
    hedge_ratio: float
    age_hours: float
    regime_at_entry: str


@router.get("")
async def list_positions() -> dict[str, Any]:
    """List all open stat-arb positions with enriched data."""
    snap = runtime_state.snapshot()
    positions = snap.get("positions", [])
    enriched: list[dict[str, Any]] = []

    for pos in positions:
        pair_id = pos.get("pair_id", "")
        spread_state = snap.get("spread_states", {}).get(pair_id, {})
        enriched.append({
            **pos,
            "current_z": spread_state.get("z_score", 0.0),
            "hedge_ratio": spread_state.get("hedge_ratio", 1.0),
            "age_hours": round((time.time() - pos.get("ts_entry", time.time())) / 3600, 1),
        })

    return {
        "positions": enriched,
        "open_pairs": snap.get("open_pairs", 0),
        "total_exposure_usd": sum(abs(p.get("size_usd", 0)) for p in positions),
    }


@router.get("/{pair_id}")
async def get_position(pair_id: str) -> dict[str, Any]:
    """Get detailed position info for a specific pair."""
    snap = runtime_state.snapshot()
    positions = snap.get("positions", [])
    for pos in positions:
        if pos.get("pair_id") == pair_id:
            spread_state = snap.get("spread_states", {}).get(pair_id, {})
            return {
                **pos,
                "spread_state": spread_state,
                "age_hours": round((time.time() - pos.get("ts_entry", time.time())) / 3600, 1),
            }
    return {"error": f"Position {pair_id} not found"}


@router.get("/history/recent")
async def recent_trades() -> dict[str, Any]:
    """Get recent trade history."""
    snap = runtime_state.snapshot()
    return {
        "trades": snap.get("recent_trades", [])[-50:],
        "total_trades": snap.get("total_trades", 0),
        "total_wins": snap.get("total_wins", 0),
        "win_rate": snap.get("win_rate", 0.0),
    }


@router.get("/spreads")
async def get_spreads() -> dict[str, Any]:
    """Get current spread states for all tracked pairs."""
    snap = runtime_state.snapshot()
    return {
        "spread_states": snap.get("spread_states", {}),
        "pairs_tracked": len(snap.get("spread_states", {})),
    }


@router.get("/pnl")
async def get_pnl() -> dict[str, Any]:
    """Get P&L summary."""
    snap = runtime_state.snapshot()
    return {
        "daily_pnl_usd": snap["pnl_usd_day"],
        "total_pnl_usd": snap["pnl_usd_total"],
        "daily_pnl_pct": snap["daily_pnl_pct"],
        "equity_usd": snap["equity_usd"],
        "equity_peak_usd": snap["equity_peak_usd"],
        "drawdown_pct": snap["drawdown_pct"],
        "win_rate": snap["win_rate"],
        "total_trades": snap["total_trades"],
        "total_commission_usd": snap["total_commission_usd"],
    }
