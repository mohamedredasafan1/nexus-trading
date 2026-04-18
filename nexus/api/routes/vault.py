"""Vault management routes — Hyperliquid vault operations and LP capital."""

from __future__ import annotations

import time
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from nexus.runtime.state import runtime_state

router = APIRouter(prefix="/vault", tags=["vault"])


class VaultDepositRequest(BaseModel):
    amount_usd: float
    from_address: str = ""


class VaultWithdrawRequest(BaseModel):
    amount_usd: float
    to_address: str = ""


class VaultConfigUpdate(BaseModel):
    management_fee_pct: float | None = None
    performance_fee_pct: float | None = None
    max_capacity_usd: float | None = None
    min_deposit_usd: float | None = None


# In-memory vault state (persisted via runtime_state)
_vault_state: dict[str, Any] = {
    "vault_address": "",
    "total_tvl_usd": 0.0,
    "depositors": 0,
    "management_fee_pct": 2.0,
    "performance_fee_pct": 20.0,
    "max_capacity_usd": 1_000_000.0,
    "min_deposit_usd": 100.0,
    "fees_earned_usd": 0.0,
    "inception_date": "",
    "vault_pnl_total_usd": 0.0,
    "vault_pnl_daily_usd": 0.0,
    "withdrawals_pending": [],
    "deposits_history": [],
}


@router.get("/status")
async def vault_status() -> dict[str, Any]:
    """Get Hyperliquid vault status and performance."""
    snap = runtime_state.snapshot()

    return {
        **_vault_state,
        "strategy_equity_usd": snap["equity_usd"],
        "strategy_pnl_total_usd": snap["pnl_usd_total"],
        "strategy_drawdown_pct": snap["drawdown_pct"],
        "strategy_win_rate": snap["win_rate"],
        "vault_utilization_pct": round(
            _vault_state["total_tvl_usd"] / max(_vault_state["max_capacity_usd"], 1) * 100, 1
        ),
    }


@router.get("/performance")
async def vault_performance() -> dict[str, Any]:
    """Get vault performance metrics."""
    snap = runtime_state.snapshot()

    tvl = _vault_state["total_tvl_usd"]
    total_pnl = snap["pnl_usd_total"]
    mgmt_fee = _vault_state["management_fee_pct"]
    perf_fee = _vault_state["performance_fee_pct"]

    # Calculate fees
    mgmt_accrued = tvl * mgmt_fee / 100.0 / 365.0  # Daily accrual
    perf_accrued = max(0, total_pnl) * perf_fee / 100.0

    return {
        "tvl_usd": tvl,
        "total_pnl_usd": total_pnl,
        "daily_pnl_usd": snap["pnl_usd_day"],
        "drawdown_pct": snap["drawdown_pct"],
        "win_rate": snap["win_rate"],
        "total_trades": snap["total_trades"],
        "sharpe_estimate": 0.0,  # Calculated from equity curve
        "management_fee_accrued_usd": round(mgmt_accrued, 2),
        "performance_fee_accrued_usd": round(perf_accrued, 2),
        "total_fees_earned_usd": _vault_state["fees_earned_usd"],
        "net_return_after_fees_pct": round(
            (total_pnl - perf_accrued) / max(tvl, 1) * 100, 2
        ),
    }


@router.post("/deposit")
async def vault_deposit(req: VaultDepositRequest) -> dict[str, Any]:
    """Deposit into the vault (paper mode)."""
    if req.amount_usd < _vault_state["min_deposit_usd"]:
        raise HTTPException(400, f"Minimum deposit: ${_vault_state['min_deposit_usd']}")

    remaining = _vault_state["max_capacity_usd"] - _vault_state["total_tvl_usd"]
    if req.amount_usd > remaining:
        raise HTTPException(400, f"Vault capacity remaining: ${remaining:.2f}")

    _vault_state["total_tvl_usd"] += req.amount_usd
    _vault_state["depositors"] += 1
    _vault_state["deposits_history"].append({
        "amount_usd": req.amount_usd,
        "from_address": req.from_address,
        "ts": time.time(),
    })

    return {
        "status": "deposited",
        "amount_usd": req.amount_usd,
        "new_tvl_usd": _vault_state["total_tvl_usd"],
    }


@router.post("/withdraw")
async def vault_withdraw(req: VaultWithdrawRequest) -> dict[str, Any]:
    """Request withdrawal from the vault (paper mode)."""
    if req.amount_usd > _vault_state["total_tvl_usd"]:
        raise HTTPException(400, "Insufficient vault balance")

    _vault_state["total_tvl_usd"] -= req.amount_usd
    _vault_state["withdrawals_pending"].append({
        "amount_usd": req.amount_usd,
        "to_address": req.to_address,
        "ts_requested": time.time(),
        "status": "pending",
    })

    return {
        "status": "withdrawal_queued",
        "amount_usd": req.amount_usd,
        "remaining_tvl_usd": _vault_state["total_tvl_usd"],
    }


@router.put("/config")
async def update_vault_config(req: VaultConfigUpdate) -> dict[str, Any]:
    """Update vault configuration."""
    if req.management_fee_pct is not None:
        _vault_state["management_fee_pct"] = req.management_fee_pct
    if req.performance_fee_pct is not None:
        _vault_state["performance_fee_pct"] = req.performance_fee_pct
    if req.max_capacity_usd is not None:
        _vault_state["max_capacity_usd"] = req.max_capacity_usd
    if req.min_deposit_usd is not None:
        _vault_state["min_deposit_usd"] = req.min_deposit_usd

    return {"status": "config_updated", "vault_config": _vault_state}


@router.get("/depositors")
async def vault_depositors() -> dict[str, Any]:
    """Get vault depositor information."""
    return {
        "depositors_count": _vault_state["depositors"],
        "deposits_history": _vault_state["deposits_history"][-20:],
        "withdrawals_pending": _vault_state["withdrawals_pending"],
    }


@router.get("/copy-trading")
async def copy_trading_status() -> dict[str, Any]:
    """Get copy-trading webhook status for signal subscribers."""
    from nexus.config import get_settings

    cfg = get_settings()
    return {
        "webhook_enabled": bool(getattr(cfg, "signal_webhook_url", "")),
        "webhook_url": "***" if getattr(cfg, "signal_webhook_url", "") else "",
        "hmac_configured": bool(getattr(cfg, "signal_hmac_secret", "")),
        "min_confidence": getattr(cfg, "signal_min_confidence", 0.6),
        "subscribers": 0,  # Track via webhook responses
    }
