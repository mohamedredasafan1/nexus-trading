from __future__ import annotations

from dataclasses import dataclass


@dataclass
class VaultConfig:
    vault_address: str
    management_fee_pct: float = 0.15
    performance_fee_pct: float = 0.20


@dataclass
class SignalPublication:
    """AI-Trader-style marketplace payload (stub)."""

    pair: tuple[str, str]
    direction: str
    confidence: float
    trace_id: str


def copy_trading_webhook_payload(sig: SignalPublication) -> dict:
    return {
        "pair": list(sig.pair),
        "direction": sig.direction,
        "confidence": sig.confidence,
        "trace_id": sig.trace_id,
    }
