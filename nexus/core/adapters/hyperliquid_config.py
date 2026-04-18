from __future__ import annotations

from pydantic import BaseModel, Field


class HyperliquidAdapterConfig(BaseModel):
    """Hyperliquid venue configuration (REST/WS handled by Nautilus or external client)."""

    network: str = Field(default="testnet", description="testnet | mainnet")
    vault_address: str | None = Field(default=None, description="Hyperliquid vault address if LP mode")
    use_alo_lane: bool = Field(default=True, description="Prefer add-liquidity-only posting")
    reconcile_on_connect: bool = Field(default=True)
    ws_url_override: str | None = None
    rest_url_override: str | None = None

    def rest_base(self) -> str:
        if self.rest_url_override:
            return self.rest_url_override.rstrip("/")
        if self.network == "mainnet":
            return "https://api.hyperliquid.xyz"
        return "https://api.hyperliquid-testnet.xyz"
