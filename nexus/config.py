"""NEXUS configuration — all settings via environment / .env file."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class NexusSettings(BaseSettings):
    """
    Central configuration for all NEXUS modules.
    All values can be overridden via NEXUS_ prefixed environment variables or .env file.
    """

    model_config = SettingsConfigDict(
        env_prefix="NEXUS_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # ── Environment ──────────────────────────────────────────────────────────
    env: str = Field(default="dev", description="dev | paper | live")

    # ── Hyperliquid ──────────────────────────────────────────────────────────
    hyperliquid_network: str = Field(default="testnet", description="testnet | mainnet")
    hyperliquid_key: str | None = Field(default=None, description="Wallet private key or API key")
    hyperliquid_secret: str | None = None
    hyperliquid_vault_address: str | None = None
    hyperliquid_sub_accounts: str = Field(default="", description="comma-separated sub-account names")
    hyperliquid_rest_url: str = ""
    hyperliquid_ws_url: str = ""

    # ── Infrastructure ───────────────────────────────────────────────────────
    redis_url: str = Field(default="redis://localhost:6379/0")
    supabase_url: str | None = None
    supabase_key: str | None = None
    database_url: str | None = None

    # ── LLM Providers ────────────────────────────────────────────────────────
    anthropic_api_key: str | None = None
    openai_api_key: str | None = None
    deepseek_api_key: str | None = None
    groq_api_key: str | None = None
    openrouter_api_key: str | None = None
    deepseek_base_url: str = "https://api.deepseek.com/v1"
    groq_base_url: str = "https://api.groq.com/openai/v1"
    deep_think_model: str = Field(default="qwen/qwen3-32b", description="LLM for deep analysis")
    fast_model: str = Field(default="llama-3.3-70b-versatile", description="LLM for quick tasks")
    cheap_model: str = Field(default="llama-3.1-8b-instant", description="LLM for budget tasks")
    llm_max_tokens: int = 4096
    llm_temperature: float = 0.3
    llm_daily_budget_usd: float = Field(default=10.0, description="Max daily LLM spend")

    # ── CORS ─────────────────────────────────────────────────────────────────
    cors_origins: str = Field(
        default="http://localhost:5173,http://localhost:3000",
        description="Comma-separated allowed CORS origins",
    )

    # ── Observability ────────────────────────────────────────────────────────
    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None
    langfuse_host: str | None = Field(default=None, description="Self-hosted Langfuse URL")
    enable_langfuse: bool = True
    enable_otel: bool = False
    log_level: str = "INFO"

    # ── Telegram ─────────────────────────────────────────────────────────────
    telegram_bot_token: str | None = None
    telegram_allowed_chat_ids: str = Field(default="", description="comma-separated")
    telegram_daily_report_channel: str | None = None
    telegram_alert_on_circuit_breaker: bool = True

    # ── OpenBB ───────────────────────────────────────────────────────────────
    openbb_mcp_command: str | None = Field(
        default=None, description="stdio command to spawn OpenBB MCP server"
    )
    openbb_pat: str | None = Field(default=None, description="OpenBB Platform PAT")

    # ── Trading Parameters ───────────────────────────────────────────────────
    initial_capital_usd: float = 1000.0
    leverage_profile: str = Field(default="moderate", description="conservative | moderate | aggressive")
    max_concurrent_pairs: int = 5
    max_risk_per_pair_pct: float = 0.02       # Kelly cap
    daily_loss_halt_pct: float = 0.05         # 5% daily loss circuit breaker
    max_drawdown_pct: float = 0.15            # 15% max drawdown
    cooldown_bars: int = 24                    # bars to wait after circuit breaker
    use_alo_orders: bool = True                # prefer maker rebates
    enable_carry_harvest: bool = True
    enable_mm_fallback: bool = True

    # ── Spread Parameters ────────────────────────────────────────────────────
    entry_z_threshold: float = 2.0
    exit_z_threshold: float = 0.5
    stop_loss_z: float = 4.0
    z_lookback: int = 60                       # bars for z-score computation
    kalman_process_var: float = 1e-5
    kalman_obs_var: float = 1e-3
    min_cointegration_pvalue: float = 0.05
    min_pair_correlation: float = 0.5
    max_pair_correlation: float = 0.95         # too correlated = same asset
    cointegration_lookback_months: int = 18
    pair_universe: str = Field(
        default="BTC,ETH,SOL,AVAX,LINK,ARB,OP,MATIC,DOGE,ADA,DOT,ATOM,NEAR,FTM,INJ,SUI,APT,SEI",
        description="comma-separated symbols for pair scanning",
    )

    # ── Data Sources ─────────────────────────────────────────────────────────
    price_fallback_chain: str = Field(
        default="yfinance,binance,okx,cryptocompare",
        description="Data source priority for price data",
    )
    ws_reconnect_delay: float = 1.0
    ws_max_reconnect_delay: float = 30.0
    ws_ping_interval: float = 20.0
    data_cache_ttl_seconds: int = 30
    data_refresh_interval: float = 60.0    # seconds between trading loops
    api_port: int = 8000

    # ── Memory ───────────────────────────────────────────────────────────────
    mem0_provider: str = Field(default="local", description="local | cloud")
    supermemory_api_key: str | None = None
    supermemory_url: str = "https://api.supermemory.ai"
    supermemory_mcp_url: str | None = None
    mem0_api_key: str | None = None
    memory_max_entries: int = 10_000
    memory_forgetting_enabled: bool = True
    memory_forgetting_ttl_days: int = 90

    # ── Vault ────────────────────────────────────────────────────────────────
    vault_management_fee_pct: float = 0.15     # 15% of LP profits
    vault_performance_fee_pct: float = 0.20    # 20% performance fee
    vault_enabled: bool = False
    signal_publishing_enabled: bool = False
    copy_trading_webhook_url: str | None = None

    # ── Walk-Forward / Backtest ──────────────────────────────────────────────
    wf_train_window: int = 500
    wf_test_window: int = 100
    wf_entry_z_grid: str = "1.5,1.75,2.0,2.25,2.5,2.75,3.0,3.5"
    wf_exit_z_grid: str = "0.25,0.5,0.75,1.0"
    monte_carlo_trials: int = 500
    backtest_fee_bps: float = 5.0              # 0.05% taker fee

    # ── Scheduling ───────────────────────────────────────────────────────────
    agent_check_interval_seconds: float = 60.0
    spread_update_interval_seconds: float = 1.0
    rebalance_interval_hours: float = 24.0
    research_interval_hours: float = 24.0
    cointegration_rescan_hours: float = 168.0  # weekly

    # ── Validators ───────────────────────────────────────────────────────────

    @field_validator("env")
    @classmethod
    def validate_env(cls, v: str) -> str:
        allowed = {"dev", "paper", "live"}
        if v not in allowed:
            raise ValueError(f"env must be one of {allowed}, got '{v}'")
        return v

    @field_validator("leverage_profile")
    @classmethod
    def validate_leverage(cls, v: str) -> str:
        allowed = {"conservative", "moderate", "aggressive"}
        if v not in allowed:
            raise ValueError(f"leverage_profile must be one of {allowed}, got '{v}'")
        return v

    @field_validator("hyperliquid_network")
    @classmethod
    def validate_network(cls, v: str) -> str:
        allowed = {"testnet", "mainnet"}
        if v not in allowed:
            raise ValueError(f"hyperliquid_network must be one of {allowed}, got '{v}'")
        return v

    # ── Derived Properties ───────────────────────────────────────────────────

    @property
    def is_live(self) -> bool:
        return self.env == "live"

    @property
    def is_paper(self) -> bool:
        return self.env == "paper"

    @property
    def is_dev(self) -> bool:
        return self.env == "dev"

    @property
    def cors_origin_list(self) -> list[str]:
        return [s.strip() for s in self.cors_origins.split(",") if s.strip()]

    @property
    def pair_symbols(self) -> list[str]:
        return [s.strip() for s in self.pair_universe.split(",") if s.strip()]

    @property
    def sub_account_names(self) -> list[str]:
        return [s.strip() for s in self.hyperliquid_sub_accounts.split(",") if s.strip()]

    @property
    def entry_z_grid(self) -> list[float]:
        return [float(x) for x in self.wf_entry_z_grid.split(",")]

    @property
    def exit_z_grid(self) -> list[float]:
        return [float(x) for x in self.wf_exit_z_grid.split(",")]

    @property
    def fallback_sources(self) -> list[str]:
        return [s.strip() for s in self.price_fallback_chain.split(",") if s.strip()]

    @property
    def hl_rest_url(self) -> str:
        if self.hyperliquid_rest_url:
            return self.hyperliquid_rest_url
        if self.hyperliquid_network == "mainnet":
            return "https://api.hyperliquid.xyz"
        return "https://api.hyperliquid-testnet.xyz"

    @property
    def hl_ws_url(self) -> str:
        if self.hyperliquid_ws_url:
            return self.hyperliquid_ws_url
        if self.hyperliquid_network == "mainnet":
            return "wss://api.hyperliquid.xyz/ws"
        return "wss://api.hyperliquid-testnet.xyz/ws"

    @property
    def has_llm_keys(self) -> bool:
        return bool(self.anthropic_api_key or self.openai_api_key or self.deepseek_api_key or self.groq_api_key)

    @property
    def has_hl_keys(self) -> bool:
        return bool(self.hyperliquid_key)

    @property
    def has_telegram(self) -> bool:
        return bool(self.telegram_bot_token)

    @property
    def has_langfuse(self) -> bool:
        return bool(self.langfuse_public_key and self.langfuse_secret_key)

    @property
    def has_redis(self) -> bool:
        return bool(self.redis_url)

    @property
    def has_supabase(self) -> bool:
        return bool(self.supabase_url and self.supabase_key)

    def validate_for_live(self) -> list[str]:
        """Return list of issues preventing live trading."""
        issues: list[str] = []
        if not self.has_hl_keys:
            issues.append("NEXUS_HYPERLIQUID_KEY required for live trading")
        if self.hyperliquid_network != "mainnet":
            issues.append("NEXUS_HYPERLIQUID_NETWORK must be 'mainnet' for live")
        if self.initial_capital_usd < 100:
            issues.append("Minimum capital for live trading is $100")
        return issues

    def to_safe_dict(self) -> dict[str, Any]:
        """Return config dict with secrets redacted."""
        d = self.model_dump()
        secret_fields = {
            "hyperliquid_key", "hyperliquid_secret", "anthropic_api_key",
            "openai_api_key", "deepseek_api_key", "groq_api_key",
            "openrouter_api_key", "telegram_bot_token", "supabase_key",
            "langfuse_secret_key", "supermemory_api_key", "mem0_api_key",
            "openbb_pat",
        }
        for k in secret_fields:
            if d.get(k):
                d[k] = "***"
        return d


@lru_cache
def get_settings() -> NexusSettings:
    """Get cached settings singleton."""
    return NexusSettings()


def reload_settings() -> NexusSettings:
    """Force reload settings (clear cache)."""
    get_settings.cache_clear()
    return get_settings()
