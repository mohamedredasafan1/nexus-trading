"""MM yield agent — market-making yield optimizer for neutral zones.

When stat-arb z-score is in the neutral zone (|z| < 1.0), this agent
evaluates whether to deploy idle capital into market-making for yield.

Uses Hummingbot Condor pattern for dual-sided liquidity provision:
- Place symmetric limit orders around mid price
- Earn bid-ask spread + maker rebates on Hyperliquid (-0.02%)
- Auto-cancels when z-score breaks out (stat-arb takes priority)

Reference: hummingbot (Condor pattern), Hyperliquid maker rebates
"""

from __future__ import annotations

import json
import time
from typing import Any

import structlog

from nexus.agents.agent_base import BaseAgent, AgentContext, AgentResult
from nexus.agents.prompt_templates import MM_YIELD_SYSTEM

logger = structlog.get_logger(__name__)


class MMYieldAgent(BaseAgent):
    """
    Market-making yield optimizer for idle capital deployment.

    Activation criteria:
    - Stat-arb z-score is in neutral zone (|z| < 1.0)
    - Regime is mean_reverting or stable
    - Sufficient liquidity in the order book
    - Spread is wide enough to be profitable after fees

    Parameters (Condor configuration):
    - spread_bps: distance from mid for limit orders (default: 5 bps)
    - order_size_usd: size per order (default: $50)
    - refresh_interval_s: how often to cancel/replace orders (default: 30s)
    - max_inventory_pct: max position before skewing quotes (default: 5%)

    Revenue model:
    - Maker rebate: -0.02% (Hyperliquid pays you)
    - Half-spread capture: ~2.5 bps per fill
    - Net yield: ~3-5 bps per round trip
    """

    name = "mm_yield"
    description = "Market-making yield in neutral zones via Hummingbot Condor pattern"
    use_deep_model = False

    # Condor parameters
    DEFAULT_SPREAD_BPS = 5.0
    DEFAULT_ORDER_SIZE_USD = 50.0
    DEFAULT_REFRESH_S = 30.0
    DEFAULT_MAX_INVENTORY_PCT = 0.05

    async def _analyze(self, context: AgentContext) -> AgentResult:
        market_data = context.to_market_context_str()
        add = context.additional_data or {}

        # Check if MM should activate
        should_activate, reason = self._check_activation(context)

        if not should_activate:
            return AgentResult(
                stance="hold",
                confidence=0.8,
                reasoning=f"MM yield inactive: {reason}",
                data={
                    "mm_active": False,
                    "reason": reason,
                    "z_score": context.z_score,
                    "regime": context.regime,
                },
            )

        # Compute optimal Condor parameters
        condor_params = self._compute_condor_params(context)

        # Estimate yield
        yield_estimate = self._estimate_yield(condor_params, add)

        prompt = (
            f"Market data:\n{market_data}\n\n"
            f"Condor parameters:\n{json.dumps(condor_params, indent=2)}\n\n"
            f"Yield estimate:\n{json.dumps(yield_estimate, indent=2)}\n\n"
            f"Evaluate market-making opportunity:\n"
            f"1. Is the spread wide enough to be profitable after fees?\n"
            f"2. Is there sufficient volume for consistent fills?\n"
            f"3. What is the adverse selection risk?\n"
            f"4. Should we activate the Condor pattern?\n\n"
            f"Output JSON: stance, confidence, activate (boolean), "
            f"optimal_spread_bps, optimal_size_usd, reasoning"
        )

        response = await self._llm_call(MM_YIELD_SYSTEM, prompt)
        parsed = self._parse_json_response(response)

        activate = parsed.get("activate", should_activate)
        stance = "trade" if activate else "hold"
        confidence = parsed.get("confidence", 0.5)

        return AgentResult(
            stance=stance,
            confidence=confidence,
            reasoning=parsed.get("reasoning", f"MM yield: {'active' if activate else 'inactive'}"),
            data={
                "mm_active": activate,
                "condor_params": condor_params,
                "yield_estimate": yield_estimate,
                "optimal_spread_bps": parsed.get("optimal_spread_bps", condor_params["spread_bps"]),
                "optimal_size_usd": parsed.get("optimal_size_usd", condor_params["order_size_usd"]),
                "instruments": list(context.pair),
            },
        )

    def _check_activation(self, context: AgentContext) -> tuple[bool, str]:
        """Check if market-making should activate."""
        # Z-score must be in neutral zone
        if abs(context.z_score) > 1.0:
            return False, f"|z|={abs(context.z_score):.2f} > 1.0 — stat-arb zone, not MM zone"

        # Regime must be stable
        if context.regime == "chaotic":
            return False, "Chaotic regime — too risky for market making"

        # Correlation must be stable
        if context.correlation < 0.5:
            return False, f"Correlation {context.correlation:.3f} too low for MM"

        return True, "Neutral zone — MM yield available"

    def _compute_condor_params(self, context: AgentContext) -> dict[str, Any]:
        """Compute optimal Condor parameters based on market conditions."""
        add = context.additional_data or {}

        # Base spread from book data
        bid_ask_spread_bps = add.get("bid_ask_spread_bps", 10.0)

        # Spread should be inside the natural spread but profitable
        optimal_spread = max(
            self.DEFAULT_SPREAD_BPS,
            bid_ask_spread_bps * 0.6,  # 60% of natural spread
        )

        # Order size based on average trade size
        avg_trade_size = add.get("avg_trade_size_usd", 100.0)
        order_size = min(
            self.DEFAULT_ORDER_SIZE_USD,
            avg_trade_size * 0.5,  # Don't be more than 50% of avg trade
        )

        # Inventory management
        vol_ratio = add.get("vol_ratio", 1.0)
        max_inventory = self.DEFAULT_MAX_INVENTORY_PCT
        if vol_ratio > 1.5:
            max_inventory *= 0.5  # Reduce inventory in volatile markets

        # Refresh interval
        refresh_s = self.DEFAULT_REFRESH_S
        if bid_ask_spread_bps < 3:
            refresh_s = 15  # Faster refresh in tight markets

        return {
            "spread_bps": round(optimal_spread, 2),
            "order_size_usd": round(order_size, 2),
            "refresh_interval_s": refresh_s,
            "max_inventory_pct": round(max_inventory, 4),
            "maker_rebate_bps": -2.0,  # Hyperliquid maker rebate
            "natural_spread_bps": round(bid_ask_spread_bps, 2),
        }

    def _estimate_yield(
        self, params: dict[str, Any], add: dict[str, Any]
    ) -> dict[str, Any]:
        """Estimate daily/annual yield from market making."""
        spread_bps = params["spread_bps"]
        order_size = params["order_size_usd"]
        maker_rebate = abs(params["maker_rebate_bps"])

        # Estimate fills per day (rough)
        daily_volume = add.get("daily_volume_usd", 1_000_000)
        market_share = order_size / max(daily_volume, 1) * 0.01  # ~1% capture
        fills_per_day = max(1, int(daily_volume * market_share / order_size))

        # Revenue per fill
        revenue_per_fill = order_size * (spread_bps + maker_rebate) / 10000

        # Daily and annual estimates
        daily_revenue = fills_per_day * revenue_per_fill
        annual_revenue = daily_revenue * 365

        # Risk: adverse selection
        adverse_selection_pct = 0.15  # ~15% of fills result in adverse movement
        net_daily = daily_revenue * (1 - adverse_selection_pct)

        return {
            "estimated_fills_per_day": fills_per_day,
            "revenue_per_fill_usd": round(revenue_per_fill, 4),
            "gross_daily_usd": round(daily_revenue, 4),
            "net_daily_usd": round(net_daily, 4),
            "net_annual_usd": round(net_daily * 365, 2),
            "adverse_selection_pct": round(adverse_selection_pct * 100, 1),
            "annualized_yield_pct": round(net_daily * 365 / max(order_size * 2, 1) * 100, 1),
        }
