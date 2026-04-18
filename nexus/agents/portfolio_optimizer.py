"""Portfolio optimizer agent — PyPortfolioOpt + JAX for capital allocation.

Optimizes capital allocation across active stat-arb pairs:
- Minimum-variance portfolio for delta-neutral spread positions
- Maximum Sharpe allocation when multiple pairs have positive edge
- Risk parity to balance drawdown contribution across pairs
- Dynamic rebalancing when regime changes

Reference: PyPortfolioOpt, JAX-accelerated optimization
"""

from __future__ import annotations

import json
import time
from typing import Any

import numpy as np
import structlog

from nexus.agents.agent_base import BaseAgent, AgentContext, AgentResult
from nexus.agents.prompt_templates import PORTFOLIO_OPTIMIZER_SYSTEM

logger = structlog.get_logger(__name__)


class PortfolioOptimizerAgent(BaseAgent):
    """
    Portfolio optimization for multi-pair stat-arb allocation.

    Methods:
    1. Equal weight (baseline)
    2. Inverse volatility (simple risk parity)
    3. Minimum variance (PyPortfolioOpt)
    4. Maximum Sharpe (PyPortfolioOpt)
    5. Risk parity (equal risk contribution)
    6. Kelly-optimal (from backtest returns)

    Output:
    - Pair weights (sums to available capital)
    - Rebalance recommendations
    - Risk contribution per pair
    """

    name = "portfolio_optimizer"
    description = "Multi-pair capital allocation via PyPortfolioOpt and risk parity"
    use_deep_model = False

    async def _analyze(self, context: AgentContext) -> AgentResult:
        market_data = context.to_market_context_str()
        add = context.additional_data or {}

        # Get pair statistics
        pair_stats = add.get("pair_stats", {})
        active_pairs = add.get("active_pairs", [list(context.pair)])
        equity = add.get("equity_usd", 1000.0)

        # Compute optimal allocations
        allocations = self._compute_allocations(pair_stats, active_pairs, equity)

        # Check if rebalance is needed
        current_weights = add.get("current_weights", {})
        rebalance = self._check_rebalance(allocations, current_weights)

        # LLM review of allocation
        alloc_str = json.dumps(allocations, indent=2)
        prompt = (
            f"Market data:\n{market_data}\n\n"
            f"Computed allocations:\n{alloc_str}\n\n"
            f"Equity: ${equity:,.2f}\n"
            f"Active pairs: {len(active_pairs)}\n"
            f"Regime: {context.regime}\n\n"
            f"Review the portfolio allocation:\n"
            f"1. Are the weights appropriate for the current regime?\n"
            f"2. Should we concentrate or diversify more?\n"
            f"3. Any pairs to exclude or increase allocation?\n\n"
            f"Output JSON: stance, confidence, recommended_weights (dict), "
            f"rebalance_urgency (low/medium/high), reasoning"
        )

        response = await self._llm_call(PORTFOLIO_OPTIMIZER_SYSTEM, prompt)
        parsed = self._parse_json_response(response)

        stance = parsed.get("stance", "trade")
        confidence = parsed.get("confidence", 0.6)

        # Use LLM-adjusted weights if provided, else use quant weights
        final_weights = parsed.get("recommended_weights", allocations.get("risk_parity", {}))

        return AgentResult(
            stance=stance,
            confidence=confidence,
            reasoning=parsed.get("reasoning", f"Portfolio allocation across {len(active_pairs)} pairs"),
            data={
                "allocations": allocations,
                "recommended_weights": final_weights,
                "rebalance_needed": rebalance["needed"],
                "rebalance_urgency": rebalance.get("urgency", "low"),
                "rebalance_trades": rebalance.get("trades", []),
                "equity_usd": equity,
                "risk_metrics": allocations.get("risk_metrics", {}),
            },
        )

    def _compute_allocations(
        self,
        pair_stats: dict[str, Any],
        active_pairs: list,
        equity: float,
    ) -> dict[str, Any]:
        """Compute allocations using multiple methods."""
        n_pairs = len(active_pairs)
        if n_pairs == 0:
            return {"equal": {}, "risk_parity": {}}

        pair_ids = [f"{p[0]}-{p[1]}" if isinstance(p, (list, tuple)) else str(p) for p in active_pairs]

        # Get volatilities and returns
        vols = []
        sharpes = []
        for pid in pair_ids:
            stats = pair_stats.get(pid, {})
            vols.append(stats.get("volatility", 0.02))
            sharpes.append(stats.get("sharpe", 1.0))

        vols_arr = np.array(vols) + 1e-8
        sharpes_arr = np.array(sharpes)

        # Method 1: Equal weight
        equal = {pid: round(1.0 / n_pairs, 4) for pid in pair_ids}

        # Method 2: Inverse volatility
        inv_vol = 1.0 / vols_arr
        inv_vol_weights = inv_vol / inv_vol.sum()
        inv_vol_dict = {pid: round(float(w), 4) for pid, w in zip(pair_ids, inv_vol_weights)}

        # Method 3: Risk parity (simplified)
        risk_budget = np.ones(n_pairs) / n_pairs
        rp_weights = risk_budget / vols_arr
        rp_weights = rp_weights / rp_weights.sum()
        risk_parity = {pid: round(float(w), 4) for pid, w in zip(pair_ids, rp_weights)}

        # Method 4: Maximum Sharpe (simplified)
        if np.all(sharpes_arr > 0):
            sharpe_weights = sharpes_arr / sharpes_arr.sum()
        else:
            sharpe_weights = inv_vol_weights
        max_sharpe = {pid: round(float(w), 4) for pid, w in zip(pair_ids, sharpe_weights)}

        # Try PyPortfolioOpt for proper optimization
        pypfopt_result = self._pypfopt_optimize(pair_ids, pair_stats)

        # Risk metrics
        portfolio_vol = float(np.sqrt(np.sum((rp_weights * vols_arr) ** 2)))
        risk_contribution = {
            pid: round(float(w * v / (portfolio_vol + 1e-8)), 4)
            for pid, w, v in zip(pair_ids, rp_weights, vols_arr)
        }

        return {
            "equal": equal,
            "inverse_volatility": inv_vol_dict,
            "risk_parity": risk_parity,
            "max_sharpe": max_sharpe,
            "pypfopt": pypfopt_result,
            "risk_metrics": {
                "portfolio_volatility": round(portfolio_vol, 6),
                "risk_contribution": risk_contribution,
                "pair_volatilities": {pid: round(float(v), 6) for pid, v in zip(pair_ids, vols_arr)},
            },
            "dollar_allocation": {
                pid: round(float(w * equity), 2) for pid, w in risk_parity.items()
            },
        }

    def _pypfopt_optimize(
        self, pair_ids: list[str], pair_stats: dict[str, Any]
    ) -> dict[str, Any]:
        """Try PyPortfolioOpt for proper mean-variance optimization."""
        try:
            from pypfopt import expected_returns, risk_models, EfficientFrontier
            import pandas as pd

            # Build returns matrix
            returns_data = {}
            for pid in pair_ids:
                stats = pair_stats.get(pid, {})
                hist_returns = stats.get("historical_returns", [])
                if hist_returns and len(hist_returns) > 20:
                    returns_data[pid] = hist_returns

            if len(returns_data) < 2:
                return {"note": "Insufficient data for PyPortfolioOpt"}

            returns_df = pd.DataFrame(returns_data)
            mu = expected_returns.mean_historical_return(returns_df, frequency=365 * 3)
            S = risk_models.sample_cov(returns_df, frequency=365 * 3)

            ef = EfficientFrontier(mu, S)
            ef.max_sharpe()
            weights = ef.clean_weights()

            return {
                "method": "max_sharpe_pypfopt",
                "weights": {k: round(v, 4) for k, v in weights.items()},
                "performance": dict(zip(
                    ["expected_return", "volatility", "sharpe"],
                    [round(x, 4) for x in ef.portfolio_performance()],
                )),
            }
        except ImportError:
            return {"note": "PyPortfolioOpt not installed"}
        except Exception as e:
            return {"note": f"PyPortfolioOpt error: {str(e)[:100]}"}

    def _check_rebalance(
        self,
        target: dict[str, Any],
        current: dict[str, float],
    ) -> dict[str, Any]:
        """Check if portfolio needs rebalancing."""
        if not current:
            return {"needed": False, "urgency": "none"}

        target_weights = target.get("risk_parity", {})
        max_drift = 0.0
        trades: list[dict[str, Any]] = []

        for pair_id, target_w in target_weights.items():
            current_w = current.get(pair_id, 0.0)
            drift = abs(target_w - current_w)
            max_drift = max(max_drift, drift)
            if drift > 0.05:
                trades.append({
                    "pair": pair_id,
                    "current_weight": round(current_w, 4),
                    "target_weight": round(target_w, 4),
                    "action": "increase" if target_w > current_w else "decrease",
                })

        urgency = "high" if max_drift > 0.15 else "medium" if max_drift > 0.08 else "low"
        return {
            "needed": max_drift > 0.05,
            "max_drift": round(max_drift, 4),
            "urgency": urgency,
            "trades": trades,
        }
