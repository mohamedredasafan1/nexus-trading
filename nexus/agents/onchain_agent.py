"""On-chain intelligence agent — exchange flows, whale tracking, DeFi metrics.

Monitors on-chain data to detect:
- Large exchange deposits (selling pressure)
- Whale accumulation (buying signal)
- Cross-venue funding rate divergence
- Open interest changes
- Stablecoin supply shifts
- DEX/CEX volume ratio shifts
- Smart money wallet tracking via Nansen/Arkham labels

Reference: HKUDS/AI-Trader (collective intelligence), Glassnode/Nansen patterns
"""

from __future__ import annotations

import json
import time
from typing import Any

import numpy as np
import structlog

from nexus.agents.agent_base import BaseAgent, AgentContext, AgentResult
from nexus.agents.prompt_templates import ONCHAIN_SYSTEM

logger = structlog.get_logger(__name__)


class OnChainAgent(BaseAgent):
    """
    On-chain intelligence analyst for the 8-agent swarm.

    Analyzes:
    1. Exchange net flows (BTC, ETH, stables)
    2. Whale wallet movements (>$1M transfers)
    3. Open interest changes across venues
    4. Funding rate divergence (venue arb signal)
    5. Stablecoin supply (USDT, USDC mints/burns)
    6. DEX volume ratio (retail vs institutional)
    7. Smart money addresses (Nansen labels)

    Impact on stat-arb:
    - Large exchange inflows → selling pressure → spread may widen
    - Whale accumulation → support building → spread may narrow
    - OI spikes → leverage buildup → liquidation cascade risk
    - Funding divergence → venue arb opportunity
    """

    name = "onchain"
    description = "On-chain exchange flows, whale tracking, OI analysis"
    use_deep_model = False  # Fast model

    # Thresholds
    WHALE_TRANSFER_MIN_USD = 1_000_000
    EXCHANGE_INFLOW_ALERT_BTC = 5000
    OI_CHANGE_ALERT_PCT = 10.0
    FUNDING_DIVERGENCE_MIN = 0.0005  # 0.05%/8h

    async def _analyze(self, context: AgentContext) -> AgentResult:
        market_data = context.to_market_context_str()

        # Gather on-chain metrics
        onchain_data = await self._gather_onchain_data(context)
        metrics = self._compute_onchain_metrics(context, onchain_data)

        # Assess impact on pair
        pair_impact = self._assess_pair_impact(context, metrics)

        metrics_str = json.dumps(metrics, indent=2, default=str)
        prompt = (
            f"Market data:\n{market_data}\n\n"
            f"On-chain metrics:\n{metrics_str}\n\n"
            f"Pair impact assessment:\n{json.dumps(pair_impact, indent=2)}\n\n"
            f"Analyze on-chain intelligence for {context.pair[0]}/{context.pair[1]}:\n"
            f"1. Are whales accumulating or distributing?\n"
            f"2. Is exchange flow supporting convergence or divergence?\n"
            f"3. Is open interest buildup creating liquidation risk?\n"
            f"4. Are there cross-venue funding arbitrage opportunities?\n"
            f"5. What is the net on-chain bias? (bullish/bearish/neutral)\n\n"
            f"Output JSON: stance, confidence, onchain_bias, whale_activity, "
            f"exchange_flow_signal, oi_risk, funding_arb_opportunity, reasoning"
        )

        response = await self._llm_call(ONCHAIN_SYSTEM, prompt)
        parsed = self._parse_json_response(response)

        stance = parsed.get("stance", self._extract_stance(response))
        confidence = parsed.get("confidence", self._extract_confidence(response))

        # High OI risk reduces confidence
        if metrics.get("oi_risk") == "high":
            confidence = min(confidence, 0.4)

        return AgentResult(
            stance=stance,
            confidence=confidence,
            reasoning=parsed.get("reasoning", response[:500]),
            data={
                "onchain_bias": parsed.get("onchain_bias", metrics.get("net_bias", "neutral")),
                "whale_activity": metrics.get("whale_activity", {}),
                "exchange_flows": metrics.get("exchange_flows", {}),
                "oi_analysis": metrics.get("oi_analysis", {}),
                "oi_risk": metrics.get("oi_risk", "low"),
                "funding_divergence": metrics.get("funding_divergence", {}),
                "stablecoin_flows": metrics.get("stablecoin_flows", {}),
                "smart_money_signals": metrics.get("smart_money_signals", []),
                "pair_impact": pair_impact,
                "alerts": metrics.get("alerts", []),
            },
        )

    async def _gather_onchain_data(self, context: AgentContext) -> dict[str, Any]:
        """Gather on-chain data from available sources."""
        data: dict[str, Any] = {}

        # Try LightRAG knowledge graph
        try:
            from nexus.data.lightrag_graph import LightRAGGraph
            graph = LightRAGGraph()
            pair_a, pair_b = context.pair
            results = await graph.query(
                f"On-chain metrics exchange flows whale activity for {pair_a} {pair_b}"
            )
            data["graph_context"] = results
        except Exception:
            data["graph_context"] = None

        # Try CCXT for multi-venue data
        try:
            from nexus.core.adapters.ccxt_router import CCXTRouter
            router = CCXTRouter()
            symbols = [f"{context.pair[0]}/USDT:USDT", f"{context.pair[1]}/USDT:USDT"]
            funding = await router.fetch_funding_rates(symbols)
            data["cross_venue_funding"] = funding
        except Exception:
            data["cross_venue_funding"] = {}

        return data

    def _compute_onchain_metrics(
        self, context: AgentContext, raw_data: dict[str, Any]
    ) -> dict[str, Any]:
        """Compute structured on-chain metrics from raw data."""
        add = context.additional_data or {}
        alerts: list[str] = []

        # Exchange flows
        btc_net_flow = add.get("net_exchange_flow_btc", 0)
        eth_net_flow = add.get("net_exchange_flow_eth", 0)
        stable_net_flow = add.get("stablecoin_net_mint", 0)

        exchange_flows = {
            "btc_net_flow": btc_net_flow,
            "eth_net_flow": eth_net_flow,
            "btc_signal": "selling" if btc_net_flow > self.EXCHANGE_INFLOW_ALERT_BTC else (
                "accumulation" if btc_net_flow < -self.EXCHANGE_INFLOW_ALERT_BTC else "neutral"
            ),
            "eth_signal": "selling" if eth_net_flow > 50000 else (
                "accumulation" if eth_net_flow < -50000 else "neutral"
            ),
        }

        if abs(btc_net_flow) > self.EXCHANGE_INFLOW_ALERT_BTC:
            alerts.append(f"BTC exchange net flow: {btc_net_flow:+,.0f} BTC")

        # Whale activity
        whale_transfers = add.get("whale_transfers_24h", [])
        whale_buy_vol = sum(t.get("usd", 0) for t in whale_transfers if t.get("direction") == "buy")
        whale_sell_vol = sum(t.get("usd", 0) for t in whale_transfers if t.get("direction") == "sell")

        whale_activity = {
            "transfers_24h": len(whale_transfers),
            "buy_volume_usd": whale_buy_vol,
            "sell_volume_usd": whale_sell_vol,
            "net_bias": "buying" if whale_buy_vol > whale_sell_vol * 1.3 else (
                "selling" if whale_sell_vol > whale_buy_vol * 1.3 else "neutral"
            ),
        }

        # Open interest analysis
        oi_btc = add.get("open_interest_btc", 0)
        oi_eth = add.get("open_interest_eth", 0)
        oi_change_pct = add.get("open_interest_change_pct", 0)

        oi_risk = "low"
        if oi_change_pct > self.OI_CHANGE_ALERT_PCT:
            oi_risk = "high"
            alerts.append(f"OI change +{oi_change_pct:.1f}% in 24h — liquidation risk")
        elif oi_change_pct > 5:
            oi_risk = "medium"

        oi_analysis = {
            "btc_oi_usd": oi_btc,
            "eth_oi_usd": oi_eth,
            "change_24h_pct": oi_change_pct,
            "risk_level": oi_risk,
        }

        # Funding divergence across venues
        cross_funding = raw_data.get("cross_venue_funding", {})
        funding_divergence = self._analyze_funding_divergence(cross_funding)

        # Stablecoin flows
        stablecoin_flows = {
            "net_mint_usd": stable_net_flow,
            "signal": "inflow" if stable_net_flow > 100_000_000 else (
                "outflow" if stable_net_flow < -100_000_000 else "neutral"
            ),
        }

        # Net bias
        signals = [
            exchange_flows.get("btc_signal", "neutral"),
            whale_activity.get("net_bias", "neutral"),
            stablecoin_flows.get("signal", "neutral"),
        ]
        bullish = sum(1 for s in signals if s in ("accumulation", "buying", "inflow"))
        bearish = sum(1 for s in signals if s in ("selling", "outflow"))
        net_bias = "bullish" if bullish > bearish else "bearish" if bearish > bullish else "neutral"

        return {
            "exchange_flows": exchange_flows,
            "whale_activity": whale_activity,
            "oi_analysis": oi_analysis,
            "oi_risk": oi_risk,
            "funding_divergence": funding_divergence,
            "stablecoin_flows": stablecoin_flows,
            "net_bias": net_bias,
            "alerts": alerts,
        }

    def _analyze_funding_divergence(
        self, cross_funding: dict[str, dict[str, float]]
    ) -> dict[str, Any]:
        """Analyze funding rate divergence across venues."""
        if len(cross_funding) < 2:
            return {"available": False}

        divergences: list[dict[str, Any]] = []
        symbols = set()
        for venue_rates in cross_funding.values():
            symbols.update(venue_rates.keys())

        for symbol in symbols:
            rates = {}
            for venue, venue_rates in cross_funding.items():
                if symbol in venue_rates:
                    rates[venue] = venue_rates[symbol]

            if len(rates) >= 2:
                max_venue = max(rates, key=rates.get)  # type: ignore
                min_venue = min(rates, key=rates.get)  # type: ignore
                spread = rates[max_venue] - rates[min_venue]
                if abs(spread) > self.FUNDING_DIVERGENCE_MIN:
                    divergences.append({
                        "symbol": symbol,
                        "long_venue": min_venue,
                        "short_venue": max_venue,
                        "spread": round(spread, 6),
                        "annualized_pct": round(spread * 3 * 365 * 100, 1),
                    })

        return {
            "available": True,
            "venues_compared": list(cross_funding.keys()),
            "divergences": divergences,
            "arb_opportunities": len(divergences),
        }

    def _assess_pair_impact(
        self, context: AgentContext, metrics: dict[str, Any]
    ) -> dict[str, Any]:
        """Assess how on-chain signals affect this specific pair."""
        pair_a, pair_b = context.pair
        impact: dict[str, Any] = {"pair": f"{pair_a}/{pair_b}"}

        # Exchange flow impact
        ef = metrics.get("exchange_flows", {})
        if pair_a.startswith("ETH"):
            impact["leg_a_flow"] = ef.get("eth_signal", "neutral")
        elif pair_a.startswith("BTC"):
            impact["leg_a_flow"] = ef.get("btc_signal", "neutral")
        else:
            impact["leg_a_flow"] = "unknown"

        # OI risk impact
        oi_risk = metrics.get("oi_risk", "low")
        if oi_risk == "high":
            impact["recommendation"] = "reduce_exposure"
        elif oi_risk == "medium":
            impact["recommendation"] = "monitor_closely"
        else:
            impact["recommendation"] = "normal_operation"

        return impact
