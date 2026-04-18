"""Deep research agent — deer-flow pattern: plan → research → review → brief.

Runs nightly at 23:00 UTC. Generates structured morning briefs for all agents.
Researches: FOMC calendar, CPI/PPI, exchange listings, protocol upgrades,
whale wallet changes, liquidation cascades, regulatory developments.

Reference: bytedance/deer-flow (planner-researcher-reviewer loop)
"""

from __future__ import annotations

import json
import time
from typing import Any

import structlog

from nexus.agents.agent_base import BaseAgent, AgentContext, AgentResult
from nexus.agents.prompt_templates import DEEP_RESEARCH_SYSTEM

logger = structlog.get_logger(__name__)


class DeepResearchAgent(BaseAgent):
    """
    Deep research using Deer-Flow pattern: plan → research → review.

    Three-phase cycle:
    1. PLANNER: identifies what to research for tomorrow
       - FOMC, CPI, PPI dates
       - Exchange listings/delistings
       - Protocol upgrades (Ethereum, Solana, etc.)
       - Whale wallet movements
       - Major liquidation events
    2. RESEARCHERS: gather from web search, Telegram, Glassnode, CoinDesk
    3. REVIEWER: synthesizes into structured morning brief consumed by all agents

    Output: Structured morning brief with risk events, actionable insights,
    and pair-specific impact assessments.
    """

    name = "deep_research"
    description = "Macro and event research with morning brief generation"
    use_deep_model = True  # Claude claude-sonnet-4-6 for thorough research

    # ── Research Categories ──────────────────────────────────────────────────

    RESEARCH_CATEGORIES = [
        "macro_calendar",       # FOMC, CPI, PPI, GDP, employment
        "exchange_events",      # Listings, delistings, maintenance, exploits
        "protocol_upgrades",    # Hard forks, upgrades, EIPs
        "whale_activity",       # Large wallet movements, exchange deposits
        "liquidation_risk",     # OI buildup, funding spikes, leverage analysis
        "regulatory",           # SEC actions, legislation, country bans
        "sentiment_shifts",     # F&G extremes, social volume spikes
        "cross_market",         # US equities correlation, DXY, bonds
    ]

    async def _analyze(self, context: AgentContext) -> AgentResult:
        market_data = context.to_market_context_str()

        # Phase 1: PLAN — identify research priorities
        research_plan = self._create_research_plan(context)

        # Phase 2: GATHER — collect data from all sources
        research_inputs = await self._gather_all_research(context, research_plan)
        research_str = json.dumps(research_inputs, indent=2, default=str)

        # Phase 3: SYNTHESIZE — LLM generates morning brief
        prompt = self._build_research_prompt(market_data, research_str, context)

        response = await self._llm_call(DEEP_RESEARCH_SYSTEM, prompt)
        parsed = self._parse_json_response(response)

        # Extract structured outputs
        stance = parsed.get("stance", self._extract_stance(response))
        confidence = parsed.get("confidence", self._extract_confidence(response))
        recommendation = parsed.get("recommendation", "proceed")

        if recommendation == "halt":
            stance = "hold"
            confidence = max(confidence, 0.8)
        elif recommendation == "caution":
            confidence = max(confidence - 0.1, 0.1)

        morning_brief = self._build_morning_brief(parsed, response)

        return AgentResult(
            stance=stance,
            confidence=confidence,
            reasoning=morning_brief[:500],
            data={
                "macro_events": parsed.get("macro_events", []),
                "protocol_news": parsed.get("protocol_news", []),
                "exchange_events": parsed.get("exchange_events", []),
                "whale_alerts": parsed.get("whale_alerts", []),
                "liquidation_risk": parsed.get("liquidation_risk", {}),
                "regulatory_updates": parsed.get("regulatory_updates", []),
                "cross_market_signals": parsed.get("cross_market_signals", {}),
                "narrative": parsed.get("narrative", ""),
                "risk_events_next_7d": parsed.get("risk_events_next_7d", []),
                "pair_impact": parsed.get("pair_impact", {}),
                "recommendation": recommendation,
                "morning_brief": morning_brief,
                "research_plan": research_plan,
            },
        )

    def _create_research_plan(self, context: AgentContext) -> dict[str, Any]:
        """Phase 1: Plan what to research based on current context."""
        pair_a, pair_b = context.pair
        plan = {
            "priority_categories": [],
            "pair_specific_queries": [],
            "time_horizon": "7_days",
        }

        # Always check macro calendar
        plan["priority_categories"].append("macro_calendar")

        # If regime is trending/chaotic, prioritize whale and liquidation risk
        if context.regime in ("trending", "chaotic"):
            plan["priority_categories"].extend(["whale_activity", "liquidation_risk"])
        else:
            plan["priority_categories"].extend(["protocol_upgrades", "exchange_events"])

        # Pair-specific queries
        plan["pair_specific_queries"] = [
            f"Upcoming events for {pair_a} in next 7 days",
            f"Upcoming events for {pair_b} in next 7 days",
            f"Protocol upgrades affecting {pair_a} or {pair_b}",
            f"Exchange listing/delisting of {pair_a} {pair_b}",
        ]

        # If z-score is extreme, check for structural break catalysts
        if abs(context.z_score) > 3.0:
            plan["priority_categories"].append("regulatory")
            plan["pair_specific_queries"].append(
                f"Why is {pair_a}/{pair_b} spread diverging?"
            )

        return plan

    async def _gather_all_research(
        self, context: AgentContext, plan: dict[str, Any]
    ) -> dict[str, Any]:
        """Phase 2: Gather data from all research sources."""
        research: dict[str, Any] = {}

        # Basic context always available
        research["pair_context"] = self._gather_pair_context(context)
        research["market_state"] = self._gather_market_state(context)

        # Try to get OpenBB macro data
        research["macro"] = await self._fetch_macro_data()

        # Try to get on-chain data
        research["onchain"] = await self._fetch_onchain_data(context)

        # Try to get news/sentiment
        research["news"] = await self._fetch_news_data(context)

        # Memory: what did we learn from past research?
        research["memory"] = await self._recall_past_research(context)

        return research

    def _gather_pair_context(self, context: AgentContext) -> dict[str, Any]:
        """Pair-specific context for research."""
        return {
            "pair": list(context.pair),
            "current_regime": context.regime,
            "z_score": context.z_score,
            "correlation": context.correlation,
            "half_life": context.half_life,
            "prev_research": context.research_brief[:300] if context.research_brief else "None",
            "recent_trades": context.recent_trades[:5],
        }

    def _gather_market_state(self, context: AgentContext) -> dict[str, Any]:
        """General market state."""
        add = context.additional_data or {}
        return {
            "btc_price": add.get("btc_price", "unknown"),
            "eth_price": add.get("eth_price", "unknown"),
            "total_market_cap": add.get("total_market_cap", "unknown"),
            "btc_dominance": add.get("btc_dominance", "unknown"),
            "fear_greed_index": add.get("fear_greed", "unknown"),
            "funding_btc": add.get("funding_btc", "unknown"),
            "funding_eth": add.get("funding_eth", "unknown"),
        }

    async def _fetch_macro_data(self) -> dict[str, Any]:
        """Fetch macro data from OpenBB."""
        try:
            from nexus.data.openbb_client import OpenBBClient
            client = OpenBBClient()
            return await client.build_macro_context()
        except Exception as e:
            logger.debug("research_macro_error", error=str(e))
            return {"note": "OpenBB unavailable"}

    async def _fetch_onchain_data(self, context: AgentContext) -> dict[str, Any]:
        """Fetch on-chain data."""
        try:
            from nexus.data.lightrag_graph import LightRAGGraph
            graph = LightRAGGraph()
            pair_a, pair_b = context.pair
            results = await graph.query(
                f"Recent events and developments for {pair_a} and {pair_b}"
            )
            return {"graph_context": results[:3] if isinstance(results, list) else str(results)[:500]}
        except Exception as e:
            logger.debug("research_onchain_error", error=str(e))
            return {"note": "LightRAG unavailable"}

    async def _fetch_news_data(self, context: AgentContext) -> dict[str, Any]:
        """Fetch news/sentiment data."""
        return {"note": "News sources configured via OpenBB"}

    async def _recall_past_research(self, context: AgentContext) -> dict[str, Any]:
        """Recall relevant past research from memory."""
        try:
            from nexus.memory.supermemory_mcp import SupermemoryClient
            client = SupermemoryClient()
            await client.connect()
            results = await client.recall(
                f"Research brief for {context.pair[0]}/{context.pair[1]} pair",
                limit=3,
                category="research",
            )
            return {"past_briefs": results}
        except Exception:
            return {"past_briefs": []}

    def _build_research_prompt(
        self, market_data: str, research_str: str, context: AgentContext
    ) -> str:
        """Build the research synthesis prompt."""
        return (
            f"=== MARKET DATA ===\n{market_data}\n\n"
            f"=== RESEARCH DATA ===\n{research_str}\n\n"
            f"=== TASK ===\n"
            f"You are running the NIGHTLY DEEP RESEARCH cycle for pair "
            f"{context.pair[0]}/{context.pair[1]}.\n\n"
            f"Provide a structured analysis:\n"
            f"1. MACRO EVENTS: upcoming events in the next 7 days that could affect this pair\n"
            f"2. PROTOCOL NEWS: any protocol-specific risks or catalysts\n"
            f"3. EXCHANGE EVENTS: listings, delistings, maintenance windows\n"
            f"4. WHALE ALERTS: large wallet movements or exchange deposits\n"
            f"5. LIQUIDATION RISK: OI buildup, funding anomalies, leverage\n"
            f"6. REGULATORY: any regulatory actions or legislation\n"
            f"7. CROSS-MARKET: equity correlation, DXY impact, bond yields\n"
            f"8. PAIR IMPACT: specific impact on {context.pair[0]}/{context.pair[1]} spread\n"
            f"9. RECOMMENDATION: 'proceed' / 'caution' / 'halt' with reasoning\n"
            f"10. MORNING BRIEF: 3-5 sentence executive summary for all agents\n\n"
            f"Output as JSON with keys: macro_events, protocol_news, exchange_events, "
            f"whale_alerts, liquidation_risk, regulatory_updates, cross_market_signals, "
            f"pair_impact, recommendation, stance, confidence, narrative, "
            f"risk_events_next_7d, morning_brief"
        )

    def _build_morning_brief(self, parsed: dict[str, Any], raw_response: str) -> str:
        """Build readable morning brief from parsed response."""
        brief = parsed.get("morning_brief", "")
        if brief:
            return brief
        narrative = parsed.get("narrative", "")
        if narrative:
            return narrative
        return raw_response[:500]

    # ── Scheduled Execution ──────────────────────────────────────────────────

    async def generate_morning_brief(self, context: AgentContext) -> str:
        """Generate standalone morning brief (called by scheduler at 23:00 UTC)."""
        result = await self.run(context)
        brief = result.data.get("morning_brief", "")
        if not brief:
            brief = result.reasoning

        # Store in memory for future reference
        await self._store_brief(context, brief)

        return brief

    async def _store_brief(self, context: AgentContext, brief: str) -> None:
        """Store morning brief in persistent memory."""
        try:
            from nexus.memory.supermemory_mcp import SupermemoryClient
            client = SupermemoryClient()
            await client.connect()
            await client.remember(
                brief,
                category="research",
                metadata={
                    "pair": list(context.pair),
                    "regime": context.regime,
                    "z_score": context.z_score,
                    "type": "morning_brief",
                },
            )
        except Exception:
            pass

    async def run_full_research_cycle(
        self, pairs: list[tuple[str, str]], base_context: AgentContext
    ) -> dict[str, str]:
        """Run full nightly research cycle for all active pairs."""
        briefs: dict[str, str] = {}
        for pair in pairs:
            ctx = AgentContext(
                pair=pair,
                z_score=base_context.z_score,
                half_life=base_context.half_life,
                correlation=base_context.correlation,
                regime=base_context.regime,
            )
            brief = await self.generate_morning_brief(ctx)
            pair_id = f"{pair[0]}-{pair[1]}"
            briefs[pair_id] = brief
            logger.info("research_brief_generated", pair=pair_id, length=len(brief))
        return briefs
