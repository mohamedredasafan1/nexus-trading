"""MCP (Model Context Protocol) server — exposes NEXUS tools for AI agent discovery.

Provides 21 tools via MCP stdio protocol, enabling Claude/GPT/other LLMs
to discover and call NEXUS capabilities autonomously.

Tools:
1. get_spread_state — current z-score, hedge ratio, spread for active pairs
2. get_positions — list of open stat-arb positions
3. run_backtest — execute backtest on historical data
4. get_regime — current market regime classification
5. trigger_research — initiate deep research cycle
6. get_agent_trace — retrieve Langfuse trace for agent execution
7. get_performance — portfolio performance metrics
8. list_pairs — list cointegrated pair universe
9. submit_paper_order — submit order in paper trading mode
10. pause_trading — halt all trading activity
11. resume_trading — resume trading after pause
12. get_memory_snippet — recall agent memory via Supermemory
13. ingest_lightrag — ingest document into knowledge graph
14. get_funding_snapshot — current funding rates across venues
15. get_risk_limits — current circuit breaker and risk state
16. run_cointegration_scan — scan for new cointegrated pairs
17. export_tv_pine — generate TradingView Pine Script
18. get_skills_catalog — list all available Vibe-Trading skills
19. run_monte_carlo — execute Monte Carlo stress test
20. get_carry_summary — funding rate carry positions and yield
21. get_debate_result — latest agent debate outcome

Install: pip install "nexus[mcp]"
Run: nexus-mcp  OR  python -m nexus.api.mcp_server

Reference: HKUDS/Vibe-Trading MCP pattern
"""

from __future__ import annotations

import json
from typing import Any

import structlog

from nexus.api.tool_handlers import NexusToolRegistry

logger = structlog.get_logger(__name__)


# ── Tool Schemas ─────────────────────────────────────────────────────────────

TOOL_SCHEMAS: dict[str, dict[str, Any]] = {
    "get_spread_state": {
        "description": "Get current z-score, hedge ratio, and spread value for active pairs",
        "parameters": {
            "pair_id": {"type": "string", "description": "Optional pair ID filter"},
        },
    },
    "get_positions": {
        "description": "List all open stat-arb positions with P&L",
        "parameters": {},
    },
    "run_backtest": {
        "description": "Execute backtest on historical data for a pair",
        "parameters": {
            "pair": {"type": "string", "description": "Pair ID (e.g., ETH-BTC)"},
            "start_date": {"type": "string", "description": "Start date (YYYY-MM-DD)"},
            "end_date": {"type": "string", "description": "End date (YYYY-MM-DD)"},
        },
    },
    "get_regime": {
        "description": "Get current market regime (mean_reverting/trending/chaotic)",
        "parameters": {},
    },
    "trigger_research": {
        "description": "Trigger deep research cycle for a pair",
        "parameters": {
            "pair": {"type": "string", "description": "Pair to research"},
        },
    },
    "get_agent_trace": {
        "description": "Get Langfuse execution trace for an agent run",
        "parameters": {
            "trace_id": {"type": "string", "description": "Langfuse trace ID"},
        },
    },
    "get_performance": {
        "description": "Portfolio performance metrics (Sharpe, drawdown, P&L)",
        "parameters": {
            "period": {"type": "string", "description": "Time period (1d/7d/30d/all)"},
        },
    },
    "list_pairs": {
        "description": "List all cointegrated pairs in the trading universe",
        "parameters": {},
    },
    "submit_paper_order": {
        "description": "Submit an order in paper trading mode",
        "parameters": {
            "pair_id": {"type": "string"},
            "side": {"type": "string", "description": "long_spread or short_spread"},
            "size_usd": {"type": "number"},
        },
    },
    "pause_trading": {
        "description": "Halt all trading activity immediately",
        "parameters": {"reason": {"type": "string"}},
    },
    "resume_trading": {
        "description": "Resume trading after a pause",
        "parameters": {},
    },
    "get_memory_snippet": {
        "description": "Recall agent memory from Supermemory",
        "parameters": {
            "query": {"type": "string", "description": "Memory recall query"},
            "limit": {"type": "integer", "description": "Max results"},
        },
    },
    "ingest_lightrag": {
        "description": "Ingest a document into the LightRAG knowledge graph",
        "parameters": {
            "content": {"type": "string"},
            "source": {"type": "string"},
        },
    },
    "get_funding_snapshot": {
        "description": "Get current funding rates for all tracked instruments",
        "parameters": {},
    },
    "get_risk_limits": {
        "description": "Get current circuit breaker state and risk limits",
        "parameters": {},
    },
    "run_cointegration_scan": {
        "description": "Scan for new cointegrated pairs",
        "parameters": {
            "universe": {"type": "string", "description": "Asset universe filter"},
        },
    },
    "export_tv_pine": {
        "description": "Generate TradingView Pine Script for a pair",
        "parameters": {
            "pair_id": {"type": "string"},
        },
    },
    "get_skills_catalog": {
        "description": "List all available Vibe-Trading skills",
        "parameters": {
            "category": {"type": "string", "description": "Optional category filter"},
        },
    },
    "run_monte_carlo": {
        "description": "Run Monte Carlo stress test simulation",
        "parameters": {
            "n_simulations": {"type": "integer", "description": "Number of simulations"},
            "pair_id": {"type": "string"},
        },
    },
    "get_carry_summary": {
        "description": "Get funding rate carry positions and yield",
        "parameters": {},
    },
    "get_debate_result": {
        "description": "Get latest agent debate outcome for a pair",
        "parameters": {
            "pair_id": {"type": "string"},
        },
    },
}


def _register(mcp: object, reg: NexusToolRegistry) -> None:
    """Register all NEXUS tools with the MCP server."""
    tools = reg.tools()

    async def get_spread_state(args: dict | None = None) -> dict:
        return await tools["get_spread_state"](args or {})

    async def get_positions(args: dict | None = None) -> dict:
        return await tools["get_positions"](args or {})

    async def run_backtest(args: dict | None = None) -> dict:
        return await tools["run_backtest"](args or {})

    async def get_regime(args: dict | None = None) -> dict:
        return await tools["get_regime"](args or {})

    async def trigger_research(args: dict | None = None) -> dict:
        return await tools["trigger_research"](args or {})

    async def get_agent_trace(args: dict | None = None) -> dict:
        return await tools["get_agent_trace"](args or {})

    async def get_performance(args: dict | None = None) -> dict:
        return await tools["get_performance"](args or {})

    async def list_pairs(args: dict | None = None) -> dict:
        return await tools["list_pairs"](args or {})

    async def submit_paper_order(args: dict | None = None) -> dict:
        return await tools["submit_paper_order"](args or {})

    async def pause_trading(args: dict | None = None) -> dict:
        return await tools["pause_trading"](args or {})

    async def resume_trading(args: dict | None = None) -> dict:
        return await tools["resume_trading"](args or {})

    async def get_memory_snippet(args: dict | None = None) -> dict:
        return await tools["get_memory_snippet"](args or {})

    async def ingest_lightrag(args: dict | None = None) -> dict:
        return await tools["ingest_lightrag"](args or {})

    async def get_funding_snapshot(args: dict | None = None) -> dict:
        return await tools["get_funding_snapshot"](args or {})

    async def get_risk_limits(args: dict | None = None) -> dict:
        return await tools["get_risk_limits"](args or {})

    async def run_cointegration_scan(args: dict | None = None) -> dict:
        return await tools["run_cointegration_scan"](args or {})

    async def export_tv_pine(args: dict | None = None) -> dict:
        return await tools["export_tv_pine"](args or {})

    async def get_skills_catalog(args: dict | None = None) -> dict:
        """List available Vibe-Trading skills."""
        try:
            from nexus.skills.catalog import SkillsCatalog
            catalog = SkillsCatalog()
            category = (args or {}).get("category")
            skills = catalog.list_skills(category=category) if hasattr(catalog, "list_skills") else []
            return {"skills": skills, "total": len(skills)}
        except Exception as e:
            return {"error": str(e)}

    async def run_monte_carlo(args: dict | None = None) -> dict:
        """Run Monte Carlo stress test."""
        try:
            from nexus.quant.monte_carlo import MonteCarloEngine
            engine = MonteCarloEngine()
            n = (args or {}).get("n_simulations", 1000)
            pair_id = (args or {}).get("pair_id", "ETH-BTC")
            result = engine.run(n_simulations=n)
            return {"pair_id": pair_id, "result": result}
        except Exception as e:
            return {"error": str(e)}

    async def get_carry_summary(args: dict | None = None) -> dict:
        """Get carry position summary."""
        return {"note": "Carry harvester summary — connect to live instance"}

    async def get_debate_result(args: dict | None = None) -> dict:
        """Get latest debate result."""
        return {"note": "Debate result — connect to live instance"}

    # Register all tools with MCP
    dec = getattr(mcp, "tool")
    for fn in [
        get_spread_state, get_positions, run_backtest, get_regime,
        trigger_research, get_agent_trace, get_performance, list_pairs,
        submit_paper_order, pause_trading, resume_trading, get_memory_snippet,
        ingest_lightrag, get_funding_snapshot, get_risk_limits,
        run_cointegration_scan, export_tv_pine, get_skills_catalog,
        run_monte_carlo, get_carry_summary, get_debate_result,
    ]:
        dec()(fn)

    logger.info("mcp_tools_registered", count=21)


def build_server():  # pragma: no cover - optional dependency
    """Build the MCP server with all tools registered."""
    from mcp.server.fastmcp import FastMCP

    mcp = FastMCP(
        "nexus",
        description="NEXUS Neural Expert Unified System — Delta-neutral stat-arb engine",
    )
    _register(mcp, NexusToolRegistry())
    logger.info("mcp_server_built", tools=21)
    return mcp


def get_tool_schemas() -> dict[str, dict[str, Any]]:
    """Get all tool schemas for documentation/discovery."""
    return TOOL_SCHEMAS


def main() -> None:
    try:
        mcp = build_server()
        mcp.run()
    except ImportError as exc:
        print('Install MCP extras: pip install "nexus[mcp]"')
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
