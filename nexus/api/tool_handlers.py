from __future__ import annotations

from typing import Any, Awaitable, Callable

import pandas as pd

from nexus.agents.deep_research import DeepResearchAgent
from nexus.agents.regime_detector import RegimeDetectorAgent
from nexus.agents.risk_manager import RiskManagerAgent
from nexus.data.lightrag_graph import LightRAGMarketGraph
from nexus.memory.mem0_client import Mem0Client
from nexus.quant.backtest_engine import run_spread_backtest
from nexus.quant.cointegration import find_cointegrated_pairs
from nexus.runtime.state import runtime_state

ToolFn = Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]


class NexusToolRegistry:
    """Seventeen MCP-style tools (Vibe-Trading pattern extended)."""

    def __init__(self) -> None:
        self._state: dict[str, Any] = {"positions": [], "spread": {}, "pairs": []}
        self._risk = RiskManagerAgent()
        self._regime = RegimeDetectorAgent()
        self._research = DeepResearchAgent()
        self._rag = LightRAGMarketGraph()
        self._mem0 = Mem0Client()

    def tools(self) -> dict[str, ToolFn]:
        return {
            "get_spread_state": self.get_spread_state,
            "get_positions": self.get_positions,
            "run_backtest": self.run_backtest,
            "get_regime": self.get_regime,
            "trigger_research": self.trigger_research,
            "get_agent_trace": self.get_agent_trace,
            "get_performance": self.get_performance,
            "list_pairs": self.list_pairs,
            "submit_paper_order": self.submit_paper_order,
            "pause_trading": self.pause_trading,
            "resume_trading": self.resume_trading,
            "get_memory_snippet": self.get_memory_snippet,
            "ingest_lightrag": self.ingest_lightrag,
            "get_funding_snapshot": self.get_funding_snapshot,
            "get_risk_limits": self.get_risk_limits,
            "run_cointegration_scan": self.run_cointegration_scan,
            "export_tv_pine": self.export_tv_pine,
        }

    async def get_spread_state(self, args: dict[str, Any]) -> dict[str, Any]:
        _ = args
        out = dict(self._state.get("spread", {}))
        out["trading_paused"] = runtime_state.snapshot()["trading_paused"]
        return out

    async def get_positions(self, args: dict[str, Any]) -> dict[str, Any]:
        _ = args
        snap = runtime_state.snapshot()
        return {"positions": snap["positions"] or self._state["positions"]}

    async def run_backtest(self, args: dict[str, Any]) -> dict[str, Any]:
        series = args.get("spread_series", [])
        s = pd.Series(series, dtype=float)
        res = run_spread_backtest(s, entry_z=float(args.get("entry_z", 2.0)))
        return {"sharpe": res.sharpe, "max_drawdown": res.max_drawdown, "pnl": res.pnl}

    async def get_regime(self, args: dict[str, Any]) -> dict[str, Any]:
        return await self._regime.run(args)

    async def trigger_research(self, args: dict[str, Any]) -> dict[str, Any]:
        return await self._research.run(args)

    async def get_agent_trace(self, args: dict[str, Any]) -> dict[str, Any]:
        return {"trace_id": args.get("trace_id"), "events": []}

    async def get_performance(self, args: dict[str, Any]) -> dict[str, Any]:
        _ = args
        return {"sharpe_30d": None, "llm_cost_usd": None}

    async def list_pairs(self, args: dict[str, Any]) -> dict[str, Any]:
        _ = args
        return {"pairs": self._state.get("pairs", [])}

    async def submit_paper_order(self, args: dict[str, Any]) -> dict[str, Any]:
        if runtime_state.snapshot()["trading_paused"]:
            return {"accepted": False, "reason": "trading_paused", "order": args}
        return {"accepted": True, "order": args}

    async def pause_trading(self, args: dict[str, Any]) -> dict[str, Any]:
        _ = args
        runtime_state.set_paused(True)
        return {"paused": True}

    async def resume_trading(self, args: dict[str, Any]) -> dict[str, Any]:
        _ = args
        runtime_state.set_paused(False)
        return {"paused": False}

    async def get_memory_snippet(self, args: dict[str, Any]) -> dict[str, Any]:
        q = args.get("query")
        if not q or not self._mem0.available:
            return {"query": q, "hits": [], "mem0": self._mem0.available}
        uid = str(args.get("user_id", "nexus"))
        hits = self._mem0.search(str(q), user_id=uid, top_k=int(args.get("top_k", 8)))
        return {"query": q, "hits": hits, "mem0": True}

    async def ingest_lightrag(self, args: dict[str, Any]) -> dict[str, Any]:
        cause = args.get("cause")
        effect = args.get("effect")
        if cause and effect:
            self._rag.add_causation(str(cause), str(effect), str(args.get("evidence", "")))
            return {"ingested": True, "nodes": self._rag.query_related(str(effect))}
        a, b = args.get("a"), args.get("b")
        rho = args.get("rho")
        if a and b and rho is not None:
            self._rag.add_correlation(str(a), str(b), float(rho))
            return {"ingested": True}
        return {"ingested": False}

    async def get_funding_snapshot(self, args: dict[str, Any]) -> dict[str, Any]:
        return {"instrument": args.get("instrument"), "rate": None}

    async def get_risk_limits(self, args: dict[str, Any]) -> dict[str, Any]:
        snap = runtime_state.snapshot()
        ctx = {
            "daily_pnl_pct": float(args.get("daily_pnl_pct", snap["daily_pnl_pct"])),
            "open_pairs": int(args.get("open_pairs", snap["open_pairs"])),
            "pair_correlation": float(args.get("pair_correlation", 0.0)),
        }
        return await self._risk.run(ctx)

    async def run_cointegration_scan(self, args: dict[str, Any]) -> dict[str, Any]:
        data = args.get("prices")
        if not data:
            return {"pairs": []}
        df = pd.DataFrame(data)
        pairs = find_cointegrated_pairs(df, max_pairs=int(args.get("max_pairs", 8)))
        return {"pairs": pairs}

    async def export_tv_pine(self, args: dict[str, Any]) -> dict[str, Any]:
        name = str(args.get("name", "NEXUS_Spread"))
        sym_a = str(args.get("symbol_a", "BINANCE:BTCUSDT.P"))
        sym_b = str(args.get("symbol_b", "BINANCE:ETHUSDT.P"))
        lb = int(args.get("lookback", 60))
        pine = f"""//@version=6
indicator(\"{name}\", overlay=false)
lookback = {lb}
a = request.security(\"{sym_a}\", timeframe.period, close)
b = request.security(\"{sym_b}\", timeframe.period, close)
spread = a / b
spreadZ = (spread - ta.sma(spread, lookback)) / ta.stdev(spread, lookback)
plot(spreadZ, title=\"Spread z-score\", color=color.teal)
hline(2.0)
hline(-2.0)
"""
        return {"pine_v6": pine}
