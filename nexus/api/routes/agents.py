"""Agent swarm routes — status, trigger, debate results, traces."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, BackgroundTasks
from pydantic import BaseModel

from nexus.runtime.state import runtime_state

router = APIRouter(prefix="/agents", tags=["agents"])


class SignalRequest(BaseModel):
    pair: list[str]
    z_score: float
    spread_value: float = 0.0
    hedge_ratio: float = 1.0
    price_a: float = 0.0
    price_b: float = 0.0
    regime: str = "unknown"
    half_life: float = 60.0
    correlation: float = 0.5
    adf_pvalue: float = 0.05


class ResearchRequest(BaseModel):
    pair: list[str]
    force: bool = False


@router.get("/status")
async def agent_status() -> dict[str, Any]:
    """Get agent swarm status."""
    snap = runtime_state.snapshot()
    return {
        "agent_run_count": snap["agent_run_count"],
        "last_agent_run_ts": snap["last_agent_run_ts"],
        "current_regime": snap["current_regime"],
        "regime_confidence": snap["regime_confidence"],
        "llm_calls_today": snap["llm_calls_today"],
        "llm_cost_today_usd": snap["llm_cost_today_usd"],
    }


@router.post("/run-signal")
async def run_agent_signal(
    req: SignalRequest, background: BackgroundTasks
) -> dict[str, Any]:
    """Submit a spread signal for agent swarm processing."""
    import structlog
    logger = structlog.get_logger(__name__)

    from nexus.models.signals import SpreadSignal, RegimeState

    signal = SpreadSignal(
        pair=tuple(req.pair),
        z_score=req.z_score,
        spread_value=req.spread_value,
        hedge_ratio=req.hedge_ratio,
        price_a=req.price_a,
        price_b=req.price_b,
        regime=(
            RegimeState(req.regime)
            if req.regime in [e.value for e in RegimeState]
            else RegimeState.UNKNOWN
        ),
        half_life=req.half_life,
        correlation=req.correlation,
        adf_pvalue=req.adf_pvalue,
    )

    async def _run_swarm() -> None:
        try:
            from nexus.agents.pipeline import run_swarm_pipeline
            decision = await run_swarm_pipeline(signal)
            runtime_state.record_agent_run(decision.to_dict())
        except Exception as e:
            logger.error("swarm_pipeline_error", error=str(e))

    background.add_task(_run_swarm)

    return {
        "status": "submitted",
        "pair": req.pair,
        "z_score": req.z_score,
    }


@router.get("/last-decision")
async def last_decision() -> dict[str, Any]:
    """Get the most recent agent swarm decision."""
    snap = runtime_state.snapshot()
    decision = snap.get("last_agent_decision") or runtime_state.last_agent_decision
    if not decision:
        return {"decision": None, "message": "No agent decision recorded yet"}
    return {"decision": decision}


@router.post("/trigger-research")
async def trigger_research(
    req: ResearchRequest, background: BackgroundTasks
) -> dict[str, Any]:
    """Trigger deep research cycle for a pair."""
    import structlog
    logger = structlog.get_logger(__name__)

    async def _run_research() -> None:
        try:
            from nexus.agents.deep_research import DeepResearchAgent
            from nexus.agents.agent_base import AgentContext

            agent = DeepResearchAgent()
            ctx = AgentContext(
                pair=tuple(req.pair),
                z_score=0.0,
                half_life=60.0,
                correlation=0.8,
                regime="unknown",
            )
            brief = await agent.generate_morning_brief(ctx)
            with runtime_state.lock:
                runtime_state.last_research_brief = brief
                runtime_state.last_research_ts = __import__("time").time()
        except Exception as e:
            logger.error("research_trigger_error", error=str(e))

    background.add_task(_run_research)

    return {
        "status": "research_triggered",
        "pair": req.pair,
    }


@router.get("/research/latest")
async def get_latest_research() -> dict[str, Any]:
    """Get the latest research brief."""
    return {
        "brief": runtime_state.last_research_brief or "No research brief available",
        "ts": runtime_state.last_research_ts,
    }


@router.get("/debate/{pair_id}")
async def get_debate_result(pair_id: str) -> dict[str, Any]:
    """Get latest debate result for a pair."""
    decision = runtime_state.last_agent_decision
    if decision and decision.get("pair_id") == pair_id:
        return {
            "pair_id": pair_id,
            "debate": decision.get("debate_rounds", []),
            "consensus": decision.get("consensus", {}),
            "final_action": decision.get("action", ""),
        }
    return {"pair_id": pair_id, "debate": None, "message": "No debate data for this pair"}


@router.get("/trace/{trace_id}")
async def get_agent_trace(trace_id: str) -> dict[str, Any]:
    """Get Langfuse trace for an agent run."""
    try:
        from nexus.observability.langfuse_tracer import NexusTracer
        tracer = NexusTracer()
        trace = tracer.get_trace(trace_id) if hasattr(tracer, "get_trace") else None
        if trace:
            return {"trace_id": trace_id, "trace": trace}
    except Exception:
        pass
    return {"trace_id": trace_id, "trace": None, "message": "Trace not found"}
