"""DAG executor — parallel agent execution with dependency resolution and tracing."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any

import networkx as nx
import structlog

from nexus.agents.agent_base import BaseAgent, AgentContext, AgentResult

logger = structlog.get_logger(__name__)


@dataclass(slots=True)
class DAGExecutionResult:
    """Result from a full DAG execution cycle."""
    results: dict[str, AgentResult] = field(default_factory=dict)
    execution_order: list[list[str]] = field(default_factory=list)
    total_latency_ms: float = 0.0
    errors: list[str] = field(default_factory=list)
    completed: bool = False
    trace_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "results": {name: r.to_dict() for name, r in self.results.items()},
            "execution_order": self.execution_order,
            "total_latency_ms": round(self.total_latency_ms, 1),
            "errors": self.errors,
            "completed": self.completed,
            "trace_id": self.trace_id,
        }

    def get_consensus_stance(self) -> str:
        """Determine consensus stance from all agent results."""
        stances: dict[str, int] = {}
        for r in self.results.values():
            stances[r.stance] = stances.get(r.stance, 0) + 1
        if not stances:
            return "hold"
        return max(stances, key=stances.get)  # type: ignore

    def get_avg_confidence(self) -> float:
        if not self.results:
            return 0.0
        return sum(r.confidence for r in self.results.values()) / len(self.results)

    def is_risk_vetoed(self) -> bool:
        risk = self.results.get("risk_manager")
        if risk:
            return risk.data.get("veto", False)
        return False


class SwarmDAGExecutor:
    """
    DAG-based agent execution engine.
    - Respects dependency graph (e.g., regime_detector before analysts)
    - Runs independent agents in parallel
    - Supports timeout per agent
    - Error recovery: partial execution continues
    - Langfuse tracing integration
    """

    def __init__(
        self,
        agents: dict[str, BaseAgent] | None = None,
        dag: nx.DiGraph | None = None,
        timeout_per_agent: float = 30.0,
    ) -> None:
        self._agents: dict[str, BaseAgent] = agents or {}
        self._dag: nx.DiGraph = dag or nx.DiGraph()
        self._timeout = timeout_per_agent
        self._execution_count = 0

    def register_agent(self, name: str, agent: BaseAgent, depends_on: list[str] | None = None) -> None:
        """Register an agent with optional dependencies."""
        self._agents[name] = agent
        self._dag.add_node(name)
        for dep in (depends_on or []):
            if dep not in self._dag:
                self._dag.add_node(dep)
            self._dag.add_edge(dep, name)

    def add_agent(self, name: str, agent: Any, depends_on: list[str] | None = None) -> None:
        """Alias for register_agent — also accepts raw callables for simple usage."""
        self._agents[name] = agent  # type: ignore[assignment]
        self._dag.add_node(name)
        for dep in (depends_on or []):
            if dep not in self._dag:
                self._dag.add_node(dep)
            self._dag.add_edge(dep, name)

    def set_dag(self, dag: nx.DiGraph) -> None:
        self._dag = dag

    async def run(self, ctx: dict | None = None) -> dict:
        """Simple execution: run all agents with a plain dict context (for testing)."""
        results: dict[str, Any] = {}
        ctx = ctx or {}

        agent_ctx = AgentContext(
            z_score=ctx.get("z_score", 0.0),
            additional_data={k: v for k, v in ctx.items() if k != "z_score"},
        )

        try:
            order = list(nx.topological_generations(self._dag))
        except Exception:
            order = [[n] for n in self._dag.nodes]

        for generation in order:
            tasks = []
            for name in generation:
                agent = self._agents.get(name)
                if agent is None:
                    continue
                if isinstance(agent, BaseAgent):
                    tasks.append((name, agent.run(agent_ctx)))
                elif callable(agent):
                    tasks.append((name, agent({**ctx, **results})))
                else:
                    tasks.append((name, None))

            for name, coro in tasks:
                if coro is not None:
                    try:
                        result = await asyncio.wait_for(coro, timeout=self._timeout)
                        if isinstance(result, AgentResult):
                            results[name] = result.data
                        else:
                            results[name] = result
                    except Exception:
                        results[name] = {"error": "agent_failed"}
        return results

    async def execute(self, context: AgentContext) -> DAGExecutionResult:
        """Execute all agents respecting the DAG dependency order."""
        start = time.time()
        self._execution_count += 1
        result = DAGExecutionResult()

        try:
            execution_order = list(nx.topological_generations(self._dag))
        except nx.NetworkXUnfeasible:
            result.errors.append("DAG contains a cycle — cannot execute")
            return result

        result.execution_order = [[str(n) for n in gen] for gen in execution_order]

        logger.info(
            "dag_execution_start",
            execution_id=self._execution_count,
            layers=len(execution_order),
            total_agents=len(self._agents),
        )

        for layer_idx, layer in enumerate(execution_order):
            # Run all agents in this layer in parallel
            tasks = {}
            for agent_name in layer:
                agent_name_str = str(agent_name)
                if agent_name_str not in self._agents:
                    result.errors.append(f"Agent '{agent_name_str}' not found in registry")
                    continue

                # Inject results from previous layers into context
                enriched_context = self._enrich_context(context, result.results)
                tasks[agent_name_str] = asyncio.create_task(
                    self._run_with_timeout(agent_name_str, enriched_context)
                )

            if tasks:
                done, pending = await asyncio.wait(tasks.values(), return_when=asyncio.ALL_COMPLETED)
                for agent_name_str, task in tasks.items():
                    try:
                        agent_result = task.result()
                        result.results[agent_name_str] = agent_result
                    except Exception as e:
                        error_msg = f"Agent '{agent_name_str}' failed: {str(e)}"
                        result.errors.append(error_msg)
                        result.results[agent_name_str] = AgentResult(
                            agent_name=agent_name_str,
                            stance="hold",
                            confidence=0.1,
                            reasoning=f"Error: {str(e)}",
                            error=str(e),
                        )

                logger.info(
                    "dag_layer_complete",
                    layer=layer_idx,
                    agents=[str(n) for n in layer],
                    latency_ms=round((time.time() - start) * 1000, 1),
                )

        result.total_latency_ms = (time.time() - start) * 1000
        result.completed = True

        logger.info(
            "dag_execution_complete",
            execution_id=self._execution_count,
            total_ms=round(result.total_latency_ms, 1),
            agents_run=len(result.results),
            errors=len(result.errors),
        )

        return result

    async def _run_with_timeout(self, agent_name: str, context: AgentContext) -> AgentResult:
        """Run agent with timeout protection."""
        try:
            return await asyncio.wait_for(
                self._agents[agent_name].run(context),
                timeout=self._timeout,
            )
        except asyncio.TimeoutError:
            logger.warning("agent_timeout", agent=agent_name, timeout=self._timeout)
            return AgentResult(
                agent_name=agent_name,
                stance="hold",
                confidence=0.1,
                reasoning=f"Agent timed out after {self._timeout}s",
                error="timeout",
            )

    def _enrich_context(
        self,
        base_context: AgentContext,
        previous_results: dict[str, AgentResult],
    ) -> AgentContext:
        """Enrich context with results from previous DAG layers."""
        enriched = AgentContext(
            pair=base_context.pair,
            z_score=base_context.z_score,
            spread_value=base_context.spread_value,
            hedge_ratio=base_context.hedge_ratio,
            price_a=base_context.price_a,
            price_b=base_context.price_b,
            regime=base_context.regime,
            half_life=base_context.half_life,
            correlation=base_context.correlation,
            adf_pvalue=base_context.adf_pvalue,
            funding_rate_a=base_context.funding_rate_a,
            funding_rate_b=base_context.funding_rate_b,
            book_imbalance_a=base_context.book_imbalance_a,
            book_imbalance_b=base_context.book_imbalance_b,
            recent_trades=base_context.recent_trades,
            memory_snippets=list(base_context.memory_snippets),
            research_brief=base_context.research_brief,
            additional_data=dict(base_context.additional_data),
        )

        # Inject previous results
        for name, res in previous_results.items():
            enriched.additional_data[f"{name}_result"] = res.to_dict()

            # Special enrichments
            if name == "regime_detector":
                regime = res.data.get("regime", "unknown")
                enriched.regime = regime
                enriched.additional_data["regime_confidence"] = res.confidence

            if name == "deep_research":
                brief = res.data.get("morning_brief", res.reasoning[:500])
                enriched.research_brief = brief

            if name == "bull_analyst":
                enriched.additional_data["bull_reasoning"] = res.reasoning

            if name == "bear_analyst":
                enriched.additional_data["bear_reasoning"] = res.reasoning

            if name == "sentiment":
                enriched.additional_data["sentiment_data"] = res.data

        return enriched

    @property
    def agent_names(self) -> list[str]:
        return list(self._agents.keys())

    @property
    def execution_count(self) -> int:
        return self._execution_count
