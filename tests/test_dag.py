import pytest

from nexus.agents.swarm.dag_executor import SwarmDAGExecutor


@pytest.mark.asyncio
async def test_swarm_dag_runs_in_order() -> None:
    ex: SwarmDAGExecutor[str] = SwarmDAGExecutor()

    async def a(ctx: dict) -> dict:
        _ = ctx
        return {"a": 1}

    async def b(ctx: dict) -> dict:
        return {"b": ctx["a"]["a"] + 1}

    ex.add_agent("a", a)
    ex.add_agent("b", b, depends_on=["a"])
    out = await ex.run()
    assert out["b"]["b"] == 2
