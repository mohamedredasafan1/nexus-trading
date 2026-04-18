import pytest

from nexus.agents.pipeline import build_default_swarm


@pytest.mark.asyncio
async def test_default_swarm_executes() -> None:
    ex = build_default_swarm()
    out = await ex.run({"z_score": 1.2, "spread_series": [0.1, 0.2, 0.15, 0.11], "pair_sharpes": [1.2, 0.9]})
    assert "mm_yield" in out
    assert out["risk_manager"].get("veto", False) in (True, False)
