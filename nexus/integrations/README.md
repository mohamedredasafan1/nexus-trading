# Upstream integration map

Vendored source lives in `external/` (shallow clones). Re-run `scripts/bootstrap.ps1` on a fresh machine.

| Capability | Path | NEXUS wiring |
|------------|------|----------------|
| Execution | `external/nautilus_trader` | `nexus.core.strategies`, `ensure_vendor_paths()` + optional `pip install nautilus_trader` |
| Debate agents | `external/trading_agents` | Import or subprocess their graph from `nexus.agents.debate` |
| Swarm + 68 skills | `external/vibe_trading` | `nexus.skills.catalog` indexes `agent/src/skills/**/SKILL.md` |
| Graph RAG | `external/lightrag` | `nexus.data.lightrag_graph` + full LightRAG when you install its deps |
| Collective signals | `external/ai_trader` | FastAPI workers + signal payloads in `nexus.vault.strategy` |
| MM / HL | `external/hummingbot` | Run Hummingbot alongside NEXUS; Condor pattern in `telegram_*` |
| Memory | `external/mem0` | `Mem0Client` uses vendored `Memory`; `pip install -e external/mem0` recommended |
| Supermemory | `external/supermemory` | MCP server from upstream; IDE configuration |
| Deep research | `external/deer_flow` | Deploy `backend/` via their Docker/docs; NEXUS `trigger_research` can call their API |
| Data MCP | `external/openbb` | Build/run OpenBB MCP from upstream; set `NEXUS_OPENBB_MCP_COMMAND` |
| Quant | `external/qlib`, `external/vectorbt` | `ensure_vendor_paths()` + `nexus.quant` |
| Langfuse | PyPI `langfuse` | `nexus.observability.langfuse_tracer` |
